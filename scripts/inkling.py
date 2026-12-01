"""Small native inference controller. launchd owns the server, not the terminal."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import plistlib
import re
import socket
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

from setup import ROOT, LOCAL, digest, lora_path, model_file, required_model_files, setup, variant_files, variant_spec

def service_label():
    """Follow an existing owned job; new checkouts get a distinct generic label."""
    owned = []
    for path in (LOCAL / "run").glob("*.plist"):
        try:
            with path.open("rb") as source:
                spec = plistlib.load(source)
        except (OSError, plistlib.InvalidFileException):
            continue
        if spec.get("WorkingDirectory") == str(ROOT) and spec.get("Label") == path.stem:
            owned.append(path.stem)
    if len(owned) > 1:
        raise RuntimeError("More than one owned server definition exists in local/run; inspect them before starting.")
    if owned:
        return owned[0]
    return "local.inkling.server-" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]


LABEL = service_label()
DOMAIN = f"gui/{os.getuid()}"
SERVICE = f"{DOMAIN}/{LABEL}"
PLIST = LOCAL / "run" / f"{LABEL}.plist"
KEY = LOCAL / "secrets/api-key"
LOG = LOCAL / "logs/server.log"


def config(variant=None):
    with (ROOT / "config/inference.toml").open("rb") as source:
        value = tomllib.load(source)
    override = LOCAL / "inference.toml"
    if override.exists():
        with override.open("rb") as source:
            updates = tomllib.load(source)
        unknown = set(updates) - set(value)
        if unknown:
            raise RuntimeError("Unknown local configuration fields: " + ", ".join(sorted(unknown)))
        value.update(updates)
    if variant is not None:
        spec = variant_spec(manifest(), variant)
        value.update(spec.get("defaults", {}))
        value["variant"] = variant
    return validate_config(value)


def validate_config(value):
    if value["host"] != "127.0.0.1":
        raise RuntimeError("Keep host=127.0.0.1; use an SSH tunnel for other machines.")
    if value["reasoning_effort"] not in ("minimal", "low", "medium", "high", "max"):
        raise RuntimeError("Invalid reasoning_effort: use minimal, low, medium, high, or max.")
    variant = value.get("variant")
    if variant is not None:
        if not isinstance(variant, str) or variant not in manifest().get("variants", {}):
            raise RuntimeError(f"Unknown variant: {variant}")
    for name, low, high in [("port", 1024, 65535), ("context", 1024, 1048576),
                            ("parallel", 1, 4), ("threads", 1, 16),
                            ("startup_timeout_seconds", 10, 1800),
                            ("sleep_idle_seconds", -1, 86400),
                            ("max_output_tokens", 1, 1048575),
                            ("request_timeout_seconds", 1, 7200)]:
        if type(value[name]) is not int or not low <= value[name] <= high:
            raise RuntimeError(f"Invalid {name}: expected an integer from {low} to {high}.")
    if value["sleep_idle_seconds"] == 0:
        raise RuntimeError("sleep_idle_seconds must be -1 (disabled) or positive.")
    return value


def manifest():
    return json.loads((ROOT / "config/versions.json").read_text())


def variant_names():
    return sorted(manifest().get("variants", {}))


def server_path():
    directory = LOCAL / "runtime" / manifest()["runtime"]["version"]
    path = (directory / (directory / "server-path.txt").read_text().strip()).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise RuntimeError("Invalid runtime path. Run ./inkling setup.")
    return path


@contextlib.contextmanager
def lock():
    PLIST.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (PLIST.parent / "control.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another inkling setup/start/stop operation is running.")
        yield


def job():
    result = subprocess.run(["/bin/launchctl", "print", SERVICE], capture_output=True, text=True)
    if result.returncode:
        if "Could not find service" in result.stderr:
            return None
        raise RuntimeError(f"Cannot read launchd service: {result.stderr.strip()}")
    match = re.search(r"^\s*path = (.+)$", result.stdout, re.MULTILINE)
    if not match or Path(match[1]) != PLIST:
        raise RuntimeError("The inkling launchd label belongs to another project; refusing to change it.")
    pid = re.search(r"^\s*pid = (\d+)$", result.stdout, re.MULTILINE)
    return {"pid": int(pid[1]) if pid else None}


def active_config():
    snapshot = LOCAL / "run/active.json"
    return json.loads(snapshot.read_text()) if snapshot.exists() else config()


def request(path, payload=None, timeout=5, cfg=None):
    cfg = cfg or active_config()
    headers = {"Authorization": "Bearer " + KEY.read_text().strip()}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
        headers["X-Inkling-Timeout-Seconds"] = str(timeout)
    req = urllib.request.Request(f"http://{cfg['host']}:{cfg['port']}{path}", data, headers)
    # Loopback traffic must not go through a shell-configured HTTP proxy.
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)


def ready(cfg=None):
    cfg = cfg or active_config()
    try:
        with request("/health", cfg=cfg) as response:
            if json.load(response).get("status") != "ok":
                return False
        with request("/v1/models", cfg=cfg) as response:
            return cfg["model_alias"] in [item["id"] for item in json.load(response)["data"]]
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
        return False


def port_busy(cfg):
    with socket.socket() as probe:
        # A recently stopped server leaves TIME_WAIT sockets, not a live listener.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((cfg["host"], cfg["port"]))
        except OSError:
            return True
    return False


def prerequisites(check_hashes=False, variant=None):
    binary = server_path()
    if not os.access(binary, os.X_OK):
        raise RuntimeError("llama-server is not executable. Run ./inkling setup.")
    spec = manifest()
    files = required_model_files(spec, variant)
    setup_cmd = f"./inkling setup {variant}" if variant is not None else "./inkling setup"
    for item in files:
        path = LOCAL / "models" / item["name"]
        if not path.exists() or path.stat().st_size != item["size"]:
            raise RuntimeError(f"Missing or incomplete {item['name']}. Run {setup_cmd}.")
        if check_hashes and digest(path) != item["sha256"]:
            raise RuntimeError(f"Checksum mismatch: {item['name']}")
    if not KEY.exists() or not KEY.read_text().strip():
        raise RuntimeError("API key is missing. Run ./inkling setup.")
    if KEY.stat().st_mode & 0o077:
        raise RuntimeError("API key permissions must be 600.")


def arguments(cfg):
    spec = manifest()
    args = [str(server_path()),
            "--model", str(LOCAL / "models" / model_file(spec, cfg.get("variant"))["name"]),
            "--mmproj", str(LOCAL / "models" / spec["files"][1]["name"])]
    lora = lora_path(spec, cfg.get("variant"), LOCAL)
    if lora is not None:
        args.extend(["--lora", str(lora)])
    args.extend(["--alias", cfg["model_alias"],
                 "--host", cfg["host"], "--port", str(cfg["port"]),
                 "--ctx-size", str(cfg["context"]), "--parallel", str(cfg["parallel"]),
                 "--threads", str(cfg["threads"]), "--n-gpu-layers", str(cfg["gpu_layers"]),
                 "--temp", str(cfg["temperature"]), "--top-p", str(cfg["top_p"]),
                 "--top-k", str(cfg["top_k"]), "--min-p", str(cfg["min_p"]),
                 "--reasoning-effort", cfg["reasoning_effort"],
                 "--sleep-idle-seconds", str(cfg["sleep_idle_seconds"]),
                 "--n-predict", str(min(4096, cfg["max_output_tokens"], cfg["context"] - 1)),
                 "--api-key-file", str(KEY), "--jinja", "--offline",
                 "--no-context-shift", "--cors-origins", "localhost", "--no-webui",
                 "--log-colors", "off", "--log-timestamps"])
    return args


def backend_pid(current, strict=True):
    """Old direct jobs still report their native PID; new jobs own a child."""
    try:
        value = json.loads((LOCAL / "run/backend.json").read_text())
        if (value["supervisor_pid"] == current["pid"] and type(value["pid"]) is int
                and value["pid"] > 0 and value["pid"] != current["pid"]):
            return value["pid"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if strict and "sleep_idle_seconds" in active_config():
        raise RuntimeError("Native model PID is unavailable; refusing to report gateway resource use.")
    return current["pid"]


def down():
    current = job()
    if current is None:
        print("Already stopped.")
        return
    # A damaged state file must not prevent stopping the owned process group.
    native_pid = backend_pid(current, strict=False)
    # bootout removes the job and terminates its process; no restart at login.
    result = subprocess.run(["/bin/launchctl", "bootout", SERVICE],
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"Could not stop server: {result.stderr.strip()}")
    for _ in range(100):
        alive = False
        for pid in {current["pid"], native_pid} - {None}:
            try:
                os.kill(pid, 0)
                alive = True
            except ProcessLookupError:
                pass
        if job() is None and not alive:
            (LOCAL / "run/active.json").unlink(missing_ok=True)
            PLIST.unlink(missing_ok=True)
            print("Stopped. Model/GPU memory released; downloads retained on disk.")
            return
        time.sleep(0.1)
    raise RuntimeError("Server shutdown is not confirmed. Check ./inkling status.")


def up(variant=None):
    cfg = config() if variant is None else config(variant)
    existing = job()
    if existing is not None:
        if ready():
            active_variant = active_config().get("variant")
            if active_variant != variant:
                raise RuntimeError(
                    f"Already running ({active_variant or 'default'}). "
                    f"Run ./inkling down before starting {variant or 'default'}."
                )
            print("Already running. Use down then up to apply configuration changes.")
            return
        raise RuntimeError("A server job exists but is not ready. Check logs, then run down before up.")
    if port_busy(cfg):
        raise RuntimeError(f"Port {cfg['port']} is already in use; no process was stopped.")
    if missing_parts() if variant is None else missing_parts(variant):
        print("Missing runtime, model, or API key. Downloading and verifying setup files…", flush=True)
        setup() if variant is None else setup(variant)
    prerequisites() if variant is None else prerequisites(variant=variant)
    LOG.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOG.exists():
        LOG.replace(LOG.with_suffix(".previous.log"))
    spec = {"Label": LABEL, "ProgramArguments": [sys.executable, "-u",
            str(ROOT / "scripts/llama_service.py"), "--config", str(LOCAL / "run/active.json")],
            "WorkingDirectory": str(ROOT), "RunAtLoad": True, "KeepAlive": False,
            "ProcessType": "Interactive", "ExitTimeOut": 10,
            "StandardOutPath": str(LOG), "StandardErrorPath": str(LOG)}
    PLIST.write_bytes(plistlib.dumps(spec))
    PLIST.chmod(0o600)
    (LOCAL / "run/active.json").write_text(json.dumps(cfg))
    (LOCAL / "run/active.json").chmod(0o600)
    result = subprocess.run(["/bin/launchctl", "bootstrap", DOMAIN, str(PLIST)],
                            capture_output=True, text=True)
    if result.returncode:
        (LOCAL / "run/active.json").unlink(missing_ok=True)
        PLIST.unlink(missing_ok=True)
        raise RuntimeError(f"Could not start server: {result.stderr.strip()}")
    label = f"Inkling ({variant})" if variant is not None else "Inkling"
    print(f"Loading {label} on Metal…", flush=True)
    started = time.monotonic()
    try:
        while time.monotonic() - started < cfg["startup_timeout_seconds"]:
            current = job()
            if current is not None and current["pid"] is not None and ready(cfg):
                print(f"Ready in {time.monotonic()-started:.1f}s: http://{cfg['host']}:{cfg['port']}")
                return
            if current is None or (current["pid"] is None and time.monotonic() - started > 5):
                raise RuntimeError("Server exited while loading. See ./inkling logs.")
            time.sleep(1)
        raise RuntimeError("Startup timed out. See ./inkling logs.")
    except BaseException:
        down()
        raise


def status():
    current = job()
    if current is None:
        print("Stopped. No Inkling launchd job is loaded.")
        return
    cfg = active_config()
    print("Ready" if ready() else "Not ready (loading or exited; check logs)")
    try:
        with request("/props") as response:
            sleeping = json.load(response).get("is_sleeping", False)
        print("Model sleeping (unloaded; next request reloads it)" if sleeping else "Model loaded")
    except (OSError, ValueError, urllib.error.URLError):
        pass
    variant = cfg.get("variant")
    model_info = f"{cfg['model_alias']} (variant: {variant})" if variant else cfg["model_alias"]
    print(f"Model: {model_info} | context: {cfg['context']} | slots: {cfg['parallel']}")
    if variant:
        print(f"Sampling: temp={cfg['temperature']} | top_p={cfg['top_p']}")
    print(f"API: http://{cfg['host']}:{cfg['port']} | PID: {current['pid']}", flush=True)
    if current["pid"]:
        subprocess.run(["/bin/ps", "-p", str(backend_pid(current)), "-o", "pid=,rss=,%cpu=,etime="], check=False)
        print("Process columns: PID, RSS (KiB; excludes some Metal allocations), CPU %, elapsed")


def connection_config():
    cfg = config()
    base = f"http://{cfg['host']}:{cfg['port']}"
    print(f"OpenAI base URL: {base}/v1\nAnthropic base URL: {base}")
    print(f"Model: {cfg['model_alias']}\nContext: {cfg['context']} tokens")
    print(f"API key file: {KEY}\nCopy key: ./inkling key --copy")


def missing_parts(variant=None):
    """Size checks avoid re-hashing large model files on each normal start."""
    try:
        binary = server_path()
    except (OSError, ValueError, RuntimeError):
        return True
    if not os.access(binary, os.X_OK) or not KEY.exists() or not KEY.read_text().strip():
        return True
    spec = manifest()
    files = required_model_files(spec, variant)
    return any(not (LOCAL / "models" / item["name"]).is_file()
               or (LOCAL / "models" / item["name"]).stat().st_size != item["size"]
               for item in files)


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def positive_float(value):
    result = float(value)
    if not 0 < result < float("inf"):
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return result


def ask(args):
    if args.prompt is not None and args.file is not None:
        raise RuntimeError("Use a prompt or --file, not both.")
    if args.file is not None:
        prompt = sys.stdin.read() if args.file == "-" else Path(args.file).read_text()
    elif args.prompt is not None:
        prompt = args.prompt
    elif not sys.stdin.isatty():
        prompt = sys.stdin.read()
    else:
        raise RuntimeError("Provide a prompt, --file, or text on stdin.")
    if not prompt.strip():
        raise RuntimeError("The prompt is empty.")
    if args.json and args.stream:
        raise RuntimeError("Use --json or --stream, not both.")
    cfg = active_config()
    if args.max_tokens >= cfg["context"]:
        raise RuntimeError("--max-tokens must be smaller than the configured context window.")
    payload = {"model": cfg["model_alias"], "messages": [{"role": "user", "content": prompt}],
               "max_tokens": args.max_tokens,
               "reasoning_effort": args.reasoning or cfg["reasoning_effort"],
               "stream": args.stream}
    with request("/v1/chat/completions", payload, timeout=args.timeout, cfg=cfg) as response:
        if args.stream:
            complete = False
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    complete = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError("The API reported a streaming error.")
                for choice in event.get("choices", []):
                    text = choice.get("delta", {}).get("content")
                    if text:
                        print(text, end="", flush=True)
            print()
            if not complete:
                raise RuntimeError("The response stream ended before completion.")
            return
        result = json.load(response)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return
    try:
        text = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("The API returned no final text response.") from None
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("The API returned no final text; the reply may have used its reasoning budget. Try a larger --max-tokens value.")
    print(text)


def main():
    if sys.argv[1:2] == ["mlx"]:
        import mlx_backend
        return mlx_backend.main(sys.argv[2:])
    parser = argparse.ArgumentParser(description="Native Inkling inference")
    sub = parser.add_subparsers(dest="command", required=True)
    variants = variant_names()
    for name, help_text in [("setup", "Download and verify pinned runtime/model files"),
                            ("up", "Start the server and wait until ready"),
                            ("down", "Stop the server and release runtime memory"),
                            ("status", "Show readiness and resource use"),
                            ("config", "Show API connection settings (no secret)")]:
        item = sub.add_parser(name, help=help_text)
        if name in ("setup", "up") and variants:
            item.add_argument("variant", nargs="?", choices=variants,
                              help="Optional model variant (default: merged Pi model)")
    sub.add_parser("mlx", help="Manage the optional MLX backend (./inkling mlx --help)")
    launcher = sub.add_parser("pi-launcher", help="Generate a local T3 executable for installed Node and Pi")
    launcher.add_argument("--node", help="Path to Node (default: find node on PATH)")
    launcher.add_argument("--pi", help="Path to the npm-installed Pi executable or JavaScript entry (default: find pi on PATH)")
    query = sub.add_parser("ask", help="Send a prompt to the running local model")
    query.add_argument("prompt", nargs="?", help="Prompt text; omit to read stdin")
    query.add_argument("--file", help="Read a prompt file, or - for stdin")
    query.add_argument("--json", action="store_true", help="Print the API response as JSON")
    query.add_argument("--stream", action="store_true", help="Stream the answer text")
    query.add_argument("--max-tokens", type=positive_int, default=4096)
    query.add_argument("--reasoning", choices=["low", "medium", "high"])
    query.add_argument("--timeout", type=positive_float, default=300)
    doctor = sub.add_parser("doctor", help="Check files, configuration, and launchd")
    if variants:
        doctor.add_argument("variant", nargs="?", choices=variants,
                            help="Optional model variant to check")
    doctor.add_argument("--hashes", action="store_true", help="Re-hash the complete model files")
    logs = sub.add_parser("logs", help="Show the last 80 server log lines")
    logs.add_argument("--follow", action="store_true")
    key = sub.add_parser("key", help="Copy the local API key without printing it")
    key.add_argument("--copy", action="store_true", required=True)
    remove = sub.add_parser("remove", help="Delete only this project's pinned model downloads")
    remove.add_argument("--models", action="store_true", required=True)
    remove.add_argument("--yes", action="store_true", help="Confirm deletion without a prompt")
    args = parser.parse_args()
    try:
        if args.command in ("up", "down", "setup", "remove"):
            with lock():
                if args.command == "setup":
                    if job() is not None:
                        raise RuntimeError("Stop the server before setup.")
                    variant = getattr(args, "variant", None)
                    setup() if variant is None else setup(variant)
                elif args.command == "up":
                    variant = getattr(args, "variant", None)
                    up() if variant is None else up(variant)
                elif args.command == "remove":
                    if job() is not None:
                        raise RuntimeError("Run down before removing model files.")
                    if not args.yes and input("Delete Inkling model downloads? Type yes: ").strip() != "yes":
                        print("Cancelled.")
                        return 0
                    spec = manifest()
                    files = list(spec["files"])
                    if "default_merge" in spec:
                        files.extend([spec["default_merge"]["lora"], spec["default_merge"]["output"]])
                    for name in spec.get("variants", {}):
                        files.extend(variant_files(spec, name))
                    for item in files:
                        path = LOCAL / "models" / item["name"]
                        path.unlink(missing_ok=True)
                        path.with_name(path.name + ".partial").unlink(missing_ok=True)
                    print("Model downloads removed. Run setup to download them again.")
                else:
                    down()
        elif args.command == "status":
            status()
        elif args.command == "config":
            connection_config()
        elif args.command == "pi-launcher":
            from pi_launcher import generate
            path, node_version, pi_version = generate(LOCAL, args.node, args.pi)
            print(f"Node {node_version}, Pi {pi_version}", file=sys.stderr)
            print(path)
        elif args.command == "ask":
            ask(args)
        elif args.command == "doctor":
            variant = getattr(args, "variant", None)
            config(variant)
            prerequisites(args.hashes, variant=variant)
            job()
            print("Runtime, model files, API key permissions, configuration, and launchd: OK")
        elif args.command == "key":
            subprocess.run(["/usr/bin/pbcopy"], input=KEY.read_bytes().strip(), check=True)
            print("API key copied to clipboard.")
        elif args.command == "logs":
            if not LOG.exists():
                print("No server log yet.")
            else:
                subprocess.run(["/usr/bin/tail", "-n", "80", *(["-f"] if args.follow else []), str(LOG)])
    except urllib.error.HTTPError as error:
        print(f"Error: local API returned HTTP {error.code} ({error.reason}).", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
