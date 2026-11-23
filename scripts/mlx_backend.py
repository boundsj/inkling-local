"""Controller for the separate, checkout-owned MLX launchd service."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import plistlib
import re
import socket
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request

from setup import ROOT, LOCAL

BASE = LOCAL / "mlx"
LABEL = "local.inkling.mlx-" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]
DOMAIN = f"gui/{os.getuid()}"
SERVICE = f"{DOMAIN}/{LABEL}"
PLIST = BASE / "run" / f"{LABEL}.plist"
ACTIVE = BASE / "run/active.json"
LOG = BASE / "logs/server.log"
KEY = LOCAL / "secrets/api-key"


def validate_config(value):
    if value.get("host") != "127.0.0.1":
        raise ValueError("Keep MLX host=127.0.0.1.")
    if (value.get("model_alias") != "inkling-2-mini"
            or type(value.get("parallel")) is not int or value["parallel"] != 1):
        raise ValueError("MLX uses model_alias=inkling-2-mini and parallel=1.")
    if value.get("reasoning_effort") not in ("low", "medium", "high"):
        raise ValueError("MLX reasoning_effort must be low, medium, or high.")
    for name, low, high in (("port",1024,65535), ("context",1024,1048576),
                            ("startup_timeout_seconds",10,1800), ("top_k",0,100000)):
        if type(value.get(name)) is not int or not low <= value[name] <= high:
            raise ValueError(f"Invalid MLX {name}: expected {low} through {high}.")
    for name, low, high in (("temperature",0,2), ("top_p",0,1), ("min_p",0,1)):
        number = value.get(name)
        if type(number) not in (int,float) or not math.isfinite(number) or not low <= number <= high:
            raise ValueError("Invalid MLX " + name)
    return value


def config():
    with (ROOT / "config/mlx.toml").open("rb") as source:
        value = tomllib.load(source)
    override = BASE / "inference.toml"
    if override.exists():
        with override.open("rb") as source:
            updates = tomllib.load(source)
        if set(updates) - set(value):
            raise ValueError("Unknown MLX local configuration fields.")
        value.update(updates)
    return validate_config(value)


def active_config():
    return validate_config(json.loads(ACTIVE.read_text())) if ACTIVE.exists() else config()


@contextlib.contextmanager
def lock():
    PLIST.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (PLIST.parent / "control.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another MLX setup/start/stop operation is running.")
        yield


def job():
    result = subprocess.run(["/bin/launchctl", "print", SERVICE], capture_output=True, text=True)
    if result.returncode:
        if "Could not find service" in result.stderr:
            return None
        raise RuntimeError("Cannot read MLX launchd service: " + result.stderr.strip())
    match = re.search(r"^\s*path = (.+)$", result.stdout, re.MULTILINE)
    if not match or Path(match[1]) != PLIST or PLIST.is_symlink():
        raise RuntimeError("The MLX launchd label belongs to another project; refusing to change it.")
    try:
        spec = plistlib.loads(PLIST.read_bytes())
    except (OSError, plistlib.InvalidFileException):
        raise RuntimeError("Cannot establish ownership of the MLX launchd definition.") from None
    if (spec.get("Label") != LABEL or spec.get("WorkingDirectory") != str(ROOT)
            or str(ROOT / "scripts/mlx_server.py") not in spec.get("ProgramArguments", [])):
        raise RuntimeError("The MLX launchd definition belongs to another project.")
    pid = re.search(r"^\s*pid = (\d+)$", result.stdout, re.MULTILINE)
    return {"pid": int(pid[1]) if pid else None}


def prerequisites(check_hashes=False):
    import mlx_setup
    mlx_setup.validate_install(check_hashes=check_hashes)
    if not KEY.is_file() or KEY.is_symlink() or not KEY.read_text().strip():
        raise RuntimeError("API key is missing. Run ./inkling mlx setup.")
    if KEY.stat().st_mode & 0o077:
        raise RuntimeError("API key permissions must be 600.")


def setup():
    import mlx_setup
    mlx_setup.setup()


def arguments(cfg):
    import mlx_setup
    return [str(mlx_setup.python_path()), "-u", str(ROOT / "scripts/mlx_server.py"),
            "--config", str(ACTIVE), "--model", str(mlx_setup.model_path()),
            "--api-key-file", str(KEY)]


def request(path, payload=None, timeout=5, cfg=None):
    cfg = cfg or active_config()
    headers = {"Authorization": "Bearer " + KEY.read_text().strip()}
    data = None
    if payload is not None:
        data = json.dumps(payload, allow_nan=False).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"http://{cfg['host']}:{cfg['port']}{path}", data, headers)
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)


def ready(cfg=None):
    cfg = cfg or active_config()
    try:
        with request("/health", cfg=cfg) as response:
            if json.load(response).get("status") != "ok":
                return False
        with request("/v1/models", cfg=cfg) as response:
            return cfg["model_alias"] in [item["id"] for item in json.load(response)["data"]]
    except (OSError,ValueError,KeyError,TypeError,urllib.error.URLError):
        return False


def port_busy(cfg):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((cfg["host"], cfg["port"]))
        except OSError:
            return True
    return False


def up():
    cfg = config()
    if job() is not None:
        if ready():
            print("MLX is already running. Use down then up to change its configuration.")
            return
        raise RuntimeError("An MLX job exists but is not ready. Check logs, then run mlx down.")
    if port_busy(cfg):
        raise RuntimeError(f"Port {cfg['port']} is already in use; no process was stopped.")
    prerequisites()
    LOG.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    PLIST.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOG.exists():
        LOG.replace(LOG.with_suffix(".previous.log"))
    ACTIVE.write_text(json.dumps(cfg))
    ACTIVE.chmod(0o600)
    spec = {"Label":LABEL, "ProgramArguments":arguments(cfg),
            "WorkingDirectory":str(ROOT), "RunAtLoad":True, "KeepAlive":False,
            "ProcessType":"Interactive", "ExitTimeOut":10,
            "EnvironmentVariables":{"HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1",
                                    "HF_HUB_DISABLE_TELEMETRY":"1", "HF_HOME":str(BASE / "hf-cache"),
                                    "PYTHONUNBUFFERED":"1"},
            "StandardOutPath":str(LOG), "StandardErrorPath":str(LOG)}
    PLIST.write_bytes(plistlib.dumps(spec))
    PLIST.chmod(0o600)
    result = subprocess.run(["/bin/launchctl", "bootstrap", DOMAIN, str(PLIST)],
                            capture_output=True, text=True)
    if result.returncode:
        # Do not remove a definition if launchd reports that it became loaded.
        if job() is None:
            ACTIVE.unlink(missing_ok=True)
            PLIST.unlink(missing_ok=True)
        raise RuntimeError("Could not start MLX: " + result.stderr.strip())
    print("Loading Inkling with MLX…", flush=True)
    started = time.monotonic()
    try:
        while time.monotonic() - started < cfg["startup_timeout_seconds"]:
            current = job()
            if current is not None and current["pid"] is not None and ready(cfg):
                print(f"MLX ready in {time.monotonic()-started:.1f}s: http://{cfg['host']}:{cfg['port']}")
                return
            if current is None or (current["pid"] is None and time.monotonic()-started > 5):
                raise RuntimeError("MLX exited while loading. See ./inkling mlx logs.")
            time.sleep(1)
        raise RuntimeError("MLX startup timed out. See ./inkling mlx logs.")
    except BaseException:
        down()
        raise


def down():
    current = job()
    if current is None:
        print("MLX is already stopped.")
        return
    result = subprocess.run(["/bin/launchctl", "bootout", SERVICE],
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError("Could not stop MLX: " + result.stderr.strip())
    for _ in range(100):
        alive = False
        if current["pid"]:
            try:
                os.kill(current["pid"], 0)
                alive = True
            except ProcessLookupError:
                pass
        if job() is None and not alive:
            ACTIVE.unlink(missing_ok=True)
            PLIST.unlink(missing_ok=True)
            print("MLX stopped. Downloads remain on disk.")
            return
        time.sleep(0.1)
    raise RuntimeError("MLX shutdown is not confirmed. Check ./inkling mlx status.")


def status():
    current = job()
    if current is None:
        print("Stopped. No MLX launchd job is loaded.")
        return
    cfg = active_config()
    print("Ready" if ready(cfg) else "Not ready (loading or exited; check MLX logs)")
    print(f"Model: {cfg['model_alias']} | context: {cfg['context']} | slots: 1")
    print(f"API: http://{cfg['host']}:{cfg['port']} | PID: {current['pid']}", flush=True)
    if current["pid"]:
        subprocess.run(["/bin/ps", "-p", str(current["pid"]), "-o", "pid=,rss=,%cpu=,etime="], check=False)


def connection_config():
    cfg = active_config() if job() is not None else config()
    print(f"OpenAI base URL: http://{cfg['host']}:{cfg['port']}/v1")
    print(f"Model: {cfg['model_alias']}\nContext: {cfg['context']} tokens")
    print(f"API key file: {KEY}\nCopy key: ./inkling key --copy")


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return result


def ask(args):
    if args.prompt is not None and args.file is not None:
        raise ValueError("Use a prompt or --file, not both.")
    if args.file is not None:
        prompt = sys.stdin.read() if args.file == "-" else Path(args.file).read_text()
    elif args.prompt is not None:
        prompt = args.prompt
    elif not sys.stdin.isatty():
        prompt = sys.stdin.read()
    else:
        raise ValueError("Provide a prompt, --file, or text on stdin.")
    if not prompt.strip() or (args.json and args.stream):
        raise ValueError("Provide a nonempty prompt and choose only one of --json and --stream.")
    if job() is None:
        raise RuntimeError("MLX is stopped. Run ./inkling mlx up.")
    cfg = active_config()
    if args.max_tokens >= cfg["context"]:
        raise ValueError("--max-tokens must be smaller than the MLX context window.")
    payload = {"model":cfg["model_alias"], "messages":[{"role":"user", "content":prompt}],
               "max_tokens":args.max_tokens, "reasoning_effort":args.reasoning or cfg["reasoning_effort"],
               "stream":args.stream}
    with request("/v1/chat/completions", payload, timeout=args.timeout, cfg=cfg) as response:
        if args.stream:
            complete = False
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    complete = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError("The MLX API reported a streaming error.")
                for choice in event.get("choices", []):
                    text = choice.get("delta", {}).get("content")
                    if text:
                        print(text, end="", flush=True)
            print()
            if not complete:
                raise RuntimeError("The MLX response stream ended before completion.")
            return
        value = json.load(response)
    if args.json:
        print(json.dumps(value, ensure_ascii=False))
        return
    try:
        text = value["choices"][0]["message"]["content"]
    except (KeyError,IndexError,TypeError):
        raise RuntimeError("The MLX API returned no final text.") from None
    if not isinstance(text,str) or not text.strip():
        raise RuntimeError("The MLX API returned no final text; try a larger --max-tokens value.")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Separate native MLX inference backend")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("setup","up","down","status","config"):
        commands.add_parser(name)
    query = commands.add_parser("ask")
    query.add_argument("prompt", nargs="?")
    query.add_argument("--file")
    query.add_argument("--json", action="store_true")
    query.add_argument("--stream", action="store_true")
    query.add_argument("--max-tokens", type=positive_int, default=4096)
    query.add_argument("--reasoning", choices=("low","medium","high"))
    query.add_argument("--timeout", type=positive_float, default=300)
    doctor = commands.add_parser("doctor")
    doctor.add_argument("--hashes", action="store_true")
    logs = commands.add_parser("logs")
    logs.add_argument("--follow", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command in ("setup","up","down"):
            with lock():
                if args.command == "setup" and job() is not None:
                    raise RuntimeError("Stop MLX before setup.")
                globals()[args.command]()
        elif args.command == "doctor":
            config(); prerequisites(args.hashes); job()
            print("MLX runtime, model files, API key, configuration, and launchd: OK")
        elif args.command == "config":
            connection_config()
        elif args.command == "ask":
            ask(args)
        elif args.command == "logs":
            if LOG.exists():
                subprocess.run(["/usr/bin/tail", "-n", "80", *(["-f"] if args.follow else []), str(LOG)])
            else:
                print("No MLX server log yet.")
        else:
            status()
    except urllib.error.HTTPError as exc:
        print(f"Error: MLX API returned HTTP {exc.code}.", file=sys.stderr)
        return 1
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        print("Error: " + str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
