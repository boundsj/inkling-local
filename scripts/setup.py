"""Download a matched runtime and model pair. No Python package dependencies."""
import hashlib
import json
import platform
import secrets
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(url, target, expected_hash):
    if target.exists():
        print(f"Verifying {target.name}…", flush=True)
        if digest(target) != expected_hash:
            raise RuntimeError(f"Checksum mismatch: {target}. Remove this file before retrying.")
        return
    partial = target.with_name(target.name + ".partial")
    print(f"Downloading {target.name} (resumable)…", flush=True)
    subprocess.run([
        "/usr/bin/curl", "--fail", "--location", "--silent", "--show-error",
        "--retry", "3", "--connect-timeout", "30", "--continue-at", "-",
        "--output", str(partial), url,
    ], check=True)
    print(f"Verifying {target.name}…", flush=True)
    if digest(partial) != expected_hash:
        partial.unlink()
        raise RuntimeError(f"Checksum mismatch for {target.name}; incomplete download removed.")
    partial.rename(target)


def setup():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This configuration requires an Apple silicon Mac.")
    if not callable(getattr(tarfile, "data_filter", None)):
        raise RuntimeError("Runtime extraction requires Python 3.11.4 or newer with tarfile data filter support.")
    manifest = json.loads((ROOT / "config/versions.json").read_text())
    for name in ("models", "runtime", "downloads", "secrets", "run", "logs"):
        path = LOCAL / name
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o700)
    needed = 0
    for item in manifest["files"]:
        target = LOCAL / "models" / item["name"]
        partial = target.with_name(target.name + ".partial")
        existing = target if target.exists() else partial
        needed += max(0, item["size"] - (existing.stat().st_size if existing.exists() else 0))
    if shutil.disk_usage(LOCAL).free < needed + 5 * 1024**3:
        raise RuntimeError("Not enough free disk space for the model plus 5 GiB reserve.")
    runtime = manifest["runtime"]
    archive = LOCAL / "downloads" / (runtime["version"] + ".tar.gz")
    download(runtime["url"], archive, runtime["sha256"])
    destination = LOCAL / "runtime" / runtime["version"]
    if not destination.exists():
        staging = destination.with_name(destination.name + ".staging")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        with tarfile.open(archive) as source:
            source.extractall(staging, filter="data")
        servers = list(staging.rglob("llama-server"))
        if len(servers) != 1:
            raise RuntimeError("Expected one llama-server in the runtime archive.")
        relative_server = servers[0].relative_to(staging)
        (staging / "server-path.txt").write_text(str(relative_server) + "\n")
        staging.rename(destination)
    base = f"https://huggingface.co/{manifest['model_repository']}/resolve/{manifest['model_revision']}"
    for item in manifest["files"]:
        download(f"{base}/{item['name']}", LOCAL / "models" / item["name"], item["sha256"])
    key = LOCAL / "secrets/api-key"
    if not key.exists():
        key.write_text("inkling-" + secrets.token_urlsafe(32) + "\n")
    key.chmod(0o600)
    print("Setup complete. Run ./inkling up.")


if __name__ == "__main__":
    setup()
