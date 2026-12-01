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


def variant_spec(manifest, variant):
    variants = manifest.get("variants", {})
    if variant not in variants:
        choices = ", ".join(sorted(variants)) or "none"
        raise RuntimeError(f"Unknown variant '{variant}'. Available variants: {choices}.")
    return variants[variant]


def variant_files(manifest, variant):
    """Return pinned files for a model variant."""
    lora = variant_spec(manifest, variant).get("lora")
    return [lora] if lora is not None else []


def model_file(manifest, variant=None):
    """Return the main model file spec for default (merged Pi) or a named variant."""
    if variant is None and "default_merge" in manifest:
        return manifest["default_merge"]["output"]
    return manifest["files"][0]


def required_model_files(manifest, variant=None):
    """Return all model files required to run the default or named variant."""
    files = [model_file(manifest, variant), manifest["files"][1]]
    if variant is not None:
        files.extend(variant_files(manifest, variant))
    return files


def lora_path(manifest, variant, local_dir=None):
    if variant is None:
        return None
    lora = variant_spec(manifest, variant).get("lora")
    if lora is None:
        return None
    base = LOCAL if local_dir is None else Path(local_dir)
    return base / "models" / lora["name"]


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


def merge_lora(base_model, lora, output, expected_hash, runtime_dir):
    if output.exists():
        print(f"Verifying {output.name}…", flush=True)
        if digest(output) != expected_hash:
            raise RuntimeError(f"Checksum mismatch: {output}. Remove this file before retrying.")
        return
    exporter = (runtime_dir / (runtime_dir / "server-path.txt").read_text().strip()).resolve().with_name("llama-export-lora")
    if not exporter.is_file():
        raise RuntimeError("Missing llama-export-lora in pinned runtime.")
    partial = output.with_name(output.name + ".partial")
    partial.unlink(missing_ok=True)
    print(f"Merging {lora.name} into {output.name}…", flush=True)
    try:
        subprocess.run([str(exporter), "-m", str(base_model), "--lora", str(lora), "-o", str(partial), "-t", "8"], check=True)
        print(f"Verifying {output.name}…", flush=True)
        if digest(partial) != expected_hash:
            raise RuntimeError(f"Checksum mismatch for {output.name}; merged output removed.")
        partial.rename(output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def setup(variant=None):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This configuration requires an Apple silicon Mac.")
    if not callable(getattr(tarfile, "data_filter", None)):
        raise RuntimeError("Runtime extraction requires Python 3.11.4 or newer with tarfile data filter support.")
    manifest = json.loads((ROOT / "config/versions.json").read_text())
    spec = variant_spec(manifest, variant) if variant is not None else None
    default_merge = manifest.get("default_merge") if variant is None else None
    for name in ("models", "runtime", "downloads", "secrets", "run", "logs"):
        path = LOCAL / name
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o700)
    required_files = list(manifest["files"])
    if default_merge is not None:
        required_files.extend([default_merge["lora"], default_merge["output"]])
    if spec is not None:
        required_files.extend(variant_files(manifest, variant))
    needed = 0
    for item in required_files:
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
    if default_merge is not None:
        lora = default_merge["lora"]
        lora_url = f"https://huggingface.co/{default_merge['repository']}/resolve/{default_merge['revision']}/{lora['name']}"
        download(lora_url, LOCAL / "models" / lora["name"], lora["sha256"])
        output = default_merge["output"]
        merge_lora(
            LOCAL / "models" / manifest["files"][0]["name"],
            LOCAL / "models" / lora["name"],
            LOCAL / "models" / output["name"],
            output["sha256"],
            destination,
        )
    if spec is not None and "lora" in spec:
        lora = spec["lora"]
        lora_url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{lora['name']}"
        download(lora_url, LOCAL / "models" / lora["name"], lora["sha256"])
    key = LOCAL / "secrets/api-key"
    if not key.exists():
        key.write_text("inkling-" + secrets.token_urlsafe(32) + "\n")
    key.chmod(0o600)
    cmd = f"./inkling up {variant}" if variant is not None else "./inkling up"
    print(f"Setup complete. Run {cmd}.")


if __name__ == "__main__":
    setup()
