"""Install the pinned MLX runtime and original checkpoint in local/mlx/."""
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local"


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def manifest():
    value = json.loads((ROOT / "config/mlx-versions.json").read_text())
    if value.get("schema_version") != 1:
        raise RuntimeError("Unsupported MLX manifest schema.")
    if not re.fullmatch(r"[a-f0-9]{40}", value.get("model_revision", "")):
        raise RuntimeError("MLX model revision must be an exact commit.")
    runtime = value["runtime"]
    if not re.fullmatch(r"[a-f0-9]{40}", runtime.get("revision", "")):
        raise RuntimeError("MLX runtime revision must be an exact commit.")
    names = set()
    for item in [runtime, *value["files"]]:
        if not re.fullmatch(r"[a-f0-9]{64}", item.get("sha256", "")):
            raise RuntimeError("MLX downloads need SHA-256 pins.")
        if type(item.get("size")) is not int or item["size"] <= 0:
            raise RuntimeError("MLX downloads need positive file sizes.")
    for item in value["files"]:
        name = item["name"]
        path = PurePosixPath(name)
        if not name or path.is_absolute() or ".." in path.parts or str(path) != name or name in names:
            raise RuntimeError("Invalid or duplicate MLX model filename.")
        names.add(name)
    requirements = ROOT / "config/mlx-requirements.txt"
    if value.get("requirements_file") != "config/mlx-requirements.txt" or digest(requirements) != value["requirements_sha256"]:
        raise RuntimeError("MLX dependency lock differs from the manifest.")
    return value


def python_path():
    return LOCAL / "mlx/venv/bin/python"


def model_path():
    return LOCAL / "mlx/models" / manifest()["model_revision"]


def _file_ok(path, item, check_hashes=True):
    return (not path.is_symlink() and path.is_file() and path.stat().st_size == item["size"]
            and (not check_hashes or digest(path) == item["sha256"]))


def download(url, target, item):
    """Resume one pinned public file and verify it before its final rename."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if not _file_ok(target, item):
            raise RuntimeError(f"MLX checksum or size mismatch: {target.name}. Remove that file before retrying.")
        return
    partial = target.with_name(target.name + ".partial")
    if partial.is_symlink():
        raise RuntimeError("Refusing a symlinked MLX partial download.")
    if partial.exists() and partial.stat().st_size >= item["size"]:
        if _file_ok(partial, item):
            partial.replace(target)
            return
        partial.unlink()
        raise RuntimeError(f"Invalid MLX partial download removed: {target.name}. Run setup again.")
    print(f"Downloading {target.name} (resumable)…", flush=True)
    subprocess.run([
        "/usr/bin/curl", "--disable", "--fail", "--location", "--silent", "--show-error",
        "--retry", "3", "--connect-timeout", "30", "--continue-at", "-",
        "--output", str(partial), url,
    ], check=True)
    print(f"Verifying {target.name}…", flush=True)
    if not _file_ok(partial, item):
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"MLX checksum or size mismatch: {target.name}; partial download removed.")
    partial.replace(target)


def _environment(offline=False):
    # Do not pass unrelated provider credentials, Python paths, or pip options.
    env = {k: v for k, v in os.environ.items()
           if k in ("PATH", "LANG", "LC_ALL", "TMPDIR", "SSL_CERT_FILE", "SSL_CERT_DIR")}
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    return env


def _probe():
    code = ("import importlib.metadata as m,json,sys; "
            "from mlx_lm.utils import model_package; "
            "from mlx_lm.models.inkling2 import Model,ModelArgs; "
            "from mlx_lm.models.inkling2.checkpoint import sanitize; "
            "assert model_package({'model_type':'inkling2_loop'})=='inkling2'; "
            "print(json.dumps({'python_minor':'.'.join(map(str,sys.version_info[:2])),"
            "'python_version':sys.version.split()[0],"
            "'packages':{d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}}))")
    try:
        result = subprocess.run([str(python_path()), "-I", "-c", code],
                                capture_output=True, text=True, check=True,
                                env=_environment(offline=True), timeout=60)
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise RuntimeError("The isolated MLX runtime cannot import its pinned Inkling loader. Run MLX setup.") from error


def _expected_packages(value):
    expected = {name.lower().replace("_", "-"): version for name, version in value["dependencies"].items()}
    expected["mlx-lm"] = value["runtime"]["version"]
    return expected


def _validate_runtime(value):
    marker = LOCAL / "mlx/install.json"
    if not marker.is_file() or not python_path().is_file():
        raise RuntimeError("MLX runtime is not installed. Run MLX setup.")
    receipt = json.loads(marker.read_text())
    if (receipt.get("manifest_sha256") != digest(ROOT / "config/mlx-versions.json")
            or receipt.get("requirements_sha256") != value["requirements_sha256"]
            or receipt.get("runtime_revision") != value["runtime"]["revision"]):
        raise RuntimeError("MLX installation differs from the pinned manifest. Run MLX setup.")
    state = _probe()
    if state["python_minor"] != value["python_minor"] or state["packages"] != _expected_packages(value):
        raise RuntimeError("MLX Python or installed packages differ from the lock. Run MLX setup.")
    return state


def validate_install(check_hashes=False):
    value = manifest()
    _validate_runtime(value)
    for item in value["files"]:
        if not _file_ok(model_path() / item["name"], item, check_hashes=check_hashes):
            raise RuntimeError(f"Missing or invalid MLX model file: {item['name']}. Run MLX setup.")


def _host_python(value):
    minor = value["python_minor"]
    if f"{sys.version_info.major}.{sys.version_info.minor}" == minor:
        return sys.executable
    executable = shutil.which("python" + minor)
    if executable is None:
        raise RuntimeError(f"The pinned MLX environment requires Python {minor} on PATH.")
    return executable


def _install_runtime(value, archive):
    destination = LOCAL / "mlx/venv"
    log_path = LOCAL / "mlx/install.log"
    with log_path.open("a") as log:
        try:
            if not python_path().is_file():
                subprocess.run([_host_python(value), "-m", "venv", str(destination)], check=True,
                               stdout=log, stderr=subprocess.STDOUT, env=_environment())
            command = [str(python_path()), "-m", "pip", "--isolated", "--disable-pip-version-check",
                       "--cache-dir", str(LOCAL / "mlx/cache/pip"), "install", "--no-input"]
            subprocess.run([*command, "--only-binary=:all:", "--require-hashes",
                            "--index-url", "https://pypi.org/simple", "-r", str(ROOT / value["requirements_file"])],
                           check=True, stdout=log, stderr=subprocess.STDOUT, env=_environment())
            env = _environment()
            env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM"] = value["runtime"]["version"]
            subprocess.run([*command, "--no-deps", "--no-build-isolation", "--force-reinstall", str(archive)],
                           check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
            subprocess.run([str(python_path()), "-m", "pip", "--isolated", "check"],
                           check=True, stdout=log, stderr=subprocess.STDOUT, env=_environment())
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError("MLX runtime installation failed. See local/mlx/install.log.") from error
    state = _probe()
    if state["python_minor"] != value["python_minor"] or state["packages"] != _expected_packages(value):
        raise RuntimeError("Installed MLX packages differ from the lock; see local/mlx/install.log.")
    receipt = {"schema_version": 1, "manifest_sha256": digest(ROOT / "config/mlx-versions.json"),
               "requirements_sha256": value["requirements_sha256"],
               "runtime_revision": value["runtime"]["revision"],
               "runtime_archive_sha256": value["runtime"]["sha256"],
               "python_version": state["python_version"], "installed_packages": state["packages"]}
    marker = LOCAL / "mlx/install.json"
    staging = marker.with_suffix(".partial")
    staging.write_text(json.dumps(receipt, indent=2) + "\n")
    staging.replace(marker)


def _ensure_key():
    folder = LOCAL / "secrets"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder.chmod(0o700)
    key = folder / "api-key"
    if key.is_symlink():
        raise RuntimeError("Refusing a symlinked API key.")
    try:
        descriptor = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        if not key.is_file() or key.is_symlink():
            raise RuntimeError("Invalid local API key file.")
    else:
        with os.fdopen(descriptor, "w") as target:
            target.write("inkling-" + secrets.token_urlsafe(32) + "\n")
    key.chmod(0o600)


@contextlib.contextmanager
def _setup_lock():
    with (LOCAL / "mlx/.setup.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another MLX setup is running.") from error
        yield


def setup():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("MLX setup requires an Apple silicon Mac.")
    value = manifest()
    current_os = tuple(map(int, platform.mac_ver()[0].split(".")[:2]))
    if current_os < tuple(map(int, value["minimum_macos"].split("."))):
        raise RuntimeError("The pinned MLX wheels require macOS " + value["minimum_macos"] + " or newer.")
    for folder in (LOCAL / "mlx", LOCAL / "mlx/downloads", LOCAL / "mlx/models"):
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        folder.chmod(0o700)
    with _setup_lock():
        runtime = value["runtime"]
        archive = LOCAL / "mlx/downloads" / ("mlx-lm-" + runtime["revision"] + ".tar.gz")
        needed = 0
        for path, item in [(archive, runtime), *((model_path() / f["name"], f) for f in value["files"])]:
            partial = path.with_name(path.name + ".partial")
            existing = path if path.exists() else partial
            size = existing.stat().st_size if existing.exists() and not existing.is_symlink() else 0
            needed += max(0, item["size"] - size)
        if shutil.disk_usage(LOCAL).free < needed + 6 * 1024**3:
            raise RuntimeError("Not enough disk space for MLX downloads, dependencies, and a 5 GiB reserve.")
        download(runtime["url"], archive, runtime)
        try:
            _validate_runtime(value)
        except (OSError, ValueError, RuntimeError):
            print("Installing the pinned isolated MLX runtime…", flush=True)
            _install_runtime(value, archive)
        base = f"https://huggingface.co/{value['model_repository']}/resolve/{value['model_revision']}"
        for item in value["files"]:
            download(base + "/" + item["name"], model_path() / item["name"], item)
        _ensure_key()
        validate_install()
    print("MLX setup complete. No model service was started.")


if __name__ == "__main__":
    try:
        setup()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print("MLX setup: " + str(error), file=sys.stderr)
        sys.exit(1)
