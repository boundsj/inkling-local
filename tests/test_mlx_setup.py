import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mlx_setup


class MLXSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.local = self.root / "local"
        (self.root / "config").mkdir()
        requirements = self.root / "config/mlx-requirements.txt"
        requirements.write_text("# synthetic dependency lock\n")
        self.archive_bytes = b"synthetic source archive"
        self.weight_bytes = b"synthetic weights"
        self.value = {
            "schema_version": 1, "python_minor": "3.11", "minimum_macos": "26.0",
            "runtime": {"revision": "b" * 40, "version": "1.0.dev0+test", "url": "https://example.invalid/source",
                        "size": len(self.archive_bytes), "sha256": hashlib.sha256(self.archive_bytes).hexdigest()},
            "model_repository": "example/model", "model_revision": "a" * 40,
            "requirements_file": "config/mlx-requirements.txt",
            "requirements_sha256": mlx_setup.digest(requirements), "dependencies": {},
            "files": [{"name": "weights.safetensors", "size": len(self.weight_bytes),
                       "sha256": hashlib.sha256(self.weight_bytes).hexdigest()}],
        }
        self.write_manifest()
        self.root_patch = patch.object(mlx_setup, "ROOT", self.root)
        self.local_patch = patch.object(mlx_setup, "LOCAL", self.local)
        self.root_patch.start()
        self.local_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.addCleanup(self.local_patch.stop)

    def write_manifest(self):
        (self.root / "config/mlx-versions.json").write_text(json.dumps(self.value))

    def test_manifest_rejects_unpinned_revision_lock_drift_and_escaping_paths(self):
        self.value["model_revision"] = "main"
        self.write_manifest()
        with self.assertRaisesRegex(RuntimeError, "exact commit"):
            mlx_setup.manifest()
        self.value["model_revision"] = "a" * 40
        self.value["files"][0]["name"] = "../weights.safetensors"
        self.write_manifest()
        with self.assertRaisesRegex(RuntimeError, "filename"):
            mlx_setup.manifest()
        self.value["files"][0]["name"] = "weights.safetensors"
        self.write_manifest()
        (self.root / "config/mlx-requirements.txt").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "dependency lock"):
            mlx_setup.manifest()

    def test_download_resumes_and_only_publishes_verified_file(self):
        target = self.root / "download.bin"
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(self.weight_bytes[:4])

        def curl(command, **kwargs):
            self.assertEqual(command[:2], ["/usr/bin/curl", "--disable"])
            self.assertEqual(command[command.index("--continue-at") + 1], "-")
            self.assertFalse(target.exists())
            with partial.open("ab") as output:
                output.write(self.weight_bytes[4:])

        with patch.object(mlx_setup.subprocess, "run", side_effect=curl):
            mlx_setup.download("https://example.invalid/model", target, self.value["files"][0])
        self.assertEqual(target.read_bytes(), self.weight_bytes)
        self.assertFalse(partial.exists())

    def test_complete_partial_is_verified_without_an_http_range_request(self):
        target = self.root / "download.bin"
        target.with_name(target.name + ".partial").write_bytes(self.weight_bytes)
        with patch.object(mlx_setup.subprocess, "run") as run:
            mlx_setup.download("https://example.invalid/model", target, self.value["files"][0])
        run.assert_not_called()
        self.assertEqual(target.read_bytes(), self.weight_bytes)

    def test_corrupt_final_is_preserved_but_bad_download_is_not_published(self):
        target = self.root / "download.bin"
        target.write_bytes(b"bad")
        with patch.object(mlx_setup.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                mlx_setup.download("https://example.invalid/model", target, self.value["files"][0])
            run.assert_not_called()
        self.assertEqual(target.read_bytes(), b"bad")
        target.unlink()

        def corrupt(command, **kwargs):
            target.with_name(target.name + ".partial").write_bytes(b"bad")

        with patch.object(mlx_setup.subprocess, "run", side_effect=corrupt):
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                mlx_setup.download("https://example.invalid/model", target, self.value["files"][0])
        self.assertFalse(target.exists())
        self.assertFalse(target.with_name(target.name + ".partial").exists())

    def test_partial_symlink_is_refused_without_touching_its_target(self):
        untouched = self.root / "untouched"
        untouched.write_bytes(b"keep")
        target = self.root / "download.bin"
        target.with_name(target.name + ".partial").symlink_to(untouched)
        with patch.object(mlx_setup.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "symlinked"):
                mlx_setup.download("https://example.invalid/model", target, self.value["files"][0])
        run.assert_not_called()
        self.assertEqual(untouched.read_bytes(), b"keep")

    def test_hash_validation_detects_same_size_model_corruption(self):
        target = mlx_setup.model_path() / "weights.safetensors"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"x" * len(self.weight_bytes))
        with patch.object(mlx_setup, "_validate_runtime"):
            mlx_setup.validate_install(check_hashes=False)
            with self.assertRaisesRegex(RuntimeError, "invalid MLX model"):
                mlx_setup.validate_install(check_hashes=True)

    def test_install_uses_isolated_hash_locked_dependencies_and_pinned_source(self):
        python = mlx_setup.python_path()
        python.parent.mkdir(parents=True)
        python.touch()
        state = {"python_minor": "3.11", "python_version": "3.11.0",
                 "packages": {"mlx-lm": self.value["runtime"]["version"]}}
        archive = self.root / "source.tar.gz"
        archive.write_bytes(self.archive_bytes)
        with patch.object(mlx_setup.subprocess, "run") as run, patch.object(mlx_setup, "_probe", return_value=state):
            mlx_setup._install_runtime(self.value, archive)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(commands), 3)
        self.assertTrue(all(command[0] == str(python) for command in commands))
        self.assertIn("--require-hashes", commands[0])
        self.assertIn("--isolated", commands[0])
        self.assertIn("--no-deps", commands[1])
        self.assertIn("--no-build-isolation", commands[1])
        self.assertEqual(commands[1][-1], str(archive))
        env = run.call_args_list[1].kwargs["env"]
        self.assertEqual(env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM"], self.value["runtime"]["version"])
        receipt = json.loads((self.local / "mlx/install.json").read_text())
        self.assertEqual(receipt["runtime_revision"], self.value["runtime"]["revision"])

    def test_runtime_validation_rejects_drift_in_installed_dependencies(self):
        python = mlx_setup.python_path()
        python.parent.mkdir(parents=True)
        python.touch()
        marker = self.local / "mlx/install.json"
        marker.write_text(json.dumps({
            "manifest_sha256": mlx_setup.digest(self.root / "config/mlx-versions.json"),
            "requirements_sha256": self.value["requirements_sha256"],
            "runtime_revision": self.value["runtime"]["revision"],
        }))
        with patch.object(mlx_setup, "_probe", return_value={"python_minor": "3.11", "packages": {"mlx-lm": "changed"}}):
            with self.assertRaisesRegex(RuntimeError, "differ from the lock"):
                mlx_setup._validate_runtime(self.value)

    def test_platform_and_disk_failures_prevent_downloads(self):
        with patch.object(mlx_setup.platform, "system", return_value="Linux"), patch.object(mlx_setup, "download") as download:
            with self.assertRaisesRegex(RuntimeError, "Apple silicon"):
                mlx_setup.setup()
        download.assert_not_called()
        with patch.object(mlx_setup.platform, "system", return_value="Darwin"), \
                patch.object(mlx_setup.platform, "machine", return_value="arm64"), \
                patch.object(mlx_setup.platform, "mac_ver", return_value=("27.0", (), "")), \
                patch.object(mlx_setup.shutil, "disk_usage", return_value=type("Disk", (), {"free": 0})()), \
                patch.object(mlx_setup, "download") as download:
            with self.assertRaisesRegex(RuntimeError, "disk space"):
                mlx_setup.setup()
        download.assert_not_called()

    def test_repeat_setup_is_offline_and_preserves_an_existing_key(self):
        archive = self.local / "mlx/downloads" / ("mlx-lm-" + self.value["runtime"]["revision"] + ".tar.gz")
        archive.parent.mkdir(parents=True)
        archive.write_bytes(self.archive_bytes)
        weight = mlx_setup.model_path() / "weights.safetensors"
        weight.parent.mkdir(parents=True)
        weight.write_bytes(self.weight_bytes)
        key = self.local / "secrets/api-key"
        key.parent.mkdir()
        key.write_text("synthetic existing key\n")
        with patch.object(mlx_setup.platform, "system", return_value="Darwin"), \
                patch.object(mlx_setup.platform, "machine", return_value="arm64"), \
                patch.object(mlx_setup.platform, "mac_ver", return_value=("27.0", (), "")), \
                patch.object(mlx_setup.shutil, "disk_usage", return_value=type("Disk", (), {"free": 100 * 1024**3})()), \
                patch.object(mlx_setup, "_validate_runtime"), \
                patch.object(mlx_setup, "_install_runtime") as install, \
                patch.object(mlx_setup.subprocess, "run") as run:
            mlx_setup.setup()
        install.assert_not_called()
        run.assert_not_called()
        self.assertEqual(key.read_text(), "synthetic existing key\n")
        self.assertEqual(key.stat().st_mode & 0o777, 0o600)

    def test_runtime_environment_omits_credentials_and_enables_offline_mode(self):
        with patch.dict(mlx_setup.os.environ, {"HF_TOKEN": "synthetic", "PYTHONPATH": "/synthetic", "PATH": "/bin"}, clear=True):
            env = mlx_setup._environment(offline=True)
        self.assertNotIn("HF_TOKEN", env)
        self.assertNotIn("PYTHONPATH", env)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_second_setup_cannot_mutate_an_active_installation(self):
        (self.local / "mlx").mkdir(parents=True)
        with mlx_setup._setup_lock():
            with self.assertRaisesRegex(RuntimeError, "Another MLX setup"):
                with mlx_setup._setup_lock():
                    self.fail("Concurrent setup acquired the installation lock")


if __name__ == "__main__":
    unittest.main()
