"""Use synthetic installations to test setup without a model or npm downloads."""
import contextlib
import io
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inkling
from pi_launcher import generate


class PiLauncherTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.install = self.root / "node's 26.12.1"
        self.install.mkdir()
        self.node = self.install / "node"
        self.node.write_text(
            "#!/bin/sh\n"
            f"if [ \"$1\" = -p ]; then printf '%s\\n' {shlex.quote(str(self.node))}; exit; fi\n"
            "if [ \"$1\" = --version ]; then printf 'v26.12.1\\n'; exit; fi\n"
            "if [ \"$2\" = --version ]; then\n"
            "  [ -z \"${INKLING_API_KEY:-}\" ] || exit 8\n"
            "  printf '1.6.0\\n'; exit\n"
            "fi\n"
            "printf '%s\\n' \"$@\"\n")
        self.node.chmod(0o700)
        self.pi = self.install / "pi cli.js"
        self.pi.touch()
        (self.install / "pi").symlink_to(self.pi.name)
        self.alias = self.root / "26"
        self.alias.symlink_to(self.install, target_is_directory=True)
        self.local = self.root / "local"

    def test_cli_launcher_survives_alias_move_and_preserves_arguments(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(inkling, "LOCAL", self.local), \
             patch.object(sys, "argv", ["inkling", "pi-launcher", "--node", str(self.alias / "node"),
                                       "--pi", str(self.alias / "pi")]), \
             patch.dict(os.environ, {"INKLING_API_KEY": "synthetic-key"}), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.assertEqual(inkling.main(), 0)
        launcher = self.local / "bin/inkling-pi"
        self.assertEqual(stdout.getvalue().strip(), str(launcher))
        self.assertIn("Node v26.12.1, Pi 1.6.0", stderr.getvalue())
        self.assertEqual(launcher.stat().st_mode & 0o777, 0o700)
        newer = self.root / "26.13.1"
        newer.mkdir()
        self.alias.unlink()
        self.alias.symlink_to(newer, target_is_directory=True)
        result = subprocess.check_output([launcher, "--tools", "read,write", "with spaces", ""],
                                         env={"PATH": "/usr/bin:/bin"}, text=True)
        self.assertEqual(result.splitlines(), [str(self.pi.resolve()), "--tools", "read,write", "with spaces", ""])

    def test_failed_reconfiguration_preserves_existing_launcher(self):
        launcher, _, _ = generate(self.local, str(self.node), str(self.pi))
        original = launcher.read_bytes()
        with self.assertRaisesRegex(ValueError, "npm-installed Pi executable"):
            generate(self.local, str(self.node), str(self.node))
        self.assertEqual(launcher.read_bytes(), original)

    def test_symlinked_output_directory_is_refused(self):
        self.local.mkdir()
        external = self.root / "other-bin"
        external.mkdir()
        (self.local / "bin").symlink_to(external, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "regular local/bin"):
            generate(self.local, str(self.node), str(self.pi))
        self.assertEqual(list(external.iterdir()), [])

    def test_launcher_falls_back_to_sibling_alias_and_path_when_pinned_node_is_removed(self):
        installs = self.root / "mise-node"
        old_bin = installs / "26.15.0" / "bin"
        new_bin = installs / "26.15.1" / "bin"
        old_bin.mkdir(parents=True)
        new_bin.mkdir(parents=True)

        def write_fake_node(path, version, marker):
            path.write_text(
                "#!/bin/sh\n"
                f"if [ \"$1\" = -p ]; then printf '%s\\n' {shlex.quote(str(path))}; exit; fi\n"
                f"if [ \"$1\" = --version ]; then printf '{version}\\n'; exit; fi\n"
                "if [ \"$2\" = --version ]; then printf '1.6.0\\n'; exit; fi\n"
                f"printf '{marker}\\n'\n"
                "printf '%s\\n' \"$@\"\n")
            path.chmod(0o700)

        old_node = old_bin / "node"
        new_node = new_bin / "node"
        write_fake_node(old_node, "v26.15.0", "old-node")
        write_fake_node(new_node, "v26.15.1", "new-node")

        major_alias = installs / "26"
        major_alias.symlink_to(installs / "26.15.0", target_is_directory=True)
        lts_alias = installs / "lts"
        lts_alias.symlink_to(installs / "26.15.0", target_is_directory=True)

        launcher, _, _ = generate(self.local, str(old_node), str(self.pi))

        # Simulate mise upgrading 26.15.0 -> 26.15.1 and removing the old version.
        old_node.unlink()
        major_alias.unlink()
        major_alias.symlink_to(installs / "26.15.1", target_is_directory=True)
        lts_alias.unlink()
        lts_alias.symlink_to(installs / "26.15.1", target_is_directory=True)

        result = subprocess.check_output([launcher, "--flag", "value"],
                                         env={"PATH": "/usr/bin:/bin"}, text=True)
        self.assertEqual(result.splitlines(), ["new-node", str(self.pi.resolve()), "--flag", "value"])

        # Simulate all version-manager siblings disappearing, falling back to PATH.
        major_alias.unlink()
        lts_alias.unlink()
        path_bin = self.root / "path-bin"
        path_bin.mkdir()
        path_node = path_bin / "node"
        write_fake_node(path_node, "v28.0.0", "path-node")

        result = subprocess.check_output([launcher, "--flag"],
                                         env={"PATH": f"{path_bin}:/usr/bin:/bin"}, text=True)
        self.assertEqual(result.splitlines(), ["path-node", str(self.pi.resolve()), "--flag"])

        # With no node anywhere, exit 127 with an actionable message.
        proc = subprocess.run([launcher], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 127)
        self.assertIn("inkling pi-launcher", proc.stderr)
