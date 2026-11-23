"""Normal Pi command limits: real local processes, no model requests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PiCommandTimeoutTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix" and shutil.which("node") and shutil.which("pi"),
                         "Installed Node and Pi on a POSIX host are required")
    def test_defaults_overrides_recovery_and_cancellation(self):
        # INKLING_PI_PACKAGE names the package folder when `pi` on PATH is a wrapper script.
        package = os.environ.get("INKLING_PI_PACKAGE")
        result = subprocess.run(
            [shutil.which("node"), str(ROOT / "scripts/verify_pi_command_timeout.mjs"),
             *(["--pi-package", package] if package else [])],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        report = json.loads(result.stdout)
        self.assertTrue(report["passed"])
        self.assertEqual(report["model_requests"], 0)
        self.assertEqual(report["owned_sleep_children_stopped"], 3)
        self.assertEqual(len(report["checks"]), 6)
