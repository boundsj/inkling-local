"""The public checkout is the inference backend only, with its normal defaults."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PublicBoundaryTests(unittest.TestCase):
    def test_backend_modules_only(self):
        scripts = {path.name for path in (ROOT / "scripts").iterdir()
                   if path.suffix in (".py", ".mjs", ".ts")}
        self.assertEqual(scripts, {
            "inkling.py", "llama_service.py", "mlx_backend.py", "mlx_server.py",
            "mlx_setup.py", "pi-command-timeout.mjs", "pi-command-timeout.ts",
            "pi_launcher.py", "setup.py", "smoke.py",
            "verify_pi_command_timeout.mjs", "verify_pi_output_budget.mjs",
        })

    def test_cli_has_inference_commands_only(self):
        env = dict(os.environ, INKLING_PYTHON=sys.executable)
        result = subprocess.run([str(ROOT / "inkling"), "--help"], cwd=ROOT, env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("setup", "up", "down", "status", "ask", "mlx", "pi-launcher", "doctor", "remove"):
            self.assertIn(command, result.stdout)
        rejected = subprocess.run([str(ROOT / "inkling"), "undefined-command"], cwd=ROOT, env=env,
                                  capture_output=True, text=True, timeout=30)
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("invalid choice", rejected.stderr)

    def test_default_service_and_profile_settings(self):
        with (ROOT / "config/inference.toml").open("rb") as source:
            llama = tomllib.load(source)
        with (ROOT / "config/mlx.toml").open("rb") as source:
            mlx = tomllib.load(source)
        self.assertEqual((llama["host"], llama["port"], mlx["host"], mlx["port"]),
                         ("127.0.0.1", 8088, "127.0.0.1", 8089))
        self.assertEqual((llama["context"], llama["parallel"], llama["reasoning_effort"]), (131072, 1, "low"))
        self.assertEqual((llama["sleep_idle_seconds"], llama["max_output_tokens"],
                          llama["request_timeout_seconds"]), (300, 65536, 1800))
        profile = json.loads((ROOT / "config/pi/models.json").read_text())["providers"]["inkling"]
        model = profile["models"][0]
        self.assertEqual(profile["baseUrl"], "http://127.0.0.1:8088/v1")
        self.assertEqual(profile["apiKey"], "$INKLING_API_KEY")
        self.assertEqual((model["id"], model["contextWindow"], model["maxTokens"]),
                         ("inkling-2-mini", llama["context"], llama["max_output_tokens"]))
        settings = json.loads((ROOT / "config/pi/settings.json").read_text())
        self.assertEqual((settings["defaultProvider"], settings["defaultThinkingLevel"]), ("inkling", "low"))

    def test_timeout_extension_defaults_to_sixty_seconds(self):
        source = (ROOT / "scripts/pi-command-timeout.mjs").read_text()
        self.assertIn('export const timeoutFlag = "inkling-command-timeout";', source)
        self.assertIn("export const defaultSeconds = 60;", source)


if __name__ == "__main__":
    unittest.main()
