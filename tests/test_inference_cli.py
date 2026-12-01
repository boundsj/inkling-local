import contextlib
import io
import json
import plistlib
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inkling


class InferenceCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.key = self.root / "key"
        self.key.write_text("synthetic-local-test-key")
        self.received = []
        self.reply = {"model": "test-model", "choices": [{"message": {"content": "42"}}],
                      "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.received.append((self.path, dict(self.headers), body))
                if getattr(owner, "http_error", False):
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b'{"error":"synthetic-local-test-key"}')
                    return
                self.send_response(200)
                self.end_headers()
                if body.get("stream"):
                    self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}\n\n')
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"4"}}]}\n\n')
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"2"}}]}\n\n')
                    if not getattr(owner, "incomplete", False):
                        self.wfile.write(b'data: [DONE]\n\n')
                else:
                    self.wfile.write(json.dumps(owner.reply).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.cfg = {"host": "127.0.0.1", "port": self.server.server_port,
                    "model_alias": "test-model", "context": 32768,
                    "reasoning_effort": "low"}

    def cli(self, *args, stdin=""):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(inkling, "KEY", self.key), \
             patch.object(inkling, "active_config", return_value=self.cfg), \
             patch.object(sys, "argv", ["inkling", "ask", *args]), \
             patch.object(sys, "stdin", io.StringIO(stdin)), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = inkling.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_plain_answer_and_authenticated_request(self):
        code, out, err = self.cli("17 + 25", "--reasoning", "medium", "--max-tokens", "99")
        self.assertEqual((code, out, err), (0, "42\n", ""))
        path, headers, body = self.received[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer synthetic-local-test-key")
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["messages"], [{"role": "user", "content": "17 + 25"}])
        self.assertEqual(body["reasoning_effort"], "medium")
        self.assertEqual(body["max_tokens"], 99)
        self.assertEqual(headers["X-Inkling-Timeout-Seconds"], "300")

    def test_file_prompt_and_json_preserve_usage(self):
        path = self.root / "prompt.txt"
        path.write_text("The prompt from a file")
        code, out, err = self.cli("--file", str(path), "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.reply)
        self.assertEqual(self.received[0][2]["messages"][0]["content"], "The prompt from a file")
        self.assertEqual(err, "")

    def test_stdin_and_stream_only_print_final_text(self):
        code, out, err = self.cli("--stream", stdin="stdin prompt")
        self.assertEqual((code, out, err), (0, "42\n", ""))
        self.assertNotIn("hidden", out)

    def test_incomplete_stream_is_an_error(self):
        self.incomplete = True
        code, out, err = self.cli("prompt", "--stream")
        self.assertEqual(code, 1)
        self.assertIn("before completion", err)

    def test_http_errors_do_not_echo_credentials(self):
        self.http_error = True
        code, out, err = self.cli("prompt")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("HTTP 401", err)
        self.assertNotIn("synthetic-local-test-key", err)

    def test_empty_or_conflicting_input_does_not_send_a_request(self):
        for args in [(), ("prompt", "--file", "-"), ("prompt", "--json", "--stream")]:
            code, _, _ = self.cli(*args)
            self.assertEqual(code, 1)
        self.assertEqual(self.received, [])

    def test_no_final_text_reports_reasoning_budget(self):
        self.reply["choices"][0]["message"]["content"] = None
        code, _, err = self.cli("prompt")
        self.assertEqual(code, 1)
        self.assertIn("reasoning budget", err)


class LocalConfigurationTests(unittest.TestCase):
    def test_resource_policy_rejects_unbounded_or_invalid_configuration(self):
        cfg = inkling.config()
        for field, values in {
            "sleep_idle_seconds": (0, -2, True),
            "max_output_tokens": (0, -1, True, 1048576),
            "request_timeout_seconds": (0, -1, True, 7201),
        }.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RuntimeError):
                        inkling.validate_config({**cfg, field: value})
        self.assertEqual(inkling.validate_config({**cfg, "sleep_idle_seconds": -1})["sleep_idle_seconds"], -1)

    def test_owned_job_keeps_existing_label_without_a_hardcoded_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "local/run"
            run.mkdir(parents=True)
            (run / "existing-label.plist").write_bytes(plistlib.dumps({
                "WorkingDirectory": str(root), "Label": "existing-label"}))
            (run / "unrelated.plist").write_bytes(plistlib.dumps({
                "WorkingDirectory": "/different/project", "Label": "unrelated"}))
            with patch.object(inkling, "ROOT", root), patch.object(inkling, "LOCAL", root / "local"):
                self.assertEqual(inkling.service_label(), "existing-label")
                (run / "existing-label.plist").unlink()
                self.assertTrue(inkling.service_label().startswith("local.inkling.server-"))

    def test_override_preserves_portable_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "local").mkdir()
            defaults = Path(__file__).resolve().parents[1] / "config/inference.toml"
            (root / "config/inference.toml").write_bytes(defaults.read_bytes())
            (root / "local/inference.toml").write_text("context = 65536\nthreads = 12\n")
            with patch.object(inkling, "ROOT", root), patch.object(inkling, "LOCAL", root / "local"):
                cfg = inkling.config()
            self.assertEqual(cfg["context"], 65536)
            self.assertEqual(cfg["threads"], 12)
            self.assertEqual(cfg["host"], "127.0.0.1")
            self.assertIn("context = 131072", defaults.read_text())

    def test_context_accepts_native_maximum_and_rejects_larger_windows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "local").mkdir()
            defaults = Path(__file__).resolve().parents[1] / "config/inference.toml"
            (root / "config/inference.toml").write_bytes(defaults.read_bytes())
            with patch.object(inkling, "ROOT", root), patch.object(inkling, "LOCAL", root / "local"):
                self.assertEqual(inkling.config()["context"], 131072)
                (root / "local/inference.toml").write_text("context = 1048576\n")
                self.assertEqual(inkling.config()["context"], 1048576)
                for context in (1048577, True):
                    (root / "local/inference.toml").write_text("context = " + str(context).lower() + "\n")
                    with self.assertRaisesRegex(RuntimeError, "Invalid context"):
                        inkling.config()

    def test_override_cannot_expose_api_or_add_unknown_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "local").mkdir()
            defaults = Path(__file__).resolve().parents[1] / "config/inference.toml"
            (root / "config/inference.toml").write_bytes(defaults.read_bytes())
            with patch.object(inkling, "ROOT", root), patch.object(inkling, "LOCAL", root / "local"):
                (root / "local/inference.toml").write_text('host = "0.0.0.0"\n')
                with self.assertRaisesRegex(RuntimeError, "127.0.0.1"):
                    inkling.config()
                (root / "local/inference.toml").write_text('unexpected = true\n')
                with self.assertRaisesRegex(RuntimeError, "Unknown"):
                    inkling.config()
                (root / "local/inference.toml").write_text('variant = "unbound"\n')
                with self.assertRaisesRegex(RuntimeError, "Unknown"):
                    inkling.config()

    def test_unbound_variant_preserves_alias_applies_sampling_and_passes_lora(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "local").mkdir()
            repo = Path(__file__).resolve().parents[1]
            (root / "config/inference.toml").write_bytes((repo / "config/inference.toml").read_bytes())
            (root / "config/versions.json").write_bytes((repo / "config/versions.json").read_bytes())
            (root / "local/inference.toml").write_text("context = 65536\ntemperature = 1.0\ntop_p = 1.0\n")
            with patch.object(inkling, "ROOT", root), \
                 patch.object(inkling, "LOCAL", root / "local"), \
                 patch.object(inkling, "server_path", return_value=Path("/usr/local/bin/llama-server")):
                base_cfg = inkling.config()
                unbound_cfg = inkling.config("unbound")
                base_args = inkling.arguments(base_cfg)
                unbound_args = inkling.arguments(unbound_cfg)
                with self.assertRaisesRegex(RuntimeError, "Unknown variant"):
                    inkling.config("nonexistent")
                with self.assertRaisesRegex(RuntimeError, "Unknown variant"):
                    inkling.validate_config({**base_cfg, "variant": "nonexistent"})
            self.assertNotIn("variant", base_cfg)
            self.assertEqual(unbound_cfg["variant"], "unbound")
            self.assertEqual(unbound_cfg["model_alias"], "inkling-2-mini")
            self.assertEqual(unbound_cfg["context"], 65536)
            self.assertEqual((unbound_cfg["temperature"], unbound_cfg["top_p"]), (0.6, 0.95))
            self.assertNotIn("--lora", base_args)
            self.assertIn("--lora", unbound_args)
            lora_arg = unbound_args[unbound_args.index("--lora") + 1]
            self.assertTrue(lora_arg.endswith("Inkling-2-Mini-Unbound-v2.1-LoRA-r64.gguf"))
            self.assertEqual(unbound_args[unbound_args.index("--temp") + 1], "0.6")
            self.assertEqual(unbound_args[unbound_args.index("--top-p") + 1], "0.95")

    def test_default_uses_merged_pi_and_base_variant_uses_unmerged_base(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "local").mkdir()
            repo = Path(__file__).resolve().parents[1]
            (root / "config/inference.toml").write_bytes((repo / "config/inference.toml").read_bytes())
            (root / "config/versions.json").write_bytes((repo / "config/versions.json").read_bytes())
            with patch.object(inkling, "ROOT", root), \
                 patch.object(inkling, "LOCAL", root / "local"), \
                 patch.object(inkling, "server_path", return_value=Path("/usr/local/bin/llama-server")):
                default_cfg = inkling.config()
                base_cfg = inkling.config("base")
                unbound_cfg = inkling.config("unbound")
                default_args = inkling.arguments(default_cfg)
                base_args = inkling.arguments(base_cfg)
                unbound_args = inkling.arguments(unbound_cfg)
            self.assertNotIn("variant", default_cfg)
            self.assertEqual(default_cfg["reasoning_effort"], "low")
            self.assertEqual(base_cfg["variant"], "base")
            self.assertEqual(base_cfg["reasoning_effort"], "low")
            self.assertTrue(default_args[default_args.index("--model") + 1].endswith("Inkling-2-Mini-UD-Q8_K_XL-pi-merged.gguf"))
            self.assertNotIn("--lora", default_args)
            self.assertTrue(base_args[base_args.index("--model") + 1].endswith("Inkling-2-Mini-UD-Q8_K_XL.gguf"))
            self.assertNotIn("--lora", base_args)
            self.assertTrue(unbound_args[unbound_args.index("--model") + 1].endswith("Inkling-2-Mini-UD-Q8_K_XL.gguf"))
            self.assertIn("--lora", unbound_args)


if __name__ == "__main__":
    unittest.main()
