import subprocess
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inkling
import setup


class LifecycleTests(unittest.TestCase):
    def test_missing_extraction_filter_fails_before_setup_writes_or_downloads(self):
        with tempfile.TemporaryDirectory() as temp:
            local = Path(temp) / "local"
            with patch.object(setup, "LOCAL", local), \
                 patch.object(setup.platform, "system", return_value="Darwin"), \
                 patch.object(setup.platform, "machine", return_value="arm64"), \
                 patch.object(setup.tarfile, "data_filter", None, create=True), \
                 patch.object(setup, "download") as download:
                with self.assertRaisesRegex(RuntimeError, "tarfile data filter support"):
                    setup.setup()
                download.assert_not_called()
                self.assertFalse(local.exists())

    def test_gateway_without_valid_native_pid_cannot_report_its_own_resources(self):
        with tempfile.TemporaryDirectory() as temp:
            local = Path(temp)
            (local / "run").mkdir()
            state = local / "run/backend.json"
            with patch.object(inkling, "LOCAL", local), \
                 patch.object(inkling, "active_config", return_value={"sleep_idle_seconds": 300}):
                for value in (None, {}, {"supervisor_pid": 99, "pid": 222},
                              {"supervisor_pid": 111, "pid": "222"}):
                    if value is not None:
                        state.write_text(json.dumps(value))
                    with self.assertRaisesRegex(RuntimeError, "Native model PID"):
                        inkling.backend_pid({"pid": 111})
                    self.assertEqual(inkling.backend_pid({"pid": 111}, strict=False), 111)
                state.write_text(json.dumps({"supervisor_pid": 111, "pid": 222}))
                self.assertEqual(inkling.backend_pid({"pid": 111}), 222)
                state.unlink()
            with patch.object(inkling, "LOCAL", local), patch.object(inkling, "active_config", return_value={}):
                self.assertEqual(inkling.backend_pid({"pid": 111}), 111)

    def test_live_listener_is_busy_but_closed_connection_can_restart(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            cfg = {"host": "127.0.0.1", "port": listener.getsockname()[1]}
            self.assertTrue(inkling.port_busy(cfg))
            with socket.create_connection((cfg["host"], cfg["port"])) as client:
                accepted, _ = listener.accept()
                accepted.close()
        self.assertFalse(inkling.port_busy(cfg))

    def test_foreign_launchd_label_is_never_stopped(self):
        output = subprocess.CompletedProcess([], 0, "\tpath = /another/project/server.plist\n\tpid = 123\n", "")
        with patch.object(inkling.subprocess, "run", return_value=output) as run:
            with self.assertRaisesRegex(RuntimeError, "another project"):
                inkling.down()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][1], "print")

    def test_busy_port_does_not_start_or_stop_anything(self):
        with patch.object(inkling, "job", return_value=None), patch.object(inkling, "prerequisites"), patch.object(inkling, "port_busy", return_value=True), patch.object(inkling.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "already in use"):
                inkling.up()
            run.assert_not_called()

    def test_repeat_start_preserves_running_configuration(self):
        with patch.object(inkling, "job", return_value={"pid": 123}), \
             patch.object(inkling, "ready", return_value=True), \
             patch.object(inkling, "active_config", return_value=inkling.config()), \
             patch.object(inkling, "setup") as setup_fn, \
             patch.object(inkling.subprocess, "run") as run:
            inkling.up()
            run.assert_not_called()
            setup_fn.assert_not_called()

    def test_switching_variant_while_running_requires_down_first(self):
        with patch.object(inkling, "job", return_value={"pid": 123}), \
             patch.object(inkling, "ready", return_value=True), \
             patch.object(inkling, "active_config", return_value=inkling.config()), \
             patch.object(inkling.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "Run ./inkling down before starting unbound"):
                inkling.up("unbound")
            run.assert_not_called()
        with patch.object(inkling, "job", return_value={"pid": 123}), \
             patch.object(inkling, "ready", return_value=True), \
             patch.object(inkling, "active_config", return_value=inkling.config("unbound")), \
             patch.object(inkling.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "Run ./inkling down before starting default"):
                inkling.up()
            inkling.up("unbound")
            run.assert_not_called()

    def test_missing_parts_bootstrap_before_starting(self):
        failed_start = subprocess.CompletedProcess([], 1, "", "synthetic bootstrap refusal")
        cfg = inkling.config()
        with tempfile.TemporaryDirectory() as temp:
            local = Path(temp)
            (local / "run").mkdir()
            with patch.object(inkling, "config", return_value=cfg), \
                 patch.object(inkling, "job", return_value=None), \
                 patch.object(inkling, "port_busy", return_value=False), \
                 patch.object(inkling, "missing_parts", return_value=True), \
                 patch.object(inkling, "setup") as setup, \
                 patch.object(inkling, "prerequisites") as prerequisites, \
                 patch.object(inkling, "arguments", return_value=[]), \
                 patch.object(inkling.subprocess, "run", return_value=failed_start), \
                 patch.object(inkling, "LOG", local / "logs/server.log"), \
                 patch.object(inkling, "PLIST", local / "run/server.plist"), \
                 patch.object(inkling, "LOCAL", local):
                with self.assertRaisesRegex(RuntimeError, "Could not start"):
                    inkling.up()
                setup.assert_called_once()
                prerequisites.assert_called_once()

    def test_launchd_access_error_is_not_reported_as_stopped(self):
        output = subprocess.CompletedProcess([], 1, "", "Operation not permitted")
        with patch.object(inkling.subprocess, "run", return_value=output):
            with self.assertRaisesRegex(RuntimeError, "Cannot read launchd"):
                inkling.job()


if __name__ == "__main__":
    unittest.main()
