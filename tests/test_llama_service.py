"""Exercise the gateway over real loopback sockets, without model inference."""
import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import llama_service


@contextlib.contextmanager
def gateway(mode="reply", *, limit=100, deadline=2):
    received = []
    entered = threading.Event()
    disconnected = threading.Event()
    stop = threading.Event()

    class Backend(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.respond()

        def do_POST(self):
            self.respond()

        def respond(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.loads(raw) if raw else None
            received.append((self.command, self.path, dict(self.headers), body))
            entered.set()
            if mode == "reply":
                data = json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if mode in ("stream", "crash", "complete_stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if mode != "stream":
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
            if mode in ("crash", "complete_stream"):
                chunk = b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
                if mode == "complete_stream":
                    chunk += b'data: [DONE]\n\n'
                self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                if mode == "complete_stream":
                    self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                self.close_connection = True
                return
            # A stalled non-streaming request sends no response headers. A
            # streaming request never finishes naturally. Both detect an actual
            # EOF from the gateway, rather than relying on a mocked close call.
            while not stop.is_set():
                readable, _, _ = select.select([self.connection], [], [], 0.02)
                if readable and self.connection.recv(1) == b"":
                    disconnected.set()
                    return
                if mode == "stream":
                    try:
                        self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                        self.wfile.flush()
                    except OSError:
                        # Read the socket after a failed write to distinguish
                        # genuine peer closure from a response deadline alone.
                        try:
                            if self.connection.recv(1) == b"":
                                disconnected.set()
                        except OSError:
                            pass
                        return

    backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    backend.daemon_threads = True
    config = {"context": 131072, "max_output_tokens": limit, "request_timeout_seconds": deadline}
    handler = llama_service.handler_class(config, "public-key", backend.server_port, "private-key")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threads = [threading.Thread(target=item.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
               for item in (backend, server)]
    for thread in threads:
        thread.start()
    try:
        yield server.server_port, received, entered, disconnected
    finally:
        stop.set()
        for item in (server, backend):
            item.shutdown()
            item.server_close()
        for thread in threads:
            thread.join(2)


def request(port, path="/v1/chat/completions", body=None, *, method="POST", headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    actual_headers = {"Authorization": "Bearer public-key", "Content-Type": "application/json"}
    if headers is not None:
        actual_headers = headers
    data = json.dumps(body if body is not None else {"messages": []}) if method == "POST" else None
    try:
        connection.request(method, path, data, actual_headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


class GatewayAdmissionTests(unittest.TestCase):
    def test_authentication_precedes_backend_access_for_reads_and_generation(self):
        with gateway() as (port, received, _, _):
            for method, path in (("GET", "/health"), ("POST", "/v1/chat/completions")):
                for headers in ({}, {"Authorization": "Bearer wrong"}, {"x-api-key": "wrong"}):
                    self.assertEqual(request(port, path, method=method, headers=headers)[0], 401)
            self.assertEqual(received, [])
            self.assertEqual(request(port, headers={"x-api-key": "public-key"})[0], 200)
            self.assertEqual(request(port, "/health", method="GET")[0], 200)
            self.assertEqual(len(received), 2)
            for _, _, headers, _ in received:
                self.assertEqual(headers["Authorization"], "Bearer private-key")
                self.assertNotIn("x-api-key", {key.lower(): value for key, value in headers.items()})

    def test_output_aliases_are_normalized_for_each_generation_protocol(self):
        routes = (("/completion", "n_predict"), ("/completions", "max_tokens"),
                  ("/v1/completions", "max_tokens"), ("/chat/completions", "max_tokens"),
                  ("/v1/chat/completions", "max_tokens"), ("/v1/messages", "max_tokens"),
                  ("/v1/responses", "max_output_tokens"))
        with gateway() as (port, received, _, _):
            for path, expected in routes:
                for alias in ("n_predict", "max_tokens", "max_completion_tokens", "max_output_tokens"):
                    with self.subTest(path=path, alias=alias):
                        body = {"prompt": "hello", "messages": [], alias: 17, "stream": False}
                        self.assertEqual(request(port, path, body)[0], 200)
                        forwarded = received[-1][3]
                        self.assertEqual(forwarded[expected], 17)
                        self.assertEqual(set(forwarded) & {"n_predict", "max_tokens", "max_completion_tokens", "max_output_tokens"}, {expected})

    def test_omitted_output_budget_has_a_finite_default(self):
        for limit, expected in ((100, 100), (6000, 4096)):
            with self.subTest(limit=limit), gateway(limit=limit) as (port, received, _, _):
                self.assertEqual(request(port)[0], 200)
                self.assertEqual(received[0][3]["max_tokens"], expected)

    def test_invalid_or_conflicting_limits_never_reach_backend(self):
        cases = [{"max_tokens": value} for value in (0, -1, 101, True, 1.5, "10", None)]
        cases += [{"max_tokens": 10, "max_completion_tokens": 11},
                  {"n": 2}, {"n_cmpl": 2}, {"n": 1, "n_cmpl": 2},
                  {"best_of": 2}, {"n": True}, {"best_of": 0},
                  {"stream": 1}, {"stream": "true"}]
        with gateway() as (port, received, _, _):
            for body in cases:
                with self.subTest(body=body):
                    self.assertEqual(request(port, body={"messages": [], **body})[0], 400)
            self.assertEqual(received, [])
            self.assertEqual(request(port, body={"max_tokens": 17, "n_predict": 17})[0], 200)
            self.assertEqual(received[0][3]["max_tokens"], 17)

    def test_multiple_native_prompts_cannot_bypass_single_output_budget(self):
        with gateway() as (port, received, _, _):
            for path in ("/completion", "/completions", "/v1/completions"):
                for prompt in (["first", "second"], [[1, 2], [3, 4]], [1, 2, 3]):
                    self.assertEqual(request(port, path, {"prompt": prompt})[0], 400)
            self.assertEqual(received, [])

    def test_only_allowed_routes_reach_backend(self):
        with gateway() as (port, received, _, _):
            for path in ("/infill", "/v1/embeddings", "/tokenize", "/props", "/slots/0?action=restore",
                         "/v1/chat/completions/", "/v1/chat%2fcompletions"):
                self.assertEqual(request(port, path)[0], 404)
            self.assertEqual(request(port, method="GET")[0], 404)
            self.assertEqual(received, [])

    def test_resumable_stream_header_is_not_forwarded(self):
        headers = {"Authorization": "Bearer public-key", "X-Conversation-Id": "resume-me",
                   "anthropic-version": "2023-06-01", "Accept": "text/event-stream"}
        with gateway() as (port, received, _, _):
            self.assertEqual(request(port, "/v1/messages", {"max_tokens": 20}, headers=headers)[0], 200)
            forwarded = {key.lower(): value for key, value in received[0][2].items()}
            self.assertNotIn("x-conversation-id", forwarded)
            self.assertEqual(forwarded["anthropic-version"], "2023-06-01")
            self.assertEqual(forwarded["accept"], "text/event-stream")


class GatewayCancellationTests(unittest.TestCase):
    def test_deadline_cuts_stream_even_while_tokens_keep_arriving(self):
        with gateway("stream", deadline=0.25) as (port, _, entered, disconnected):
            started = time.monotonic()
            with self.assertRaises(http.client.IncompleteRead) as cut:
                request(port, body={"messages": [], "stream": True})
            body = cut.exception.partial
            elapsed = time.monotonic() - started
            self.assertTrue(entered.is_set())
            self.assertIn(b"data:", body)
            self.assertNotIn(b"[DONE]", body)
            self.assertLess(elapsed, 1.5)
            self.assertGreater(elapsed, 0.15)
            self.assertTrue(disconnected.wait(1), "Backend did not receive EOF after stream deadline")

    def test_backend_crash_is_a_transport_error_but_complete_stream_succeeds(self):
        with gateway("crash") as (port, _, _, _):
            with self.assertRaises(http.client.IncompleteRead) as cut:
                request(port, body={"stream": True})
            self.assertIn(b"data:", cut.exception.partial)
        with gateway("complete_stream") as (port, _, _, _):
            status, body = request(port, body={"stream": True})
            self.assertEqual(status, 200)
            self.assertIn(b"[DONE]", body)

    def test_stalled_nonstream_request_gets_504_and_closes_backend(self):
        with gateway("stall", deadline=0.2) as (port, _, _, disconnected):
            status, body = request(port)
            self.assertEqual(status, 504)
            self.assertIn("deadline", json.loads(body)["error"]["message"])
            self.assertTrue(disconnected.wait(1), "Backend did not receive EOF after request deadline")

    def test_client_disconnect_before_response_cancels_backend(self):
        with gateway("stall", deadline=3) as (port, _, entered, disconnected):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                connection.request("POST", "/v1/chat/completions", json.dumps({"messages": []}),
                                   {"Authorization": "Bearer public-key"})
                self.assertTrue(entered.wait(1), "Request never reached backend")
                connection.close()
                self.assertTrue(disconnected.wait(1), "Backend stayed active after client disconnected")
            finally:
                connection.close()

    def test_client_timeout_can_shorten_but_cannot_extend_server_deadline(self):
        for requested, server_deadline in (("0.1", 2), ("100", 0.2)):
            with self.subTest(requested=requested), gateway("stall", deadline=server_deadline) as (port, _, _, eof):
                started = time.monotonic()
                status, _ = request(port, headers={"Authorization": "Bearer public-key",
                                                  "X-Inkling-Timeout-Seconds": requested})
                self.assertEqual(status, 504)
                self.assertLess(time.monotonic() - started, 1.5)
                self.assertTrue(eof.wait(1))

    def test_slow_request_body_cannot_extend_absolute_deadline(self):
        with gateway(deadline=0.2) as (port, received, _, _):
            with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
                client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                               b"Authorization: Bearer public-key\r\nContent-Length: 1000\r\n\r\n{")
                stop = threading.Event()

                def drip():
                    while not stop.wait(0.03):
                        try:
                            client.sendall(b" ")
                        except OSError:
                            return

                sender = threading.Thread(target=drip, daemon=True)
                sender.start()
                started = time.monotonic()
                try:
                    # A cutoff with unread input can surface as EOF or TCP reset.
                    with contextlib.suppress(ConnectionResetError):
                        while client.recv(1024):
                            pass
                    self.assertLess(time.monotonic() - started, 1.5)
                finally:
                    stop.set()
                    sender.join(1)
                self.assertEqual(received, [])

    def test_invalid_client_timeout_is_rejected_without_backend_work(self):
        with gateway() as (port, received, _, _):
            for value in ("0", "-1", "nan", "inf", "bad"):
                self.assertEqual(request(port, headers={"Authorization": "Bearer public-key",
                                                       "X-Inkling-Timeout-Seconds": value})[0], 400)
            self.assertEqual(received, [])


class ChildCleanupTests(unittest.TestCase):
    def test_interrupted_supervisor_reaps_child_and_removes_private_state(self):
        child = Mock(pid=123)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("fake-model", 5), 0]
        arguments = ["fake-model", "--port", "8088", "--api-key-file", "public-key-file"]
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            with patch.object(llama_service.subprocess, "Popen", return_value=child) as popen, \
                 patch.object(llama_service.ThreadingHTTPServer, "handle_request", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    llama_service.serve({"host": "127.0.0.1", "port": 0}, arguments, "public-key", run)
            child.terminate.assert_called_once()
            child.kill.assert_called_once()
            self.assertEqual(child.wait.call_count, 2)
            self.assertFalse((run / "backend.json").exists())
            self.assertEqual(list(run.glob("backend-key-*")), [])
            command = popen.call_args.args[0]
            self.assertNotEqual(command[command.index("--api-key-file") + 1], "public-key-file")
            self.assertEqual(arguments[-1], "public-key-file")

    def test_busy_public_port_does_not_start_child(self):
        with socket.socket() as listener, tempfile.TemporaryDirectory() as temp:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with patch.object(llama_service.subprocess, "Popen") as popen:
                with self.assertRaises(OSError):
                    llama_service.serve({"host": "127.0.0.1", "port": listener.getsockname()[1]}, [],
                                        "public-key", Path(temp))
                popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
