"""Bounded, authenticated loopback gateway for the pinned llama.cpp child.

The child uses a different key and port. Closing its request socket cancels
ordinary generation in the pinned runtime; resumable-stream headers are never
forwarded. launchd owns this process and its process group.
"""
import argparse
import contextlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit


GENERATE = {
    "/completion": "n_predict",
    "/completions": "max_tokens",
    "/v1/completions": "max_tokens",
    "/chat/completions": "max_tokens",
    "/v1/chat/completions": "max_tokens",
    "/v1/messages": "max_tokens",
    "/v1/responses": "max_output_tokens",
}
READ = {"/health", "/v1/models", "/models", "/props", "/slots", "/metrics"}
TOKEN_LIMITS = {"n_predict", "max_tokens", "max_completion_tokens", "max_output_tokens"}


def bounded_request(body, path, limit):
    if not isinstance(body, dict):
        raise ValueError("Request must be a JSON object.")
    budgets = [body[key] for key in TOKEN_LIMITS if key in body]
    if any(type(value) is not int or not 0 < value <= limit for value in budgets):
        raise ValueError(f"Output budget must be an integer from 1 through {limit}.")
    if len(set(budgets)) > 1:
        raise ValueError("Conflicting output budgets.")
    for key in ("n", "n_cmpl", "best_of"):
        if key in body and (type(body[key]) is not int or body[key] != 1):
            raise ValueError("Only one completion per request is supported.")
    if "stream" in body and type(body["stream"]) is not bool:
        raise ValueError("stream must be boolean.")
    # Native prompt arrays can create multiple jobs from one request.
    if path in ("/completion", "/completions", "/v1/completions"):
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("Completion requests require one text prompt.")
    value = {key: val for key, val in body.items() if key not in TOKEN_LIMITS}
    value[GENERATE[path]] = budgets[0] if budgets else min(4096, limit)
    return value


def shutdown(sock):
    if sock is not None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)


def handler_class(cfg, api_key, backend_port, backend_key):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass  # No prompts, credentials, or request paths in logs.

        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def error(self, status, message):
            data = json.dumps({"error": {"message": message, "type": "request_error"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            supplied = self.headers.get("Authorization", "")
            alternative = self.headers.get("x-api-key", "")
            return hmac.compare_digest(supplied.encode(), ("Bearer " + api_key).encode()) or (
                bool(alternative) and hmac.compare_digest(alternative.encode(), api_key.encode()))

        def do_GET(self):
            self.handle_request(False)

        def do_POST(self):
            self.handle_request(True)

        def handle_request(self, post):
            self.close_connection = True
            try:
                if not self.authorized():
                    self.error(401, "Authentication required.")
                    return
                path = urlsplit(self.path).path
                if (post and path not in GENERATE) or (not post and path not in READ):
                    self.error(404, "Endpoint not supported by the bounded local service.")
                    return
                budget = cfg["request_timeout_seconds"]
                requested = self.headers.get("X-Inkling-Timeout-Seconds")
                if requested is not None:
                    try:
                        requested = float(requested)
                        if not math.isfinite(requested) or requested <= 0:
                            raise ValueError()
                        budget = min(budget, requested)
                    except ValueError:
                        self.error(400, "Request timeout must be positive and finite.")
                        return
                deadline = time.monotonic() + budget
                data = None
                if post:
                    try:
                        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                            raise ValueError("One Content-Length is required; chunked requests are unsupported.")
                        size = int(self.headers["Content-Length"])
                        if not 0 < size <= 16 * 1024 * 1024:
                            raise ValueError("Request size must be from 1 byte through 16 MiB.")
                        self.connection.settimeout(min(30, budget))
                        # The body read has its own absolute deadline, even for a slow sender.
                        timer = threading.Timer(min(30, budget), shutdown, (self.connection,))
                        timer.start()
                        try:
                            raw = self.rfile.read(size)
                        finally:
                            timer.cancel()
                            timer.join()
                        if len(raw) != size:
                            raise ValueError("Incomplete request body.")
                        body = bounded_request(json.loads(raw), path,
                                               min(cfg["max_output_tokens"], cfg["context"] - 1))
                        data = json.dumps(body, allow_nan=False).encode()
                    except (ValueError, UnicodeError, TimeoutError) as exc:
                        self.error(400, str(exc) if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError)
                                   else "Invalid request body.")
                        return
                if time.monotonic() >= deadline:
                    self.error(504, "Request deadline exceeded before forwarding.")
                    return
                self.forward(path, data, deadline)
            except (BrokenPipeError, ConnectionError, TimeoutError, OSError):
                pass

        def forward(self, path, data, deadline):
            upstream = http.client.HTTPConnection("127.0.0.1", backend_port,
                                                  timeout=max(0.01, min(5, deadline - time.monotonic())))
            done = threading.Event()
            sent = threading.Event()
            reason = []
            backend_socket = None

            def watch():
                while not done.wait(0.05):
                    cause = None
                    if time.monotonic() >= deadline:
                        cause = "deadline"
                    else:
                        try:
                            readable, _, _ = select.select([self.connection], [], [], 0)
                            if readable and not self.connection.recv(1, socket.MSG_PEEK):
                                cause = "disconnect"
                        except OSError:
                            cause = "disconnect"
                    if cause:
                        reason.append(cause)
                        shutdown(backend_socket)
                        if sent.is_set() or cause == "disconnect":
                            shutdown(self.connection)
                        return

            watcher = threading.Thread(target=watch, daemon=True)
            try:
                upstream.connect()
                backend_socket = upstream.sock
                backend_socket.settimeout(max(0.01, deadline - time.monotonic()))
                watcher.start()
                # Deliberately exclude X-Conversation-Id: resumable streams survive disconnect.
                headers = {"Authorization": "Bearer " + backend_key, "Connection": "close"}
                for key in ("anthropic-version", "anthropic-beta", "Accept"):
                    if key in self.headers:
                        headers[key] = self.headers[key]
                if data is not None:
                    headers["Content-Type"] = "application/json"
                upstream.request("POST" if data is not None else "GET", path, data, headers)
                response = upstream.getresponse()
                if reason or time.monotonic() >= deadline:
                    raise TimeoutError()
                sent.set()
                self.send_response(response.status)
                chunked = response.length is None
                for key, value in response.getheaders():
                    if key.lower() in ("content-type", "retry-after") or (
                            key.lower() == "content-length" and not chunked):
                        self.send_header(key, value)
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = response.read1(65536)
                    if reason or time.monotonic() >= deadline:
                        raise TimeoutError()
                    if not chunk:
                        break
                    self.wfile.write((f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n") if chunked else chunk)
                    self.wfile.flush()
                if chunked:
                    # Only a clean backend completion receives the final chunk.
                    # Cuts and crashes must be transport errors for ordinary SDKs.
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            except (OSError, http.client.HTTPException):
                if not sent.is_set() and "disconnect" not in reason:
                    expired = "deadline" in reason or time.monotonic() >= deadline
                    self.error(504 if expired else 502,
                               "Request deadline exceeded; generation cancelled." if expired
                               else "Local model service unavailable.")
            finally:
                # shutdown, rather than close alone, unblocks the runtime's disconnect check.
                shutdown(backend_socket)
                done.set()
                if watcher.ident is not None:
                    watcher.join()
                upstream.close()
    return Handler


def serve(cfg, native_arguments, api_key, run_dir):
    # Bind the public socket first; refuse a busy port before starting a model.
    server = ThreadingHTTPServer((cfg["host"], cfg["port"]), BaseHTTPRequestHandler)
    server.daemon_threads = True
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        backend_port = probe.getsockname()[1]
    child = None
    state = run_dir / "backend.json"
    key_path = None
    try:
        backend_key = secrets.token_urlsafe(32)
        fd, name = tempfile.mkstemp(prefix="backend-key-", dir=run_dir)
        key_path = Path(name)
        with os.fdopen(fd, "w") as handle:
            handle.write(backend_key)
        command = list(native_arguments)
        command[command.index("--port") + 1] = str(backend_port)
        command[command.index("--api-key-file") + 1] = str(key_path)
        child = subprocess.Popen(command)  # Remain in launchd's owned process group.
        state.write_text(json.dumps({"supervisor_pid": os.getpid(), "pid": child.pid}))
        state.chmod(0o600)
        server.RequestHandlerClass = handler_class(cfg, api_key, backend_port, backend_key)
        server.timeout = 0.2
        while child.poll() is None:
            server.handle_request()
        raise RuntimeError("Native model process exited.")
    finally:
        server.server_close()
        if child is not None:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        state.unlink(missing_ok=True)
        if key_path is not None:
            key_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    import inkling
    cfg = inkling.validate_config(json.loads(args.config.read_text()))
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        serve(cfg, inkling.arguments(cfg), inkling.KEY.read_text().strip(), args.config.parent)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
