"""Authenticated local adapter for the pinned mlx-lm server.

The upstream request/response and generation hooks are from mlx-lm PR #2086,
commit 0c4c99192230f1943dd468d297f0b8a64ae7b7c2. Inkling's response markers
follow the original checkpoint's tokenizer_config.json and chat_template.jinja
at ed40e7da625f594fc9c4990f5f66be24873c22d7. No model code is copied here.
"""
import argparse
import copy
import hmac
from http.server import ThreadingHTTPServer
import io
import json
import logging
from pathlib import Path
import signal
import sys
import threading


class RequestError(ValueError):
    pass


def normalize_request(body, cfg):
    """Reject routing/template overrides; keep supported OpenAI request fields."""
    if not isinstance(body,dict):
        raise RequestError("Request must be a JSON object.")
    allowed = {"model","messages","tools","tool_choice","parallel_tool_calls",
               "max_tokens","max_completion_tokens","temperature","top_p","top_k","min_p",
               "stream","stream_options","stop","logprobs","top_logprobs","seed",
               "repetition_penalty","repetition_context_size","presence_penalty",
               "presence_context_size","frequency_penalty","frequency_context_size",
               "logit_bias","xtc_probability","xtc_threshold","reasoning_effort",
               "chat_template_kwargs"}
    if set(body) - allowed:
        raise RequestError("Request contains unsupported options.")
    if body.get("model",cfg["model_alias"]) != cfg["model_alias"]:
        raise RequestError("Unknown model alias.")
    if body.get("tool_choice","auto") not in ("auto","none"):
        raise RequestError("Only automatic or disabled tool selection is supported.")
    if "parallel_tool_calls" in body and type(body["parallel_tool_calls"]) is not bool:
        raise RequestError("parallel_tool_calls must be boolean.")
    messages = body.get("messages")
    if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) for m in messages):
        raise RequestError("messages must be a nonempty array of objects.")
    if any(m.get("role") not in ("system","user","assistant","tool") for m in messages):
        raise RequestError("Unsupported message role.")
    for message in messages:
        content = message.get("content")
        if content is None or isinstance(content,str):
            continue
        if not isinstance(content,list):
            raise RequestError("Unsupported message content.")
        for part in content:
            if not isinstance(part,dict):
                raise RequestError("Unsupported message part.")
            kind = part.get("type")
            if kind == "text" and isinstance(part.get("text"),str):
                continue
            if kind not in ("image_url","input_image","image"):
                raise RequestError("Only text and inline images are supported.")
            url = part.get("image_url",part.get("image"))
            url = url.get("url") if isinstance(url,dict) else url
            if not isinstance(url,str) or not url.startswith("data:image/") or ";base64," not in url:
                raise RequestError("Image input must be an inline base64 data URL.")
    tools = body.get("tools")
    if tools is not None and (not isinstance(tools,list) or any(
            not isinstance(t,dict) or t.get("type") != "function"
            or not isinstance(t.get("function"),dict)
            or not isinstance(t["function"].get("name"),str) for t in tools)):
        raise RequestError("tools must contain function definitions.")
    nested = body.get("chat_template_kwargs",{})
    if not isinstance(nested,dict) or set(nested) - {"reasoning_effort"}:
        raise RequestError("Only reasoning_effort can be passed to the chat template.")
    effort = body.get("reasoning_effort",nested.get("reasoning_effort",cfg["reasoning_effort"]))
    if effort not in ("low","medium","high"):
        raise RequestError("reasoning_effort must be low, medium, or high.")
    if "reasoning_effort" in nested and nested["reasoning_effort"] != effort:
        raise RequestError("Conflicting reasoning settings.")
    for key in ("max_tokens","max_completion_tokens"):
        if key in body and (type(body[key]) is not int or not 0 < body[key] < cfg["context"]):
            raise RequestError("Token budget must be positive and smaller than the context window.")
    if ("max_tokens" in body and "max_completion_tokens" in body
            and body["max_tokens"] != body["max_completion_tokens"]):
        raise RequestError("Conflicting token budgets.")
    if "stream" in body and type(body["stream"]) is not bool:
        raise RequestError("stream must be boolean.")
    value = copy.deepcopy(body)
    value["model"] = "default_model"  # The only route installed in ModelProvider.
    value["chat_template_kwargs"] = {"reasoning_effort":effort}
    if body.get("tool_choice") == "none":
        value["tools"] = []
    value.pop("reasoning_effort",None)
    value.pop("tool_choice",None)
    value.pop("parallel_tool_calls",None)
    return value


def parse_tool_call(text, tools):
    """Inkling emits {name: string, args: object}, as its template specifies."""
    value = json.loads(text)
    if (not isinstance(value,dict) or set(value) != {"name","args"}
            or not isinstance(value["name"],str) or not isinstance(value["args"],dict)):
        raise ValueError("Invalid Inkling tool call.")
    names = {t["function"]["name"] for t in tools or []}
    if value["name"] not in names:
        raise ValueError("The model requested an undeclared tool.")
    return {"name":value["name"], "arguments":value["args"]}


class InklingTokenizer:
    """Add the model's explicit response format to the upstream tokenizer."""
    has_thinking = True
    has_tool_calling = True
    think_start = "<|content_thinking|>"
    think_end = "<|end_message|>"
    tool_call_start = "<|content_invoke_tool_json|>"
    tool_call_end = "<|end_message|>"
    tool_parser = staticmethod(parse_tool_call)
    structural_markers = ()
    response_initial_state = "header"
    response_transitions = {
        "header":[("<|content_thinking|>","reasoning"), ("<|content_text|>","normal"),
                  ("<|content_tool_error|>","normal"), ("<|content_invoke_tool_text|>","normal"),
                  ("<|content_invoke_tool_json|>","tool"), ("<|content_model_end_sampling|>","stop")],
        "normal":[("<|end_message|>","header"), ("<|message_model|>","header"),
                  ("<|content_model_end_sampling|>","stop")],
        "reasoning":[("<|end_message|>","header"), ("<|content_model_end_sampling|>","stop")],
    }

    def __init__(self, tokenizer):
        self._base = tokenizer
        vocab = tokenizer.get_vocab()
        required = ("<|message_model|>", self.think_start, self.think_end,
                    self.tool_call_start, "<|content_text|>", "<|content_model_end_sampling|>")
        if any(token not in vocab for token in required):
            raise ValueError("The checkpoint does not have the expected Inkling response markers.")

    def __getattr__(self, name):
        return getattr(self._base,name)

    def __len__(self):
        return len(self._base)

    def apply_chat_template(self, *args, **kwargs):
        # The image generation path inspects this method on the tokenizer type.
        return self._base.apply_chat_template(*args, **kwargs)

    def _rfind(self, prompt, marker, start=None, end=None):
        encoded = tuple(self._base.encode(marker,add_special_tokens=False))
        lower = max(0, start or 0)
        upper = len(prompt) if end is None else min(len(prompt), max(0, end))
        for index in range(upper-len(encoded),lower-1,-1):
            if tuple(prompt[index:index+len(encoded)]) == encoded:
                return index
        return -1

    def rfind_think_start(self, prompt, start=None, end=None):
        return self._rfind(prompt,self.think_start,start,end)

    def rfind_think_end(self, prompt, start=None, end=None):
        return self._rfind(prompt,self.think_end,start,end)


def adapter_classes(upstream, cfg, api_key):
    """Use injectable upstream classes so admission can be tested without MLX."""
    generation_lock = threading.Lock()

    class ModelProvider(upstream.ModelProvider):
        def _load(self, *args, **kwargs):
            super()._load(*args,**kwargs)
            self.tokenizer = InklingTokenizer(self.tokenizer)

    class ResponseGenerator(upstream.ResponseGenerator):
        def _tokenize(self, tokenizer, request, args):
            result = super()._tokenize(tokenizer,request,args)
            if len(result[0]) + args.max_tokens > cfg["context"]:
                raise RequestError("Prompt and output budget exceed the configured context window.")
            return result

    class Handler(upstream.APIHandler):
        # Do not log request paths, bodies, headers, or upstream parse exceptions.
        def log_message(self, format, *args):
            pass

        def _json(self, status, value):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self):
            supplied = self.headers.get("Authorization","")
            if not hmac.compare_digest(supplied.encode(),("Bearer " + api_key).encode()):
                self._json(401,{"error":{"message":"Authentication required."}})
                return False
            return True

        def do_OPTIONS(self):
            if self._authorized():
                self._json(405,{"error":{"message":"Method not supported."}})

        def do_GET(self):
            if not self._authorized():
                return
            if self.path == "/health":
                loaded = self.response_generator.model_provider.tokenizer is not None
                healthy = loaded and self.response_generator.is_healthy
                self._json(200 if healthy else 503,{"status":"ok" if healthy else "unavailable"})
            elif self.path == "/v1/models":
                self._json(200,{"object":"list", "data":[{"id":cfg["model_alias"],"object":"model"}]})
            else:
                self._json(404,{"error":{"message":"Endpoint not found."}})

        def do_POST(self):
            if not self._authorized():
                return
            if self.path != "/v1/chat/completions":
                self._json(404,{"error":{"message":"Endpoint not found."}})
                return
            if not generation_lock.acquire(blocking=False):
                self._json(429,{"error":{"message":"The single MLX slot is busy."}})
                return
            try:
                try:
                    if self.headers.get("Transfer-Encoding"):
                        raise RequestError("Transfer-Encoding is not supported.")
                    length = int(self.headers.get("Content-Length","0"))
                    if not 0 < length <= 16 * 1024 * 1024:
                        raise RequestError("Request size must be from 1 byte through 16 MiB.")
                    self.connection.settimeout(30)
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise RequestError("Incomplete request body.")
                    body = normalize_request(json.loads(raw),cfg)
                    encoded = json.dumps(body,allow_nan=False).encode()
                except (ValueError,UnicodeError,TimeoutError):
                    self._json(400,{"error":{"message":"Invalid or unsupported chat request."}})
                    return
                # The upstream parser reads the already validated body. Its streaming
                # and tool-call response logic remains unchanged.
                self.rfile = io.BytesIO(encoded)
                self.headers.replace_header("Content-Length",str(len(encoded)))
                super().do_POST()
            finally:
                generation_lock.release()

        def _public_response(self, value):
            value["model"] = cfg["model_alias"]
            value["inkling_metadata"] = {
                "effective_reasoning_effort":self.chat_template_kwargs["reasoning_effort"],
                "context":cfg["context"]}
            return value

        def generate_response(self, *args, **kwargs):
            return self._public_response(super().generate_response(*args,**kwargs))

        def completion_usage_response(self, *args, **kwargs):
            return self._public_response(super().completion_usage_response(*args,**kwargs))

    return ModelProvider, ResponseGenerator, Handler


def upstream_arguments(cfg, model):
    """Explicit defaults for the pinned upstream ModelProvider/ResponseGenerator."""
    return argparse.Namespace(
        model=str(model), adapter_path=None, draft_model=None, pipeline=False,
        trust_remote_code=False, chat_template="", use_default_chat_template=False,
        chat_template_args={"reasoning_effort":cfg["reasoning_effort"]},
        allowed_origins=[], num_draft_tokens=0, temp=cfg["temperature"],
        top_p=cfg["top_p"], top_k=cfg["top_k"], min_p=cfg["min_p"],
        max_tokens=min(4096,cfg["context"]-1), decode_concurrency=1, prompt_concurrency=1,
        prefill_step_size=2048, prompt_cache_size=4, prompt_cache_bytes=2*1024**3,
        kv_bits=None, kv_group_size=64, quantized_kv_start=5000)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Authenticated local MLX adapter")
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--api-key-file",required=True,type=Path)
    args = parser.parse_args(argv)
    from mlx_backend import validate_config
    cfg = validate_config(json.loads(args.config.read_text()))
    if args.api_key_file.is_symlink() or args.api_key_file.stat().st_mode & 0o077:
        raise ValueError("API key must be a private regular file.")
    key = args.api_key_file.read_text().strip()
    if not key:
        raise ValueError("API key is empty.")
    import mlx_lm.server as upstream
    upstream.maybe_set_recommended_wired_limit()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    provider_class, generator_class, handler_class = adapter_classes(upstream,cfg,key)
    generator = None
    def handler(*params, **kwargs):
        return handler_class(generator,*params,system_fingerprint=upstream.get_system_fingerprint(),**kwargs)
    # The pinned upstream run() fails to forward handler_class; construct its
    # standard-library server explicitly instead of changing upstream globals.
    server = ThreadingHTTPServer((cfg["host"],cfg["port"]),handler)
    server.daemon_threads = True
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:
        provider = provider_class(upstream_arguments(cfg,args.model))
        generator = generator_class(provider,upstream.LRUPromptCache(4))
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if generator is not None:
            generator.stop_and_join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
