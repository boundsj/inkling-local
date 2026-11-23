"""Explicit live API tests. Starts no server and makes no external requests."""
import base64
import json
import struct
import time
import urllib.error
import urllib.request
import zlib

from inkling import LOCAL, active_config, request


def post(path, payload):
    started = time.monotonic()
    with request(path, payload, timeout=300) as response:
        result = json.load(response)
    print(f"{path}: {time.monotonic()-started:.1f}s", flush=True)
    return result


def png():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress((b"\x00" + b"\xff\x00\x00" * 64) * 64)) + chunk(b"IEND", b"")


def main():
    cfg = active_config()
    model = cfg["model_alias"]
    results = {}
    # Authentication must protect generation, even on loopback.
    req = urllib.request.Request(f"http://127.0.0.1:{cfg['port']}/v1/chat/completions", b"{}", {"Content-Type": "application/json"})
    try:
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=5)
        raise AssertionError("Unauthenticated request was accepted")
    except urllib.error.HTTPError as error:
        assert error.code == 401, error.code
    results["authentication"] = "401 without key"
    with request("/v1/models") as response:
        models = json.load(response)
    assert model in [item["id"] for item in models["data"]], models
    results["models"] = models
    common = {"model": model, "max_tokens": 1024, "temperature": 0}
    messages = [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}]
    chat = post("/v1/chat/completions", {**common, "messages": messages})
    assert "42" in (chat["choices"][0]["message"].get("content") or ""), chat
    results["chat"] = chat
    anthropic = post("/v1/messages", {**common, "messages": messages})
    assert "42" in "".join(item.get("text", "") for item in anthropic["content"]), anthropic
    results["anthropic"] = anthropic
    responses = post("/v1/responses", {"model": model, "input": messages[0]["content"], "max_output_tokens": 1024, "temperature": 0})
    assert "42" in json.dumps(responses.get("output")), responses
    results["responses"] = responses
    with request("/v1/messages", {**common, "messages": messages, "stream": True}, timeout=300) as response:
        stream = response.read().decode()
    assert "message_stop" in stream and "content_block_delta" in stream and "42" in stream, stream
    results["anthropic_stream"] = stream
    with request("/v1/chat/completions", {**common, "messages": messages, "stream": True}, timeout=300) as response:
        stream = response.read().decode()
    assert "[DONE]" in stream and "42" in stream, stream
    results["openai_stream"] = stream
    tool = {"name": "get_temperature", "description": "Get temperature in a city.", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
    tool_messages = [{"role": "user", "content": "Use get_temperature to find the temperature in Paris."}]
    call = post("/v1/messages", {**common, "messages": tool_messages, "tools": [tool], "tool_choice": {"type": "tool", "name": tool["name"]}})
    block = next(item for item in call["content"] if item["type"] == "tool_use")
    assert block["name"] == tool["name"] and "paris" in block["input"]["city"].lower(), call
    tool_messages += [{"role": "assistant", "content": call["content"]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": block["id"], "content": "21 degrees Celsius"}]}]
    answer = post("/v1/messages", {**common, "messages": tool_messages, "tools": [tool]})
    assert "21" in "".join(item.get("text", "") for item in answer["content"]), answer
    results["tool_call"] = call
    results["tool_result"] = answer
    image = "data:image/png;base64," + base64.b64encode(png()).decode()
    vision = post("/v1/chat/completions", {**common, "messages": [{"role": "user", "content": [{"type": "text", "text": "What color is this square? Reply with one word."}, {"type": "image_url", "image_url": {"url": image}}]}]})
    assert "red" in (vision["choices"][0]["message"].get("content") or "").lower(), vision
    results["vision"] = vision
    destination = LOCAL / "logs/smoke-results.json"
    destination.write_text(json.dumps(results, indent=2))
    print(f"PASS: auth, model list, OpenAI chat/Responses, Anthropic messages, both streams, tool round trip, and image input.\nResults: {destination}")


if __name__ == "__main__":
    main()
