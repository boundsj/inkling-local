import contextlib
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import plistlib
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
import mlx_backend as backend
import mlx_server as adapter


class ModelProvider:
    pass


class ResponseGenerator:
    def _tokenize(self, tokenizer, request, args):
        return request.prompt, [request.prompt], ["assistant"], "header", None


class APIHandler(BaseHTTPRequestHandler):
    """Small stand-in for upstream; never imports MLX or generates model text."""
    def __init__(self, generator, *args, **kwargs):
        self.response_generator = generator
        kwargs.pop("system_fingerprint",None)
        super().__init__(*args,**kwargs)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.response_generator.requests.append(body)
        self.chat_template_kwargs = body["chat_template_kwargs"]
        entered = getattr(self.response_generator,"entered",None)
        if entered is not None:
            entered.set()
            self.response_generator.release.wait(3)
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream" if body.get("stream") else "application/json")
        self.end_headers()
        value = self.generate_response(self.response_generator.reply)
        if body.get("stream"):
            self.wfile.write(("data: " + json.dumps(value) + "\n\n").encode())
            if body.get("stream_options",{}).get("include_usage"):
                usage = self.completion_usage_response()
                self.wfile.write(("data: " + json.dumps(usage) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.wfile.write(json.dumps(value).encode())

    def generate_response(self, value):
        return copy.deepcopy(value)

    def completion_usage_response(self):
        return {"model":"default_model","choices":[],"usage":{"completion_tokens":3}}


UPSTREAM = types.SimpleNamespace(ModelProvider=ModelProvider,ResponseGenerator=ResponseGenerator,APIHandler=APIHandler)


@contextlib.contextmanager
def http_fixture(cfg=None, healthy=True, loaded=True, reply=None):
    cfg = cfg or backend.config()
    generator = types.SimpleNamespace(
        requests=[], is_healthy=healthy,
        model_provider=types.SimpleNamespace(tokenizer=object() if loaded else None),
        reply=reply or {"model":"default_model", "choices":[{"message":{"content":"OK"},"finish_reason":"stop"}]})
    _,_,handler = adapter.adapter_classes(UPSTREAM,cfg,"fixture-key")
    server = ThreadingHTTPServer(("127.0.0.1",0),lambda *a,**k:handler(generator,*a,**k))
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:" + str(server.server_port), generator
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


def call(base, path, value=None, key="fixture-key"):
    headers = {"Authorization":"Bearer " + key}
    data = None if value is None else json.dumps(value).encode()
    request = urllib.request.Request(base+path,data,headers)
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=3)


def chat(**options):
    return {"model":"inkling-2-mini","messages":[{"role":"user","content":"Hello"}],**options}


class AdmissionTests(unittest.TestCase):
    def test_translates_every_reasoning_level_without_changing_tools(self):
        tools = [{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]
        for effort in ("low","medium","high"):
            source = chat(reasoning_effort=effort,tools=tools)
            normalized = adapter.normalize_request(source,backend.config())
            self.assertEqual(normalized["chat_template_kwargs"],{"reasoning_effort":effort})
            self.assertEqual(normalized["model"],"default_model")
            self.assertEqual(normalized["tools"],tools)
            self.assertNotIn("reasoning_effort",normalized)
            self.assertEqual(source["reasoning_effort"],effort)

    def test_rejects_routes_unknown_options_and_conflicting_template_settings(self):
        cases = [chat(model="some-other-model"), chat(adapters="elsewhere"),
                 chat(draft_model="elsewhere"), chat(reasoning_effort="max"),
                 chat(chat_template_kwargs={"enable_thinking":False}),
                 chat(reasoning_effort="low",chat_template_kwargs={"reasoning_effort":"high"}),
                 chat(max_tokens=True), chat(tool_choice="required")]
        for body in cases:
            with self.subTest(body=body), self.assertRaises(adapter.RequestError):
                adapter.normalize_request(body,backend.config())

    def test_disabled_tools_preserve_prior_tool_call_and_result(self):
        body = chat(tool_choice="none",tools=[{"type":"function","function":{"name":"read_file"}}])
        body["messages"] += [{"role":"assistant","content":None,"tool_calls":[
            {"id":"c1","type":"function","function":{"name":"read_file","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"contents"}]
        result = adapter.normalize_request(body,backend.config())
        self.assertEqual(result["tools"],[])
        self.assertEqual(result["messages"],body["messages"])

    def test_only_inline_images_are_admitted(self):
        for url,allowed in (("https://example.invalid/private.png",False),
                            ("file:///private.png",False),("data:image/png;base64,AAAA",True)):
            body = chat(messages=[{"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]}])
            if allowed:
                adapter.normalize_request(body,backend.config())
            else:
                with self.assertRaises(adapter.RequestError):
                    adapter.normalize_request(body,backend.config())

    def test_actual_prompt_tokens_and_output_budget_must_fit(self):
        cfg = {**backend.config(),"context":1024}
        _,generator_class,_ = adapter.adapter_classes(UPSTREAM,cfg,"key")
        generator = generator_class()
        args = types.SimpleNamespace(max_tokens=24)
        request = types.SimpleNamespace(prompt=[1]*1000)
        self.assertEqual(len(generator._tokenize(None,request,args)[0]),1000)
        request.prompt.append(1)
        with self.assertRaisesRegex(adapter.RequestError,"exceed"):
            generator._tokenize(None,request,args)

    def test_tool_parser_requires_complete_json_and_declared_function(self):
        tools = [{"function":{"name":"read_file"}}]
        result = adapter.parse_tool_call('{"name":"read_file","args":{"path":"a.py"}}',tools)
        self.assertEqual(result,{"name":"read_file","arguments":{"path":"a.py"}})
        for text in ('{"name":"read_file","args":', '{"name":"other","args":{}}',
                     '{"name":"read_file","args":"{}"}'):
            with self.assertRaises(ValueError):
                adapter.parse_tool_call(text,tools)


class HTTPTests(unittest.TestCase):
    def test_all_endpoints_require_authentication_before_generation(self):
        with http_fixture() as (base,generator):
            for path,body in (("/health",None),("/v1/models",None),("/v1/chat/completions",chat())):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    call(base,path,body,key="wrong")
                self.assertEqual(error.exception.code,401)
                self.assertNotIn(b"wrong",error.exception.read())
                error.exception.close()
            self.assertEqual(generator.requests,[])

    def test_health_requires_model_loaded_and_generation_thread_healthy(self):
        for healthy,loaded,expected in ((True,False,503),(False,True,503),(True,True,200)):
            with http_fixture(healthy=healthy,loaded=loaded) as (base,_):
                try:
                    response = call(base,"/health")
                except urllib.error.HTTPError as error:
                    response = error
                self.assertEqual(response.code,expected)
                response.close()

    def test_model_listing_hides_local_paths_and_other_cached_models(self):
        with http_fixture() as (base,_), call(base,"/v1/models") as response:
            value = json.load(response)
        self.assertEqual(value["data"],[{"id":"inkling-2-mini","object":"model"}])

    def test_streaming_preserves_tool_call_deltas_and_echoes_admitted_effort(self):
        tool = {"index":0,"id":"call-1","type":"function", "function":{"name":"read_file","arguments":"{}"}}
        reply = {"model":"default_model","choices":[{"delta":{"tool_calls":[tool]},"finish_reason":"tool_calls"}]}
        with http_fixture(reply=reply) as (base,generator), call(base,"/v1/chat/completions",chat(stream=True,reasoning_effort="medium",stream_options={"include_usage":True})) as response:
            raw = response.read().decode()
            value = json.loads(raw.splitlines()[0][6:])
            self.assertEqual(value["choices"],reply["choices"])
            self.assertEqual(value["model"],"inkling-2-mini")
            self.assertEqual(value["inkling_metadata"]["effective_reasoning_effort"],"medium")
            self.assertIn("data: [DONE]",raw)
            self.assertEqual(generator.requests[0]["chat_template_kwargs"],{"reasoning_effort":"medium"})
            usage = json.loads(raw.splitlines()[2][6:])
            self.assertEqual(usage["model"],"inkling-2-mini")
            self.assertEqual(usage["usage"]["completion_tokens"],3)

    def test_invalid_request_is_generic_and_does_not_reach_upstream(self):
        with http_fixture() as (base,generator):
            with self.assertRaises(urllib.error.HTTPError) as error:
                call(base,"/v1/chat/completions",chat(adapters="private-value"))
            self.assertEqual(error.exception.code,400)
            self.assertNotIn(b"private-value",error.exception.read())
            error.exception.close()
            self.assertEqual(generator.requests,[])

    def test_second_generation_is_rejected_while_health_still_responds(self):
        with http_fixture() as (base,generator):
            generator.entered = threading.Event()
            generator.release = threading.Event()
            result = []
            def first():
                with call(base,"/v1/chat/completions",chat()) as response:
                    result.append(response.read())
            thread = threading.Thread(target=first)
            thread.start()
            try:
                self.assertTrue(generator.entered.wait(2))
                with self.assertRaises(urllib.error.HTTPError) as error:
                    call(base,"/v1/chat/completions",chat())
                self.assertEqual(error.exception.code,429)
                error.exception.close()
                with call(base,"/health") as response:
                    self.assertEqual(response.code,200)
            finally:
                generator.release.set()
                thread.join(3)
            self.assertTrue(result)


class LifecycleTests(unittest.TestCase):
    def test_foreign_launchd_job_is_not_stopped(self):
        output = subprocess.CompletedProcess([],0,"path = /another/project/server.plist\npid = 123\n","")
        with patch.object(backend.subprocess,"run",return_value=output) as run:
            with self.assertRaisesRegex(RuntimeError,"another project"):
                backend.down()
            self.assertEqual(run.call_count,1)

    def test_label_with_our_path_but_foreign_definition_is_not_stopped(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "owned.plist"
            path.write_bytes(plistlib.dumps({"Label":backend.LABEL,"WorkingDirectory":"/foreign"}))
            output = subprocess.CompletedProcess([],0,f"path = {path}\npid = 123\n","")
            with patch.object(backend,"PLIST",path), patch.object(backend.subprocess,"run",return_value=output) as run:
                with self.assertRaisesRegex(RuntimeError,"another project"):
                    backend.down()
                self.assertEqual(run.call_count,1)

    def test_stopped_status_does_not_probe_or_start_the_model(self):
        with patch.object(backend,"job",return_value=None), patch.object(backend,"ready") as ready, \
             patch.object(backend,"up") as up, contextlib.redirect_stdout(io.StringIO()) as output:
            backend.status()
            self.assertIn("Stopped",output.getvalue())
            ready.assert_not_called(); up.assert_not_called()

    def test_busy_port_never_starts_or_stops_processes(self):
        with patch.object(backend,"job",return_value=None), patch.object(backend,"port_busy",return_value=True), \
             patch.object(backend,"prerequisites") as prerequisites, patch.object(backend.subprocess,"run") as run:
            with self.assertRaisesRegex(RuntimeError,"already in use"):
                backend.up()
            prerequisites.assert_not_called(); run.assert_not_called()

    def test_running_job_preserves_its_active_configuration(self):
        with patch.object(backend,"job",return_value={"pid":123}), patch.object(backend,"ready",return_value=True), \
             patch.object(backend,"prerequisites") as prerequisites, patch.object(backend.subprocess,"run") as run, \
             contextlib.redirect_stdout(io.StringIO()):
            backend.up()
            prerequisites.assert_not_called(); run.assert_not_called()

    def test_launchd_read_error_is_not_reported_as_stopped(self):
        output = subprocess.CompletedProcess([],1,"","Operation not permitted")
        with patch.object(backend.subprocess,"run",return_value=output):
            with self.assertRaisesRegex(RuntimeError,"Cannot read"):
                backend.job()

    def test_failed_start_removes_only_unloaded_staging(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            with patch.object(backend,"job",return_value=None), patch.object(backend,"port_busy",return_value=False), \
                 patch.object(backend,"prerequisites"), patch.object(backend,"arguments",return_value=[]), \
                 patch.object(backend,"PLIST",base/"run/job.plist"), patch.object(backend,"ACTIVE",base/"run/active.json"), \
                 patch.object(backend,"LOG",base/"logs/server.log"), \
                 patch.object(backend.subprocess,"run",return_value=subprocess.CompletedProcess([],1,"","refused")):
                with self.assertRaisesRegex(RuntimeError,"Could not start"):
                    backend.up()
                self.assertFalse((base/"run/job.plist").exists())
                self.assertFalse((base/"run/active.json").exists())

    def test_context_accepts_native_maximum_and_rejects_larger_windows(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(backend,"BASE",Path(temp)):
            self.assertEqual(backend.config()["context"],131072)
            (Path(temp) / "inference.toml").write_text("context = 1048576\n")
            self.assertEqual(backend.config()["context"],1048576)
            (Path(temp) / "inference.toml").write_text("context = 1048577\n")
            with self.assertRaisesRegex(ValueError,"Invalid MLX context"):
                backend.config()

    def test_config_rejects_non_loopback_or_multiple_slots(self):
        for change in ({"host":"0.0.0.0"},{"parallel":2},{"parallel":True},{"context":True},{"temperature":float("nan")}):
            with self.assertRaises(ValueError):
                backend.validate_config({**backend.config(),**change})


class NativeFormatTests(unittest.TestCase):
    def test_pinned_runtime_splits_real_markers_at_every_character_boundary(self):
        # Optional offline integration: the normal mock suite needs no MLX install.
        import mlx_setup
        python = mlx_setup.python_path()
        model = mlx_setup.model_path()
        if not python.is_file() or not (model / "tokenizer.json").is_file():
            self.skipTest("Pinned MLX runtime and tokenizer are not installed")
        source = '''
import json, os, sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,sys.argv[1])
from mlx_lm.tokenizer_utils import load, TokenizerWrapper
from mlx_lm.generate import TextStateMachine
from mlx_server import InklingTokenizer, parse_tool_call
tokenizer = InklingTokenizer(load(Path(sys.argv[2])))
probe = tokenizer.encode('hello<|content_thinking|>reason<|end_message|>',add_special_tokens=False)
start = tokenizer.rfind_think_start(probe,start=0)
assert start >= 0
assert tokenizer.rfind_think_start(probe,start=start+1) == -1
assert tokenizer.rfind_think_start(probe,end=start) == -1
assert tokenizer.rfind_think_end(probe,start=start) > start
# stream_generate rewraps tokenizer adapters on the single/image path.
single_path = TokenizerWrapper(tokenizer)
assert single_path.eos_token_ids == tokenizer.eos_token_ids
assert single_path.apply_chat_template([{'role':'user','content':'Hi'}],reasoning_effort='low',tokenize=False,add_generation_prompt=True) == tokenizer.apply_chat_template([{'role':'user','content':'Hi'}],reasoning_effort='low',tokenize=False,add_generation_prompt=True)
machine = TextStateMachine.from_tokenizer(tokenizer)
fixtures = [
('<|message_model|><|content_thinking|>reason<|end_message|><|message_model|><|content_text|>42<|end_message|><|content_model_end_sampling|>','reason','42',[]),
('<|message_model|><|content_thinking|>reason<|end_message|><|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"a.py"}}<|end_message|><|content_model_end_sampling|>','reason','',[{'name':'read_file','arguments':{'path':'a.py'}}]),
]
for text,reasoning,content,calls in fixtures:
    for width in (1,2,7,len(text)):
        reader = machine.reader(state=tokenizer.response_initial_state)
        result = TextStateMachine.Delta()
        for start in range(0,len(text),width):
            result += reader.feed(text[start:start+width])
        result += reader.finish()
        actual = [parse_tool_call(t,[{'function':{'name':'read_file'}}]) for t in result.tool_calls]
        assert (result.reasoning,result.content,actual)==(reasoning,content,calls),repr(result)
        assert reader.stopped
for effort,numeric in [('low','0.2'),('medium','0.7'),('high','0.9')]:
    rendered = tokenizer.apply_chat_template([{'role':'user','content':'Hi'}],reasoning_effort=effort,tokenize=False,add_generation_prompt=True)
    assert 'Thinking effort level: '+numeric in rendered,repr(rendered)
    # The native template leaves the model to generate its full role/channel header.
    assert rendered.endswith('Hi<|end_message|>'),repr(rendered[-120:])
print('8 native chunk checks and 3 reasoning-template checks passed; no weights loaded')
'''
        result = subprocess.run([str(python),"-I","-c",source,
                                 str(Path(__file__).resolve().parents[1]/"scripts"),str(model)],
                                capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn("no weights loaded",result.stdout)


if __name__ == "__main__":
    unittest.main()
