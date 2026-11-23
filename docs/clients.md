# Clients

The server runs inference. A client or coding harness owns conversation history,
executes tools, and decides when to compact context. Keep its context limit no
larger than the active server window. A model's advertised maximum is not a
measurement of what the current machine can run comfortably.

## API access

Start with `./inkling up`, then use the generated key in
`local/secrets/api-key`. `./inkling config` prints connection details without the
key. On macOS, `./inkling key --copy` copies it without printing it.

- Chat Completions and Responses: `http://127.0.0.1:8088/v1`
- Anthropic Messages: `http://127.0.0.1:8088`
- Model: `inkling-2-mini`

The llama.cpp gateway accepts Chat Completions, Responses, Anthropic Messages,
and single-text Completions requests. It enforces every output-limit alias
(`max_tokens`, `max_completion_tokens`, `max_output_tokens`, `n_predict`).
Conflicting, unlimited, or oversized budgets receive HTTP 400. The default
service ceiling is 65,536 tokens including reasoning, and 30 minutes total.
`X-Inkling-Timeout-Seconds` can request a shorter deadline. The gateway accepts
Bearer authentication or Anthropic `x-api-key` authentication.

Resumable `X-Conversation-Id` streams are intentionally not passed through:
closing the client connection must cancel inference. Other native routes,
batched prompt arrays, and multiple completions per request are not supported
by the gateway. Read-only health, model, property, slot, and metric routes remain
available. Poll health or properties for monitoring; polling slots wakes the
model and resets its idle timer. A truncated stream is an error, even if some
answer text arrived. Do not retry a failed request without a bounded retry policy.
All routes, including health, require authentication. Bodies need one
`Content-Length` and must be at most 16 MiB; chunked request bodies are rejected.
GET query strings are not forwarded. Token counting, tokenization, and embedding
routes (`/v1/messages/count_tokens`, `/tokenize`, `/v1/embeddings`) return 404.

The local server is not exposed to other machines by this project. If remote
access is needed, use a separately configured authenticated tunnel or private
proxy. Keep that machine-specific configuration outside Git.

## Small Pi profile

Install a supported Pi coding-agent release. Pi 1.6.0 is the configuration
version used for the following tool-selection behavior:

```sh
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.6.0
```

For a fresh profile, copy `config/pi/models.json` and `config/pi/settings.json`
into `local/clients/pi/`. Review existing files before replacing them. Set
`PI_CODING_AGENT_DIR` to the absolute path of that profile and provide the local
key as `INKLING_API_KEY`. The model configuration references that environment
variable; it contains no credential.

The shared server and Pi defaults are 131,072 tokens (128K).
[The pinned model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/config.json)
allows up to 1,048,576 tokens. Existing local overrides and copied profiles keep
their values when shared defaults change.
Set `context` in ignored `local/inference.toml` to use a different window, then
restart the server. Set `contextWindow` in `local/clients/pi/models.json` to the
same value. For MLX, use `local/mlx/inference.toml` and its separate client profile.
The profile's output limit and compaction reserve also consume context. Keep
local changes to the copied profile ignored by Git.

Check the running server's reported context after restarting. Startup does not
establish latency, answer quality, or memory use for a full-window request.

These launch arguments select local Inkling and a four-tool interface:

```text
--provider inkling --model inkling-2-mini --thinking low --tools read,write,edit,bash --exclude-tools mcp__*,list_mcp_resources,list_mcp_resource_templates,read_mcp_resource --no-extensions --no-skills --no-prompt-templates --offline
```

When invoking a shell directly, quote the exclusion list so the shell does not
expand `*`:

```sh
pi --provider inkling --model inkling-2-mini --thinking low \
  --tools read,write,edit,bash \
  --exclude-tools 'mcp__*,list_mcp_resources,list_mcp_resource_templates,read_mcp_resource' \
  --no-extensions --no-skills --no-prompt-templates --offline
```

`--offline` skips background catalog and update checks; it still permits requests
to the configured server. `--no-extensions` disables automatic extension
loading, not extensions explicitly supplied by an embedding client. In Pi 1.6,
`--tools` alone can leave MCP tools registered for discovery; the explicit
exclusion prevents those tools from being added to the model interface.

For normal use, add the command-timeout extension described below.

The four tools include a shell. This is a prompt-size limit, not an operating
system sandbox. Pi keeps its normal project-instruction and trust behavior.

## Output and reasoning

The Pi model template allows **65,536 output tokens per response**. This is a
ceiling, not a request to generate that many tokens. The response budget includes
reasoning, so a small limit can stop medium or high reasoning before the model
writes code. Older copied profiles used 4,096 tokens. Updating the repository
template does not change an existing profile: set `maxTokens` on its Inkling
model in ignored `local/clients/pi/models.json`, then start a fresh Pi session.
Preserve its API configuration, context size, and other model fields.

On this OpenAI-compatible route, Pi sends `reasoning_effort` as `low`, `medium`,
or `high`. Those labels do not request one fixed number of thinking tokens.
The installed request builder can be checked without inference or credentials:

```sh
node scripts/verify_pi_output_budget.mjs
node scripts/verify_pi_output_budget.mjs --profile local/clients/pi/models.json
```

The check builds medium and high requests, verifies `max_tokens: 65536`, and
stops before any network request. A live coding session must still establish
completion, latency, and correctness. A larger ceiling can permit long replies;
it does not prove that a model can use the whole allowance successfully.

## Command timeouts

Load this explicit extension on the Inkling Pi route:

```text
--extension ABSOLUTE_REPOSITORY_PATH/scripts/pi-command-timeout.ts
```

Model-issued Bash calls then default to **60 seconds**. Set
`--inkling-command-timeout 120` in the launch arguments to change that default.
The model can request a shorter or longer limit through the Bash tool's
`timeout` parameter, for example `timeout: 600` for a build. Values must be
positive, finite seconds. A timeout stops that command's process tree and
returns an error to the agent; the next command can still run.

This extension uses Pi's supported argument hook and keeps its native Bash
execution, cancellation, working directory, streaming, and session context.
It adds no whole-task deadline or model output limit. Manual `!`/`!!` shell
commands and extension `pi.exec` calls use other paths and are not covered.

Keep `--no-extensions`: it disables automatic discovery, while an explicit
`--extension` still loads. In T3, append this argument to the existing Inkling
provider's Runtime launch arguments. That setting is environment-wide, so use
the Inkling instance only. Other provider settings and credentials need no
change. Start a new Pi session to use the new arguments.

The extension registers no replacement Bash tool, so it can load alongside
other explicit extensions. One that enforces a stricter per-command ceiling
still takes priority over this default.

Verify against an installed Pi package without running a model:

```sh
python3 -m unittest discover -s tests -p test_pi_command_timeout.py -v
```

## T3 with Pi

For the optional MLX backend, first follow [MLX setup](mlx.md), then use
`http://127.0.0.1:8089/v1` as the OpenAI-compatible base URL. It uses the same
`inkling-2-mini` model alias and the project's local API key. Copy the Pi profile
into a separate ignored local profile and change its base URL there. Keep its
context limit aligned with the active MLX configuration. A new provider label
can distinguish the two runtimes without changing the existing connection.

The MLX adapter currently provides OpenAI Chat Completions, streaming, and tool
calls. It does not advertise the llama.cpp backend's Anthropic or Responses
routes. Check a real tool-call round trip and a separate real Pi session
before claiming that the full Pi/T3 path works.

On the machine running T3:

1. Start the local server and confirm `./inkling status` reports ready.
2. Add a separate Pi provider instance in T3's provider settings. Choose any clear
   label, such as Inkling.
3. In your regular Inkling checkout, run `./inkling pi-launcher` and paste its
   printed path into the provider's **Executable** field. See the launcher notes below.
4. Add the launch arguments above and the command-timeout extension to that provider.
5. Set `PI_CODING_AGENT_DIR` to the absolute `local/clients/pi` path, and save
   `INKLING_API_KEY` as a sensitive provider variable. Avoid copying credentials
   or settings from unrelated profiles. Explicitly empty unrelated hosted API
   key variables on this local-only provider if the server inherits them.
6. Refresh the provider and select the discovered Inkling model. Pi commonly
   exposes it as `inkling/inkling-2-mini`; use the actual discovered ID.
7. Start a new thread with a greeting and a small file task. Check the actual
   model and the allowed tool list before running a larger workload.

`./inkling pi-launcher` checks the versions of Node and Pi already installed on
your machine. It creates an executable at `local/bin/inkling-pi`, which Git
ignores, and prints its absolute path. The launcher runs the resolved Node
executable and Pi's JavaScript entry file directly, with T3's original launch
arguments. This avoids version-manager shortcuts such as `node/26` that can
change when another project installs Node. The command makes no changes to
T3, the Node installation, or the Pi profile.

If `PATH` selects the wrong version or a Pi wrapper, pass `--node /path/to/node`
and `--pi /path/to/npm-installed/pi`. Use the Pi executable installed by npm or
its JavaScript entry file. Run the generated launcher with `--version` to check
it before setting the provider's executable. Regenerate it when you choose a
new version or move the installation. Switch T3's executable when no run uses
that provider.

T3's explicit Pi extension still supplies some workflow instructions and its
permission handling. The four-tool profile excludes model-facing T3 tools.
Enable additional tools only when a task needs them; each one adds prompt size.

Other harnesses can use the compatible API routes. Discover their own option
names and verify a request before relying on a reasoning control. A server
accepting a request is not proof that every client option took effect.

References: [T3 Pi provider](https://github.com/pingdotgg/t3code/blob/main/docs/user/providers-pi.md),
[Pi project](https://github.com/badlogic/pi-mono),
[model](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
