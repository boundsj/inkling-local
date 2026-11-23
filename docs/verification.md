# Verification

Run commands from the repository root. Keep machine details, receipts, raw
transcripts, and screenshots under ignored `local/` paths. This document is a
recipe, not a claim that a particular machine passed.

## No model access

```sh
./inkling --help
./inkling mlx --help
python3 -m unittest discover -s tests -v
git diff --check
```

Unit tests use temporary folders, synthetic backends, and service doubles. They
cover repeated start/stop behavior, a busy port, missing downloads, invalid
configuration, local override loading, the request gateway's limits and
cancellation, MLX setup integrity, and launcher generation. They do not load
model weights, install packages, or prove Metal cancellation or model reload.

## Local inference

These commands can download large files, start a model process, and use GPU
memory. Run them when local inference verification is intended:

```sh
./inkling setup
./inkling doctor --hashes
./inkling up
./inkling status
./inkling ask "What is 17 + 25? Reply with the number only."
./inkling ask --file prompt.txt --json
python3 scripts/smoke.py
./inkling down
./inkling status
```

Create `prompt.txt` with synthetic content before the file-input check.
`smoke.py` sends real local inference requests. Its scope includes authentication,
model discovery, text, streaming, image input, and tool-call/result compatibility.
It does not contact a hosted model or prove every hosted API feature works.

Do not create failures by disrupting someone else's running process. Confirm
actual process exit after shutdown; retained file cache is not a running model.

### llama.cpp request guard and sleep

The default service uses a loopback gateway and an owned native child with a
separate private key. For an authorized live check, use temporary local values
for a short idle period and request deadline. Restore the intended settings
afterward. Verify these distinct cases with synthetic prompts:

- Health/model discovery stays available while `/props` reports `is_sleeping`.
- A request reloads the sleeping model and returns a complete answer.
- Oversized and unlimited output budgets fail before generation.
- A total deadline ends both a non-streaming request and a stream that is still
  producing data. The latter must end without a success terminator.
- Closing a client before the first output cancels the active native slot,
  including when the client sends `X-Conversation-Id`.
- After cancellation, `/slots` confirms no active request. Do not continuously
  poll that route for idle testing: it wakes the model. Use health/properties.
- `down` removes the job and confirms both gateway and native process exit.

Run `python3 scripts/smoke.py` with a ceiling of at least 1,024 tokens to check
the retained OpenAI/Anthropic, streaming, tool, and image routes.

## MLX

Use [the MLX guide](mlx.md) for its pinned runtime, model format, and setup.
For live checks, run `./inkling mlx setup`, `up`, `ask`, `status`, and `down`.
Check a real tool-call round trip before relying on a coding harness. Keep
process RSS, explicit GPU metrics, and unknown memory fields distinct.

## Pi and T3

Verify the configured output ceiling and medium/high reasoning fields against
the installed Pi request builder, with all network requests blocked:

```sh
node scripts/verify_pi_output_budget.mjs
node scripts/verify_pi_output_budget.mjs --profile local/clients/pi/models.json
```

This verifies request construction only.

Verify the normal command-timeout extension without a model:

```sh
python3 -m unittest discover -s tests -p test_pi_command_timeout.py -v
```

This uses the installed Pi tool with owned sleeping processes. It checks the
default, explicit shorter and longer limits, recovery, caller cancellation, and
process cleanup. No inference request is started.

Follow [client setup](clients.md). Verify a small greeting and one file task
using the configured provider, then check the actual model and reasoning
setting from the provider's own evidence.

Provider discovery proves that an option is advertised. A completed request
proves that the chosen route can answer that request. Neither proves a full
context-window workload or the correctness of generated code. The shared
default is 131,072 tokens; the allowed 1,048,576-token maximum follows model
metadata.
