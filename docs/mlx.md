# Optional MLX backend

The optional MLX backend runs Inkling 2 Mini on Apple silicon. It has its own
runtime environment, model downloads, service state, and loopback API port.
The existing llama.cpp commands remain the default.

## Commands

```sh
./inkling mlx setup
./inkling mlx up
./inkling mlx ask "What is 17 + 25? Reply with the number only."
./inkling mlx ask --file prompt.txt --json
./inkling mlx status
./inkling mlx down
```

The MLX environment uses Python 3.11. Use Apple silicon macOS 26 or newer.
Setup creates an isolated Python environment under ignored `local/mlx/`. Model
files and runtime code are selected by `config/mlx-versions.json`. Setup checks
their hashes. It does not change the system Python environment or T3 provider
settings. Runtime requests use local files rather than downloading model code.

The model support comes from a pinned, unmerged MLX-LM contribution:
[Inkling 2 Mini support, PR 2086](https://github.com/ml-explore/mlx-lm/pull/2086).
This is experimental runtime code, not a released MLX-LM support claim. It loads
the original native NVFP4/MXFP8 checkpoint. Speculative decoding is disabled.

The MLX API uses `127.0.0.1:8089`, the model alias `inkling-2-mini`, and the
project's generated API key. Its adapter maps the standard `reasoning_effort`
field into the model's template options. Tool calls and streaming still pass
through the pinned runtime. Check a real tool-call round trip before relying on
a coding harness. The server enforces the configured context limit. It retains
up to four prompt-cache entries within a 2 GiB budget; this does not increase
the single generation slot.

Shared MLX defaults live in `config/mlx.toml`. Machine-specific overrides belong
in ignored `local/mlx/inference.toml`. Both backends use a shared default context
of 131,072 tokens (128K). The pinned model's native maximum of 1,048,576 tokens
remains available. Set `context` in the local override and align the client
profile to use a different window. Existing local overrides keep their values.
Changing a setting requires a service restart. MLX cache memory grows with the
actual request; starting at the limit does not exercise a full-window prompt.

## Choosing a backend

llama.cpp with UD-Q8_K_XL GGUF weights stays the default. MLX loads the
original native mixed-precision checkpoint. The weight formats and
implementations differ, so a difference in speed or answers on one machine is
not evidence that the inference library alone caused it. Run each backend alone
when you time it; both use the same unified memory.

## Design choices

The `mlx` command group isolates dependency and service changes. Both services
retain ownership checks, loopback authentication, and explicit start/stop
behavior.

We keep the existing llama.cpp controller instead of changing every command to
use a new generic backend abstraction. We also keep one authenticated MLX
server instead of putting an unauthenticated runtime behind another proxy. The
cost is some separate lifecycle code; the benefit is a smaller change to the
working default and one API surface per backend.

Local verification must cover setup integrity, service ownership, request
admission, reasoning option translation, complete streaming, and tool-call
results. Keep runtime versions and model files fixed while measuring them.
