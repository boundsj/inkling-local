# Inkling Local

![A blue ink drop floats above a chip on a neon grid](docs/assets/inkling-banner.jpg)

Give your Mac an Inkling. Run **Inkling 2 Mini** on Apple silicon, then chat
from the terminal or connect a coding agent like Pi. The pinned llama.cpp
backend uses Metal for text and image inference and serves an authenticated
API on your Mac.

## Let your agent set it up

Paste this into a coding agent running on your Mac:

> Set up Inkling Local from https://github.com/boundsj/inkling-local. Check
> for Apple silicon, Python 3.11.4 or newer, curl, and about 52 GB of free disk
> space. Use an existing checkout if it is this project, and preserve its
> local files. Otherwise clone the repo. Read README.md and AGENTS.md.
> Run `./inkling setup`, `./inkling doctor`, `./inkling up`, then
> `./inkling ask "What is 17 + 25? Reply with the number only."`
> Confirm the answer is 42 and tell me whether the server is still running.
> If a prerequisite is missing or a port is busy, report it. Keep the local
> API key out of chat and logs. Leave existing provider settings alone.

## Or run it yourself

```sh
git clone https://github.com/boundsj/inkling-local.git
cd inkling-local
./inkling up
./inkling ask "Explain what a cache does in two sentences."
./inkling down
```

The first start downloads the model, Pi-adapted LoRA, image projector, and
runtime, merges the default Pi-adapted model, and checks their hashes. Downloads
resume after an interruption. The server unloads the model after five idle
minutes and reloads it on the next request. Use `./inkling status` to see its
state or `./inkling down` to stop the service. Your downloads stay on disk.

By default, `./inkling up` serves the merged Pi-adapted model
(`harness-hub/Inkling-2-Mini-pi-adapted-GGUF`). To switch variants, stop any
running server first:

- `./inkling up base` — run the unmerged base model.
- `./inkling up unbound` — run the optional uncensored LoRA variant
  (`nokeepai/Inkling-2-Mini-Unbound` v2.1) on the same `inkling-2-mini` API
  alias with its recommended sampling (`temperature = 0.6`, `top_p = 0.95`).

## Connect your tools

Use model `inkling-2-mini` and the generated key in `local/secrets/api-key`.
The OpenAI-compatible base URL is `http://127.0.0.1:8088/v1`. The Anthropic
Messages base URL is `http://127.0.0.1:8088`. Follow the [Pi and T3 setup guide](docs/clients.md)
for a copyable profile and the stable launcher.

[Optional MLX backend](docs/mlx.md) · [Verification](docs/verification.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
