# Inkling Local

This repo runs Inkling 2 Mini locally on Apple silicon macOS behind an
authenticated loopback API. The default backend is a pinned llama.cpp runtime;
MLX is optional. Use Python 3.11.4 or newer. Unit tests do not need the model.

From the repository root:

```sh
./inkling --help
python3 -m unittest discover -s tests -v
```

Keep changes small. Preserve pinned download hashes, loopback-only inference,
owned-process lifecycle checks, the stable `local/bin/inkling-pi` launcher
path, and the Pi profile defaults. Never add credentials, machine paths, raw
transcripts, model files, or real user data to tracked files. Machine state
belongs in ignored `local/`.

Never print, paste, or log the API key in `local/secrets/api-key`; refer to its
path or use `./inkling key --copy`. Do not stop a service this checkout did not
start, take over a busy port, or change global provider settings unless asked.
`up`, `setup`, and `mlx setup` can download large files and load the model;
run them only when the user wants local inference.

`README.md` is the normal-use entry point. Read [client setup](docs/clients.md)
when wiring a harness, [MLX](docs/mlx.md) when changing that backend, and
[verification](docs/verification.md) before claiming a path works.
