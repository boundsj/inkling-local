# Third-party components

The MIT license in this repository applies to Inkling Local's source and
documentation. It does not replace the licenses of downloaded software or
model weights. No runtime binaries, model weights, or third-party client
packages are included in the source distribution.

## Inference runtime

`config/versions.json` pins an Unsloth build of llama.cpp. Its downloaded archive
includes an MIT `LICENSE` with copyright attributed to the ggml authors. Keep
that license with any redistributed runtime, together with any notices bundled
with its libraries.

- [Pinned runtime release](https://github.com/unslothai/llama.cpp/releases/tag/b12588-mix-c0c3de8)
- [llama.cpp source and license](https://github.com/ggml-org/llama.cpp)

## Model and image projector

The model files are downloaded directly from `unsloth/Inkling-2-Mini-GGUF` at
the revision and hashes in `config/versions.json`. The publisher's model card
lists Apache-2.0. Consult the files and notices at the pinned revision before
redistributing model weights or the image projector.

- [Model card and license metadata](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
- [Pinned model files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/ea0c79b2ecd73669e774c8519b79bfabfddbc027)

## Optional MLX runtime

The optional MLX backend downloads MLX and MLX-LM into an isolated local
environment. MLX-LM model support is pinned to the submitted source of
[PR 2086](https://github.com/ml-explore/mlx-lm/pull/2086); it is not vendored in
the source distribution. Preserve the downloaded packages' licenses and notices
if redistributing that environment. The model checkpoint retains its own
Apache-2.0 license.

- [MLX source and license](https://github.com/ml-explore/mlx)
- [MLX-LM source and license](https://github.com/ml-explore/mlx-lm)

## Optional clients

Pi and T3 Code are separate, optional installations. Example configuration in
this repository contains no copy of those applications, credentials, or account
settings. Their own licenses and service terms apply.

- [Pi](https://github.com/badlogic/pi-mono)
- [T3 Code](https://github.com/pingdotgg/t3code)
