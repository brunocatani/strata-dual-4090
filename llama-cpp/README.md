# Swift-1.5-Qwen3.8-27B on llama.cpp with two GPUs

A [llama.cpp](https://github.com/ggml-org/llama.cpp) server image built for RTX 4090 (commit
`620d2225cc436ab0b001e3200e590e3b286ef9ab`), a Compose setup for a 27B vision model split over two cards, and one
server patch.

| File | What it is |
|---|---|
| `Dockerfile` | Builds `llama-server` with CUDA for architecture 89, pinned to the commit above. |
| `run.sh` | Starts the server and ends it at once on a stop signal (it holds no state worth a slow shutdown). |
| `compose.yaml` | Swift-1.5-Qwen3.8-27B Q6_K with its vision projector on both GPUs. |
| `patches/0001-invalid-media-is-client-error.patch` | An image or audio file the server cannot decode is reported as the client's error. |

## Setup

- Model and KV cache on the two GPUs only (`--gpu-layers all`, `--split-mode layer`); 262,144 tokens of context,
  8-bit KV cache, flash attention, one request slot.
- `--cache-ram 8192`: up to 8 GiB of system RAM holds the conversations that are not the active one.
- `--ctx-checkpoints 8`: up to 8 context checkpoints for the slot.

## Run

```sh
mkdir models    # Swift-1.5-Qwen3.8-27B-Q6_K.gguf and mmproj-Swift-1.5-Qwen3.8-27B-F16.gguf
docker compose build
docker compose up -d
```

The API is OpenAI-compatible at `http://127.0.0.1:25369/v1`, model `swift-q6`, no API key. Set `BIND_ADDRESS` in
the environment to serve other machines.

`compose.yaml` uses the chat template inside the GGUF. Our runs used a changed copy of it (`--chat-template-file`)
that merges every system message into the leading one, because clients such as Codex send several, and accepts the
effort names `minimal`, `high`, `max` and `ultra`. That file is derived from the model's template and is not in this
repository.

## Measured

2x RTX 4090, Ryzen 9 9900X, 32 GB of RAM; thinking off, temperature 0, synthetic prompts.

| | Result |
|---|---|
| Read a 40.2K-token prompt | 10.2 s (3,959 tokens/s) |
| Read a 108.6K-token prompt | 34.1 s (3,185 tokens/s) |
| 109K-token conversation with a 1920x1080 picture | first turn 37.2 s, next turns 0.3-0.5 s |
| 40K-token follow-up after thinking, client drops the thinking | 40,232 of 40,271 tokens reused |
| Back to a 27K-token conversation after another one replaced it | 0.4 s (27,456 of 27,482 tokens reused, from the RAM cache) |

A restart loses the conversation: nothing is written to disk. The server's own slot save and restore
(`--slot-save-path DIR`, `POST /slots/0?action=save|restore`) worked with a picture conversation on this build
(3,019 tokens: a 419 MB file, restored and continued with all tokens cached); it is not part of `compose.yaml`.

## The patch

`process_mtmd_prompt` threw `std::runtime_error` for an image or audio file it could not load, which the server
answers as an internal error. With `std::invalid_argument` the request is refused as invalid instead. The patch
applies to commit `620d2225cc436ab0b001e3200e590e3b286ef9ab` and to `8f9ae20c86ab9d7f092a0c95921f416125907337`
(`git apply --check`); we run it on the second one, in another project's image. The `Dockerfile` here builds
llama.cpp unchanged: to include the patch, copy it into the build stage and run `git apply` after the checkout.
