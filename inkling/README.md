# Inkling-2-Mini on Strata 0.2.20 with two GPUs

Two patches against [Strata](https://github.com/Niko1221/Strata) at commit
`2e87c08db18aa4577c22fd623d6ba53252719d63`, the build of the 0.2.20 release and its `strata-inkling` 0.1.66 engine
(the tag `v0.2.20` points at a later commit; use the hash), with what is needed to build, run and check them.

- `patches/0001-strata-inkling-engine.patch`: the engine (C++/CUDA).
- `patches/0002-strata-serve-inkling-thinking.patch`: Strata's Python server.

## What the patches change

**Engine**

1. **Pictures are read on the GPU.** The release engine has no CUDA picture reader (only its AMD backend has one), so
   an NVIDIA setup reads every picture on the CPU: about 100 s for a 1920x1080 picture on about 14 cores. The new
   `cuda/ink_vision_cuda.cuh` runs the same vision encoder in FP32 with cuBLAS: about 2 s. If it fails, the engine
   logs `[vision] GPU encode failed (...)` and uses the CPU reader.
2. **A picture no longer turns the prompt cache off.** The release engine reuses its cache only for prompts without
   pictures, so every turn after a picture reads the whole conversation and the picture again. Now each picture is
   recorded by where it starts and a hash of its file, the cache is reused when the pictures inside the reused part
   are the same files, and only new pictures are encoded.
3. **Prompt reading runs on both GPUs at once** (a layer split over two GPUs). The prompt is cut into 512-token
   chunks and up to 3 are in flight: while one GPU runs its half of the layers on one chunk, the other runs its half
   on another. The output is byte-identical to the release engine's.
4. **The conversation cache is kept on disk** (`--kv-save DIR`). After each answer, when the engine is idle, the
   conversation's cache is written to `DIR`; a starting engine reads it back and continues the conversation instead
   of reading it again.

**Server**

- Thinking for Inkling. Strata 0.2.20 serves Inkling with thinking always off. With the patch it honours
  `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; default `medium`) and returns the
  thinking as `reasoning_content`.
- The thinking limit (`reasoning_budget_tokens`, in the config or the request), which 0.2.20 ignores for Inkling:
  the thinking is counted in Inkling's own thinking channel and closed in Inkling's own tokens, then the answer
  follows.
- `GET /` answers 404 instead of failing when the web page folder (`serve/web`) is not installed.

## Measured

Test machine: 2x RTX 4090 (24 GB, each on a PCIe x8 link), Ryzen 9 9900X, 32 GB of RAM. Prompts are synthetic
records (`validate.py`), thinking off, temperature 0.

Windows, release engine 0.1.66 against the patched one:

| | Release 0.1.66 | Patched |
|---|---|---|
| Read a 31.7K-token prompt | 12.0 s | 7.3 s |
| Read an 85.6K-token prompt | 40.1 s | 23.8 s |
| Read a 1920x1080 picture | about 100 s | about 2 s |
| Next turn after an engine restart, 86K-token conversation | about 26 s | 0.8-1.8 s |

Linux (Strata's Docker image), the next upstream engine 0.1.67 against the patched 0.1.66:

| | Upstream 0.1.67 | Patched 0.1.66 |
|---|---|---|
| Read a 31.7K / 85.6K-token prompt | 9.2 s / 31.9 s | 6.8 s / 22.6 s |
| 85K-token conversation with a picture, turn 1 / turn 2 | 90.7 s / 89.9 s | 25.1 s / 0.7 s |
| Next turn after an engine restart | reads everything again | 0.3 s (86K tokens restored in 0.7 s) |
| 32K-token follow-up, client sends the thinking back | 0.6 s | 0.9 s |
| 32K-token follow-up, client drops the thinking | 1.0 s | 8.0 s |

The last row is where upstream is ahead: 0.1.67 added prompt-end checkpoints for the two-GPU split, which the
patched 0.1.66 does not have (see Limits).

Writing speed is unchanged by the patches: about 94 tokens/s on Linux, 74 on Windows. Memory: 11-12 GB of VRAM per
card when loaded, about 16 GB per card at 578K tokens of context, 1.8 GB of system RAM.

Why two cards: one card holds the model with room for about 120,000 tokens of context. The layer split has room for
500,000, and runs without the engine's speculative drafter and prompt checkpoints.

## Build

Linux, about 10 minutes, needs Docker:

```sh
./build-linux.sh
```

It writes `engine/strata-inkling` and `serve/*.py`. `CUDA_ARCH` (default 89, RTX 40 series) and `BUILD_JOBS` can be
set in the environment.

Windows (Visual Studio 2022 with the C++ workload, CMake, Ninja, the CUDA 13.0 toolkit):

```bat
git clone https://github.com/Niko1221/Strata.git strata-src
cd strata-src
git checkout 2e87c08db18aa4577c22fd623d6ba53252719d63
git apply ..\patches\0001-strata-inkling-engine.patch ..\patches\0002-strata-serve-inkling-thinking.patch
cd ..
build-windows.cmd strata-src
```

The Linux script and both patches were run from this repository. The Windows script is the one the Windows engine
was built with, with the checkout path turned into an argument.

On Windows the engine goes next to Strata 0.2.20's control package: point `"exe"` of the engine config at it (see
`config.windows.json`), put `cublas64_13.dll`, `cublasLt64_13.dll` and `VCOMP140.DLL` beside it, and copy the three
patched files from `strata-src\terminal\serve` over the control package's `serve` folder. The server is started
from the control folder with its own Python: `python -m serve.server --engine strata --config <config> --host
127.0.0.1 --port 25369`. Stop the server before replacing the engine.

## Run on Linux

Needs Docker with the NVIDIA Container Toolkit (CDI devices) and two GPUs.

1. `./build-linux.sh`
2. `models/`: `Inkling-2-Mini-SQ-20.strata` and `Inkling-2-Mini-Vision.strata` (Strata's packs,
   `strata-engine/Inkling-2-Mini-Strata` on Hugging Face).
3. `data/tokenizer/`: the tokenizer folder Strata makes for the pack. Strata's own launcher creates it as
   `Strata-data/packs/inkling-2-mini-sq-20/tokenizer` in its data folder; it holds `tokenizer.json`, `vocab.json`,
   `merges.txt`, `token_type.json` and the model's `chat_template.jinja`.
4. `mkdir kv-cache`, then `cp .env.example .env` and set `STRATA_API_KEY`.
5. `docker compose up -d`. The model loads in about 12 s. The API is OpenAI-compatible at
   `http://127.0.0.1:25369/v1`; `GET /health` reports `"loaded": true` when the engine is ready.

`config.json` holds the engine settings: 12 layers per card, 8-bit KV cache, 500,000 tokens of context, one request
at a time. The engine log is `data/engine.log` (written by the container as root).

To serve other machines, set `BIND_ADDRESS` in `.env`.

## Check it

`validate.py` runs against the running server. Each run replaces the conversation the engine holds.

```sh
K=$(sed -n 's/^STRATA_API_KEY=//p' .env)
python3 validate.py bench --url http://127.0.0.1:25369/v1 --model inkling-2-mini-sq-20 --key $K
python3 validate.py conv1 --url http://127.0.0.1:25369/v1 --model inkling-2-mini-sq-20 --key $K --image PIC.jpg --answers a.json
docker compose restart
python3 validate.py conv2 --url http://127.0.0.1:25369/v1 --model inkling-2-mini-sq-20 --key $K --image PIC.jpg --answers a.json
```

- `bench`: reading speed on a 31.7K and an 85.6K-token prompt (both answer `769`) and the SHA-256 of a 120-token
  greedy answer. Run on the release engine and on the patched one, the hash must be equal; ours is
  `1981cc9c35988c8b` for SQ-20 and for Unbound v3.1.
- `conv1`: an 85K-token conversation with a picture. Turn 2 must show about 86,000 cached tokens and take about a
  second.
- `conv2`, after the restart: turn 3 must again show about 86,000 cached tokens and take under two seconds; turn 4
  answers `294`. The engine log has `[kv-save] restored the saved conversation: N tokens in X s` (Strata writes the
  engine's log late, so the line can show up only after the next start).

## Fine-tunes: `make_pack.py`

Strata publishes a pack only for the original model. `make_pack.py` packs a fine-tune that keeps the architecture and
the quantization, by copying a base pack and replacing every language-model weight with the fine-tune's:

```sh
python make_pack.py model-00001-of-00001.safetensors Inkling-2-Mini-SQ-20.strata out.strata
```

It needs Python 3.14 and numpy, takes about a minute for the 19 GB pack, and reports how many tensors differ from
the base. Check the result with the server stopped; it must print `PASS`:

```sh
strata-inkling --selfcheck --verify-hash --native out.strata --gpus 1,0 --layer-split 12,12 --kv k8v8 --max-context 8192
```

A pack is platform independent. Used for [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound),
an uncensored fine-tune that changes only the weights file (drafter, vision tower, tokenizer and chat template are
the original's): v3.1 is tag `v3.1`, commit `31329411ba0ec4913ca7a94654b408c596c3d062`, weights SHA-256
`2618268a13d1781e73a166baabdf144db18833aacabc619de64316403fc0aca1`. `config.unbound.json` is the config we run it
with; it adds the model card's settings as the defaults for requests that set none: temperature 0.6, top_p 1.0,
thinking effort high, thinking limit 4,096 tokens. Strata 0.2.20 can read Unbound's safetensors directly, but the
output is garbage, so it is served from the pack.

## Limits

- The patch is for the commit above. It does not apply to `strata-inkling` 0.1.67 or later, where the CUDA backend
  and the serve loop changed a lot.
- Two-GPU prompt reading needs a layer split over exactly two GPUs. A step with a picture, and every other setup,
  uses the engine's original path.
- One conversation is cached, in VRAM and on disk. A request from another conversation replaces it.
- On the layer split the cache is reused only when the client sends back exactly what the engine generated,
  thinking included; otherwise the conversation is read again.
- `--kv-save` is offered only when the engine runs without its drafter (it does on the layer split); otherwise the
  engine logs that it is not available. The saved conversation of another model or cache setup is refused.
- Never delete or edit the cache folder while the engine runs: it keeps in memory which records are on disk.
- With another program holding VRAM on a card, the cache cannot grow as far. With 10 GB taken on one card the engine
  ended with `VRAM exhausted growing elastic global KV cache` when a conversation passed about 254K tokens.
- The GPU picture reader's descriptions are not byte-identical to the CPU reader's at temperature 0 (FP32 summation
  order); the content is the same.
- Stopping an answer while a prompt is being read can take up to about 2.5 s, because 16 chunks are fed per step.
- Built and run only for CUDA architecture 89 (RTX 40 series), on Windows and on Linux.

## How it works

**Two-GPU prompt reading** (`ink_runner.cuh`: `forward_seq_pipelined`, `pipe_op`, `pipe_hop`; used from
`run_single_slot_seq` in `ink_cuda_backend.cu`).

- A chunk's forward pass is a list of steps (embed, prelude visits, three passes over the looped layers, coda,
  output mix), each tagged with the GPU that owns its layer.
- Correctness rule: a chunk may enqueue step i only after the chunk ahead of it enqueued step i. Each GPU has one
  compute stream, so a chunk's visit runs after the previous chunk's same visit and sees its KV, convolution and
  sliding-window state.
- Each chunk in flight has its own carried state per GPU (hidden state, block outputs, positions, saved prelude)
  and its own pinned transfer buffer: the cards have no peer access, so hand-offs go through host RAM on per-GPU
  copy streams.
- The enqueue order comes from a small timing model (a visit costs 1, other steps 0.1, a hand-off 0.25; earliest
  possible start first, the older chunk on ties). This is what made it fast: ordering by rounds gave 1.41x and
  alternating GPUs per step 1.48x, because each GPU runs its stream in order and a step whose input is not ready
  holds up the ones behind it. The timing model gave 1.69x. More chunks in flight (3 instead of 2) and separate copy
  streams alone changed nothing.
- One host thread drives both GPUs. After each step `cudaStreamQuery` pushes the queued work to the GPU; Windows'
  WDDM driver otherwise holds it back.

**Picture-aware prompt cache.** The engine keeps, beside the cached tokens, each picture's start position and a
64-bit FNV-1a hash of its file. A prompt reuses the cache only when the pictures inside the reused part are the same
files, and only the pictures after it are encoded.

**Conversation cache on disk** (`KvDisk` in `ink_serve.h`; the `kv_*` methods in `ink_cuda_backend.cu`).

- `kv.bin`: one fixed-size record per position with the keys and values of every full-context attention pass
  (8-bit: about 17 KB per token, 1.45 GB at 86K tokens). A continued conversation appends; a changed one is
  truncated where it differs.
- `state.bin`: an identity line (model file path, size, modification time, cache layout, record size), the tokens,
  the picture positions and hashes, the sliding-window state over the last 1,024 positions and the convolution
  rows: about 90 MB, rewritten after each answer.
- `state.bin` is replaced by renaming `state.tmp` after `kv.bin` is written, and deleted before records it covers
  are overwritten, so a killed engine never leaves a mismatched pair. Saving happens after each answer when no
  command is waiting, because Strata stops the engine by killing it.
- About 90 MB plus the new tokens is written per answer.

## Back to the release engine

In the engine config set `"exe"` to `component:strata-inkling` and `"lib_dirs"` to `[]`, and remove `--kv-save` and
its folder from `args`; remove the `engine` and `serve` mounts from `compose.yaml`.
