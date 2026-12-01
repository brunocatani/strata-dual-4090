# Qwen3.8-Flash-Next on Strata v0.2.1 with two 24 GB GPUs

A Docker image and Compose setup that serve Qwen3.8-Flash-Next from [Strata](https://github.com/Niko1221/Strata)
v0.2.1 (commit `90767252f420e25223c739d604145ad15911d48b`) with the
[ExTV dual-GPU patch series](https://github.com/ExTV/strata-5090-4070) (commit `352dc9f8b0874cc6fd9410f4278f52c183b5271c`,
patches 01-08), built for RTX 4090.

| File | What it is |
|---|---|
| `Dockerfile` | Builds Strata with the ExTV patches and Strata's image encoder (`strata-vision`). |
| `compose.yaml` | The server (`llm`) and the one-time model preparation (`prepare`). |
| `config.json` | The engine settings for two RTX 4090s and 32 GB of RAM. |
| `prepare.sh` | Builds the dense pack, the draft runtime and the tokenizer folder, and patches the PLE table's header. |
| `run.sh` | Starts the server and publishes it without an API key. |
| `download.sh` | Downloads the model files with pinned revisions and SHA-256 checks. |

## Setup

- 262,144 tokens of context, images, speculative decoding with 4 draft tokens, 8-bit KV cache, one request at a
  time.
- Layers 0-30 on the first GPU and 31-47 on the second. The experts the GPUs do not hold sit in 14 GiB of
  page-locked RAM.
- The container is capped at 26 GiB of RAM without swap (the engine gets the same figure as `--memory-limit-mib`),
  so it is killed instead of freezing the host.
- `--vram-reserve-mib 700` leaves 700 MiB of the first GPU free. We stop the desktop session while this model runs,
  so its VRAM and RAM go to the model.
- The base model's refusal direction is projected out at run time with a control vector (`--control-vector-scaled`,
  `--control-vector-layer-range`, `--cvec-mode`, `--cvec-dir` in `config.json`; the vector is from
  `alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF`). We only ran it with these arguments.
- ExTV's `--prefill-main` is not used: on two RTX 4090s it made every prompt longer than one 4096-token chunk end in
  non-finite logits.

## Run

```sh
./download.sh                                        # about 140 GB into ./models
mkdir -p data templates
docker compose build
docker compose --profile prepare run --rm prepare    # once
docker compose up -d
```

The API is OpenAI-compatible at `http://127.0.0.1:25369/v1` (also `/v1/responses` and `/v1/messages`), model
`qwen3.8-flash-next-strata`, no API key. To serve other machines, set `BIND_ADDRESS` in the environment and add
`"allowed_hosts": ["<the address or name clients use>"]` to `config.json`. The engine log is `data/strata.log`.

**Chat template.** `prepare.sh` links `templates/sharp-xhigh.jinja` as the chat template of the tokenizer folder the
config uses (`/data/pack/tokenizer-sharp`). That file is a third-party template and is not in this repository: ours
is the Sharp template for Qwen3.8 (version 22.5.0) with `xhigh` as the default effort and without the blocks the
Codex desktop app adds to its prompts. To use the template that comes with the model, set `"tokenizer"` in
`config.json` to `/data/pack/tokenizer`; we did not run that.

## Measured

2x RTX 4090, Ryzen 9 9900X, 32 GB of RAM; thinking off, temperature 0, synthetic prompts.

| | Result |
|---|---|
| Writing, short prompts | 129-219 tokens/s |
| Read a 40.4K-token prompt | 12.8 s |
| Read a 108.7K-token prompt | 33.7 s (3,200 tokens/s) |
| Read a 250K-token prompt | 133-154 s, then 131-142 tokens/s; the hidden value was found |
| 108K-token conversation with a 1920x1080 picture | first turn 34.2 s, next turns 0.2-0.3 s |
| 40K-token follow-up after thinking, client drops the thinking | 0.4 s (40,386 of 40,416 tokens reused) |
| Container RAM at 250K tokens | 23.4 of 26 GiB |

What it does not keep:

- **A restart.** The conversation is read again (108K tokens: 33.9 s). Strata's session files
  (`--slot-save-path`) answer `session files do not support --layer-split` on this setup.
- **A change of thinking effort between turns.** The template writes the effort near the top of the prompt, so the
  whole conversation is read again (40K tokens: 12.8 s).
- **A second conversation.** One conversation is held; a request from another one replaces it, and only what both
  share at the start is reused, in steps of 16,384 tokens.
