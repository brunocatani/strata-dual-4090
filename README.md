# strata-dual-4090

Patches, build scripts and Docker Compose setups for serving large language models on one PC with two RTX 4090
cards, with [Strata](https://github.com/Niko1221/Strata) and [llama.cpp](https://github.com/ggml-org/llama.cpp).

| Folder | Model and engine | What is here |
|---|---|---|
| [`inkling/`](inkling/) | Inkling-2-Mini on Strata 0.2.20 | Two patches. Engine: pictures read on the GPU, a prompt cache that survives pictures, prompt reading on both GPUs at once, the conversation cache kept on disk. Server: thinking and the thinking limit for Inkling. Build scripts for Linux and Windows, a Compose setup, a pack builder for fine-tunes, a validation script. |
| [`flash-next/`](flash-next/) | Qwen3.8-Flash-Next on Strata v0.2.1 with the ExTV dual-GPU patches | Dockerfile, Compose setup and engine settings for two 24 GB cards and 32 GB of RAM. |
| [`llama-cpp/`](llama-cpp/) | Swift-1.5-Qwen3.8-27B on llama.cpp | Server image, Compose setup, one server patch. |

## Results of the Inkling patches

Measured on 2x RTX 4090; the tables, commands and limits are in [`inkling/README.md`](inkling/README.md).

| | Before | After |
|---|---|---|
| Read an 85.6K-token prompt (Windows, release engine) | 40.1 s | 23.8 s |
| Read a 1920x1080 picture (Windows, release engine) | about 100 s | about 2 s |
| Second turn of an 85K-token conversation with a picture (Linux, next upstream engine) | 89.9 s | 0.7 s |
| Next turn after an engine restart, 86K-token conversation (Windows) | about 26 s | 0.8-1.8 s |

## Test machine

2x RTX 4090 (24 GB, each on a PCIe x8 link), Ryzen 9 9900X, 32 GB of RAM, NVMe storage. Linux: Ubuntu 22.04,
kernel 6.8, Docker 29 with the NVIDIA Container Toolkit, NVIDIA driver 595. Windows: Visual Studio 2022 and the
CUDA 13.0 toolkit for the engine build. Nothing here was run on other hardware.

## Not in this repository

Model weights and packs, built engines, NVIDIA's libraries and third-party chat templates. Each folder's README
says where the files it needs come from.

## Licence

MIT, see [`LICENSE`](LICENSE). The patches are changes to MIT-licensed projects and stay under their terms:
Strata, copyright (c) 2026 Niko1221 and the Strata contributors; llama.cpp, copyright (c) 2023-2026 The ggml
authors. The ExTV patch series (MIT, copyright (c) 2026 ExTV) is downloaded when the Flash-Next image is built.
