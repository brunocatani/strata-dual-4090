# Strata v0.2.1 (github.com/Niko1221/Strata) with the ExTV dual-GPU patch series
# (github.com/ExTV/strata-5090-4070, patches 01-08), built for RTX 4090 (CUDA architecture 89).
# The engine is compiled for the CPU of the machine that builds the image, as ExTV builds it.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d AS build
ARG STRATA_COMMIT=90767252f420e25223c739d604145ad15911d48b
ARG EXTV_COMMIT=352dc9f8b0874cc6fd9410f4278f52c183b5271c
ARG CUDA_ARCHITECTURES=89
ARG BUILD_JOBS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git cmake ninja-build g++ patch python3 python3-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git clone https://github.com/Niko1221/Strata.git strata \
    && git -C strata checkout --quiet --detach ${STRATA_COMMIT} \
    && git clone https://github.com/ExTV/strata-5090-4070.git extv \
    && git -C extv checkout --quiet --detach ${EXTV_COMMIT}
# The patches overlap and must go in order.
RUN cd strata && for p in ../extv/patches/[0-9][0-9]-*.patch; do patch -p1 --forward --quiet < "$p"; done
RUN cd strata && python3 -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt
RUN cd strata && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_MMQ_KQUANTS=OFF -DSTRATA_Q6K_EXPERTS=OFF -DSTRATA_MMQ_TQ_OVERLAY=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
    && cmake --build build --target strata -j${BUILD_JOBS}
RUN cd strata && cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_DIR=/src/strata/build/_deps/strata_llamacpp-src -DSTRATA_VISION_CUDA=ON \
      -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
    && cmake --build build-vision --target strata-vision -j${BUILD_JOBS}
# The engine tree without build intermediates: binaries, Python code and data, the venv, gguf-py for the
# preparation tools, and ExTV's PLE header tool.
RUN mkdir -p /out/strata/build /out/strata/build-vision/bin /out/strata/third_party/llama.cpp \
    && cd strata && git ls-files -z | xargs -0 cp --parents -t /out/strata \
    && cp build/strata /out/strata/build/ \
    && cp build-vision/bin/strata-vision /out/strata/build-vision/bin/ \
    && cp -r .venv /out/strata/ \
    && cp -r build/_deps/strata_llamacpp-src/gguf-py /out/strata/third_party/llama.cpp/ \
    && cp ../extv/tools/ple_header_patch.py /out/strata/tools/ \
    && cp LICENSE /out/strata/LICENSE.strata && cp ../extv/LICENSE /out/strata/LICENSE.extv

FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04@sha256:95318efecfd68ab3d109da5277863257b06137c84f34a87f38de970d5cd035d3 AS runtime
ARG STRATA_COMMIT=90767252f420e25223c739d604145ad15911d48b
ARG EXTV_COMMIT=352dc9f8b0874cc6fd9410f4278f52c183b5271c
LABEL org.opencontainers.image.title="strata-flash-next" \
      org.opencontainers.image.revision="strata-${STRATA_COMMIT} extv-${EXTV_COMMIT}"
RUN apt-get update && apt-get install -y --no-install-recommends python3 libgomp1 socat \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/strata /opt/strata
COPY run.sh prepare.sh /opt/
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_CACHE_PATH=/tmp/cuda-cache \
    PYTHONDONTWRITEBYTECODE=1 \
    STRATA_GGUF_PY=/opt/strata/third_party/llama.cpp/gguf-py \
    HOME=/tmp
WORKDIR /opt/strata
USER 1000:1000
EXPOSE 8080
ENTRYPOINT ["/opt/run.sh"]
