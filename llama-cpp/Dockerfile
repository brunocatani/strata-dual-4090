# llama.cpp server built for RTX 4090 (CUDA architecture 89).
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS build
# llama.cpp v0.7.0
ARG LLAMA_COMMIT=620d2225cc436ab0b001e3200e590e3b286ef9ab
ARG CUDA_ARCHITECTURES=89
ARG BUILD_JOBS=16
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git cmake ninja-build g++ libssl-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git init . && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch --depth 1 origin ${LLAMA_COMMIT} && git checkout --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${LLAMA_COMMIT}"
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
    -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_OPENSSL=ON -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build --target llama-server --parallel ${BUILD_JOBS}
RUN mkdir /out \
    && cp build/bin/llama-server /out/ \
    && find build -name '*.so*' -exec cp -P -t /out/ {} + \
    && cp -P /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so* /out/ \
    && cp -P /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so* /out/

FROM nvidia/cuda:12.8.1-base-ubuntu24.04@sha256:133c78a0575303be34164d0b90137a042172bdf60696af01a3c424ab402d86e2 AS runtime
ARG LLAMA_COMMIT=620d2225cc436ab0b001e3200e590e3b286ef9ab
LABEL org.opencontainers.image.title="llama-server-cuda" \
      org.opencontainers.image.revision=${LLAMA_COMMIT}
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3t64 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /app/
COPY --from=build /src/LICENSE /licenses/llama.cpp.LICENSE
COPY run.sh /app/run.sh
ENV LD_LIBRARY_PATH=/app:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_CACHE_PATH=/tmp/cuda-cache
RUN missing="$(ldd /app/llama-server | grep 'not found' | grep -v 'libcuda.so.1' || true)" \
    && if [ -n "$missing" ]; then echo "$missing"; exit 1; fi
WORKDIR /app
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["/app/run.sh"]
