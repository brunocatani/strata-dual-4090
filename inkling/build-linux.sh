#!/bin/sh
# Builds the patched strata-inkling engine for Linux and writes the patched server files.
#
#   engine/strata-inkling                         the engine, built from Strata's 0.2.20 release commit plus
#                                                 patches/0001
#   serve/frontend.py, inkling_dialect.py,        Strata's server files with patches/0002
#   serve/server.py
#
# compose.yaml mounts both over the files of Strata's 0.2.20 image. The build runs in a throwaway container from
# NVIDIA's CUDA 13 development image (the same Ubuntu 24.04 as the Strata image) and takes about 10 minutes.
# CUDA_ARCH is the CUDA architecture to compile for (89 = RTX 40 series), BUILD_JOBS the number of compile jobs.
set -eu
cd "$(dirname "$0")"
COMMIT=2e87c08db18aa4577c22fd623d6ba53252719d63
ARCH=${CUDA_ARCH:-89}
JOBS=${BUILD_JOBS:-12}
name=strata-inkling-build-$$

docker run -d --name "$name" --entrypoint sleep nvidia/cuda:13.0.0-devel-ubuntu24.04 7200 >/dev/null
trap 'docker rm -f "$name" >/dev/null' EXIT
docker cp patches "$name":/patches
docker exec "$name" bash -ec "
  apt-get update
  apt-get install -y --no-install-recommends cmake ninja-build git
  git init -q /w
  cd /w
  git fetch -q --depth 1 https://github.com/Niko1221/Strata.git $COMMIT
  git checkout -q FETCH_HEAD
  git apply /patches/0001-strata-inkling-engine.patch /patches/0002-strata-serve-inkling-thinking.patch
  cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_PORTABLE=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DSTRATA_INK_CUDA_ARCHS=$ARCH
  cmake --build build --target strata-inkling -j $JOBS"
mkdir -p engine serve
docker cp "$name":/w/build/src/inkling2/strata-inkling engine/strata-inkling
for f in frontend.py inkling_dialect.py server.py; do
  docker cp "$name":/w/terminal/serve/$f serve/$f
done
sha256sum engine/strata-inkling serve/*.py
