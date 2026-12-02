#!/bin/bash
# Builds ink-train for linux/amd64 against the image's own CUDA build of LibTorch 2.11.
# Runs inside pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel with the bucket mounted at /work.
# Python is never started: LibTorch is found by its path.
# usage: build.sh <source folder under /work, e.g. src/g0>
set -euo pipefail
bundle=/work/$1
export DEBIAN_FRONTEND=noninteractive
command -v curl > /dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates > /dev/null; }
command -v cc > /dev/null || { apt-get update -qq && apt-get install -y -qq build-essential > /dev/null; }
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.1 > /dev/null
. "$HOME/.cargo/env"
# The image keeps PyTorch where its own Python does; find the CUDA library and take its package folder.
LIBTORCH=$(dirname "$(dirname "$(find / -xdev -name libtorch_cuda.so -path "*/torch/lib/*" 2> /dev/null | head -n 1)")")
export LIBTORCH
test -d "$LIBTORCH/include" && test -f "$LIBTORCH/lib/libtorch_cuda.so"
echo "LIBTORCH=$LIBTORCH"; sed -n 's/^__version__ = //p' "$LIBTORCH/version.py"
( cd "$bundle" && sha256sum -c SHA256SUMS --quiet )
rm -rf /tmp/build && cp -r "$bundle" /tmp/build && cd /tmp/build/rust-ink-train
cargo --version
cargo build --release --locked 2>&1 | tail -n 5
out=/work/bin/$(basename "$bundle"); mkdir -p "$out"
cp target/release/ink-train "$out/ink-train"
( cd "$out" && sha256sum ink-train > ink-train.sha256 && printf '%s\n' "$LIBTORCH" > libtorch-path.txt && cat ink-train.sha256 )
ldd target/release/ink-train | grep -E 'torch|c10|not found' || true
echo BUILD-DONE
