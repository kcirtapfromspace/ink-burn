#!/bin/bash
# Gate G1: the release's fixed 841 holdout at step 0, for the parent weights and the released
# weights, in float32 and in mixed precision. Then test T5: a fixed batch is learned.
# Runs inside pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel on a GPU flavour, with the bucket at
# /work and the three-scroll training dataset at /data/studio (read only).
# usage: g1.sh <binary folder under /work/bin> <run folder under /work/runs> <microbatch for T5>
set -euo pipefail
bin=/work/bin/$1; run=/work/runs/$2; t5_microbatch=$3
mkdir -p "$run" /work/weights
( cd "$bin" && sha256sum -c ink-train.sha256 )
LIBTORCH=$(cat "$bin/libtorch-path.txt"); export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
cp "$bin/ink-train" /tmp/ink-train && chmod +x /tmp/ink-train
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$run/gpu.txt"

parent=/work/weights/studio-multiscroll-cpt-20261023-ema.safetensors
parent_sha=ec1f239a9764a6f5d5ed8ec5c217db07cc6c524ededa2467adbc4afd0c0606f5
released=/work/weights/studio-softloss-20261023-ema.safetensors
released_sha=96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90
if [ ! -f "$parent" ]; then
    export DEBIAN_FRONTEND=noninteractive
    command -v curl > /dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates > /dev/null; }
    curl -fsSL --retry 3 -o /tmp/parent.safetensors \
        https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-multiscroll-cpt-20261023/studio-multiscroll-cpt-20261023-ema.safetensors
    echo "$parent_sha  /tmp/parent.safetensors" | sha256sum -c
    cp /tmp/parent.safetensors "$parent"
fi
cp "$parent" /tmp/parent.safetensors 2> /dev/null || true
cp "$released" /tmp/released.safetensors

score() { # <name> <file> <sha> [--autocast]
    name=$1; file=$2; sha=$3; shift 3
    /tmp/ink-train eval --device cuda --threads 8 --checkpoint "$file" --checkpoint-sha256 "$sha" \
        --studio-root /data/studio --batch 4 "$@" | tee "$run/$name.jsonl"
}
score parent-float32 /tmp/parent.safetensors "$parent_sha"
score released-float32 /tmp/released.safetensors "$released_sha"
score parent-mixed /tmp/parent.safetensors "$parent_sha" --precision float16
score released-mixed /tmp/released.safetensors "$released_sha" --precision float16
echo G1-DONE

# T5: sixteen fixed examples of one training row, the parent run's loss, no warp.
/tmp/ink-train train --device cuda --threads 8 --precision float16 \
    --checkpoint /tmp/released.safetensors --checkpoint-sha256 "$released_sha" \
    --studio-root /data/studio --studio-rows 814-native,841-expanded-layer-03-approved-r000001 \
    --no-atlas --replay-from-opened-rows --fixed-batch --plain-augmentation --loss masked \
    --batch 16 --microbatch "$t5_microbatch" --updates 50 --peak-lr 1e-4 --warmup 5 \
    --log-every 5 --eval-every 50 --eval-limit 32 --eval-batch 4 --out /tmp/t5 | tee "$run/t5.jsonl"
cp /tmp/t5/settings.json "$run/t5-settings.json"
echo T5-DONE
