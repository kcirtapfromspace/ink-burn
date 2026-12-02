#!/bin/bash
# A training run or a rehearsal of its data. Bucket at /work; the three-scroll dataset at
# /data/studio and the other-scroll dataset at /data/expanded9 (both read only); the Reader rows
# in the bucket under data/reader-rows.
# The run is written on local disk and copied to the bucket every three minutes and at the end;
# a run found in the bucket is continued.
# usage: train.sh <binary folder under /work/bin> <run folder under /work/runs> <parent|released|none> [options of ink-train train]
set -euo pipefail
bin=/work/bin/$1; run=/work/runs/$2; base=$3; shift 3
mkdir -p "$run/out" /tmp/run/out
( cd "$bin" && sha256sum -c ink-train.sha256 )
LIBTORCH=$(cat "$bin/libtorch-path.txt"); export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
cp "$bin/ink-train" /tmp/ink-train && chmod +x /tmp/ink-train
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2> /dev/null || echo 'no GPU'; nproc; free -g | sed -n 2p; df -h /tmp | tail -n 1; } | tee "$run/machine.txt"

weights=()
case "$base" in
    parent) file=studio-multiscroll-cpt-20261023-ema.safetensors; sha=ec1f239a9764a6f5d5ed8ec5c217db07cc6c524ededa2467adbc4afd0c0606f5 ;;
    released) file=studio-softloss-20261023-ema.safetensors; sha=96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90 ;;
    none) file= ;;
    *) echo "unknown base $base" >&2; exit 2 ;;
esac
if [ -n "$file" ]; then
    cp "/work/weights/$file" /tmp/base.safetensors
    weights=(--checkpoint /tmp/base.safetensors --checkpoint-sha256 "$sha")
fi

# The mixture names its rows relative to the release's folders: ../../expanded9/prepared/<id>
# and ../../reader-rows/<id>.
mkdir -p /tmp/layout
ln -sfn /data/expanded9 /tmp/layout/expanded9
ln -sfn /work/data/reader-rows /tmp/layout/reader-rows
sha256sum /work/config/mixture.json | tee "$run/mixture.sha256"

sync_out() {
    for f in /tmp/run/out/*; do
        [ -f "$f" ] || continue
        case "$f" in *.tmp) continue ;; esac
        name=$(basename "$f")
        if [ ! -f "$run/out/$name" ] || [ "$f" -nt "$run/out/$name" ]; then cp "$f" "$run/out/$name"; fi
    done
}
if [ -f "$run/out/resume.json" ]; then cp "$run/out/"* /tmp/run/out/; echo "continuing the run found in $run/out"; fi
( while sleep 180; do sync_out; done ) &
syncer=$!
trap 'kill $syncer 2> /dev/null || true; sync_out; echo SYNCED' EXIT

/tmp/ink-train train --device "${INK_DEVICE:-cuda}" --threads "${INK_THREADS:-16}" "${weights[@]}" \
    --studio-root /data/studio --mixture /work/config/mixture.json --mixture-folder /tmp/layout/a/b \
    --out /tmp/run/out "$@" | tee -a "$run/train.jsonl"
echo TRAIN-DONE
