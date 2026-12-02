#!/bin/bash
# Prepares the Reader v2 label rows into the bucket (data/reader-rows), from the label dataset
# mounted at /data/reader-v2 and the organisers' public scans.
# Runs on a CPU flavour inside pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel, bucket at /work.
# usage: reader.sh <binary folder under /work/bin> <run folder under /work/runs>
set -euo pipefail
bin=/work/bin/$1; run=/work/runs/$2
mkdir -p "$run" /work/data/reader-rows /tmp/reader-v2
( cd "$bin" && sha256sum -c ink-train.sha256 )
LIBTORCH=$(cat "$bin/libtorch-path.txt"); export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
cp "$bin/ink-train" /tmp/ink-train && chmod +x /tmp/ink-train
sha256sum /data/reader-v2/reader-v2-dense-native-labels.tar /data/reader-v2/manifest.csv | tee "$run/inputs.sha256"
tar -xf /data/reader-v2/reader-v2-dense-native-labels.tar -C /tmp/reader-v2
# Rows are written on local disk first: a row is complete only when its ready.json exists.
mkdir -p /tmp/rows
/tmp/ink-train prepare-reader --labels /tmp/reader-v2/reader-v2-labels \
    --manifest /data/reader-v2/manifest.csv --out /tmp/rows --workers 48 | tee "$run/prepare.jsonl"
cp -r /tmp/rows/. /work/data/reader-rows/
ls /work/data/reader-rows | wc -l | tee "$run/rows.txt"
( cd /tmp/rows && find . -name ready.json | LC_ALL=C sort | xargs sha256sum ) > "$run/ready.sha256"
echo READER-DONE
