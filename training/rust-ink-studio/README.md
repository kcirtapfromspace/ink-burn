# ink-studio

The Studio ink model on LibTorch 2.11 through `tch` 0.24: the reference the Burn port and the
trainer are held to. It is a transcription of the release's Python into Rust. No Python
runs; LibTorch and Apple's tensor kernels are native dependencies.

```sh
export LIBTORCH=/absolute/path/to/libtorch      # the folder that holds lib/ and include/
export DYLD_LIBRARY_PATH="$LIBTORCH/lib"        # Linux: LD_LIBRARY_PATH
cargo build --release --locked
cargo test --release --locked -- --test-threads=1

target/release/ink-studio infer CHECKPOINT STACK.npy OUT_DIR \
    [--first-plane 0] [--reverse] [--stride 64] [--batch-size 1] [--threads 6] [--device cpu|mps]
target/release/ink-studio compare-devices CHECKPOINT STACK.npy --crop 0 0
target/release/ink-studio inventory CHECKPOINT OUT_DIR
```

The binary embeds an rpath to the SDK it was built against; keep the SDK at that path.

**Input.** uint8 `[P, H, W]`, `P >= 16`, at most 1 GiB and 16,777,216 pixels in `H x W` (the
Burn program's `read` has no such cap). The planes read are `first-plane .. first-plane+15`;
`--reverse` reverses those sixteen planes, not the whole stack. A NumPy file carries no
spacing and no depth orientation: the caller gives the planes in the model's depth order.

**Defaults.** First plane 0, forward order, stride 64, batch size 1, six intra-op threads,
one inter-op thread, float32 on the CPU, a Hann blend. Accumulation is float32 in the
reference's window order.

**The checkpoint.** The expected SHA-256 is the release's;
`--checkpoint-sha256 HASH` names another checkpoint of the same architecture. The reader
streams the safetensors file and checks contiguous float32 storage, each tensor's name and
shape, finite weights, that every tensor is consumed exactly once, and the parameter count
(214 tensors, 223,355,921 parameters). It never reads a pickle.

**Output.** `OUT_DIR` is claimed atomically and must not exist. `probabilities.npy` is
float32 `[H, W]`; `probabilities-u8.npy` is `rint(255 p)` with ties to even; `complete.json`
is written last with the hashes of the checkpoint, the input, the outputs and the binary,
every option, the planes read, window counts, times and the range.

**The Apple GPU.** `--device mps` and `compare-devices` need a LibTorch built with it. There
is no fallback: an operation it lacks is an error, and `PYTORCH_ENABLE_MPS_FALLBACK=1` is
refused. `compare-devices` runs one 256 x 256 crop on the CPU and then on the GPU and prints
the greatest difference in probability.

**What its tests establish.** The structural test runs the full architecture and parameter
count with small random weights and checks finite output, the output shape, depth reversal
and the asymmetric depth pooling. That is a transcription that agrees with itself. Its
agreement with the release is by score: through the trainer's evaluation the released
weights give the release's published holdout AP (0.7536), see
[../../docs/results.md](../../docs/results.md).
