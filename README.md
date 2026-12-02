# Ink detection in Rust: the Studio model on Burn, and its last training stage

Rust programs for the Studio ink model (`studio-softloss-20261023`, a 3D residual U-Net of
223,355,921 parameters, released by Priyank Aranke; code MIT, weights CC BY-NC 4.0):

- **`ink-burn`** runs the released weights with no Python and no LibTorch, on
  [Burn](https://burn.dev) 0.21: on an Apple GPU (Metal), on NVIDIA cards (CUDA) from a Jetson
  Orin Nano to an H200, and on the CPU. In float32 its map is the reference program's map
  within 0.00001 of probability on every backend.
- **`burn-kernels`** is the library under it: float16 and split-precision 3D convolutions on
  the tensor cores, a fused GroupNorm with SiLU, trilinear upsampling, a search for the
  fastest kernel of each layer on the card at hand, and a self-check that runs before the
  first window. Another model can be built from the same pieces.
- **`ink-train`** trains the same model in Rust on LibTorch 2.11 (through `tch`), with no
  Python. From the release's parent weights and the public training data it reproduces the
  release's last stage: average precision 0.7535 on the release's own holdout, where the
  released weights score 0.7536.
- **`ink-studio`** is the reference: the model on LibTorch, which the other two are held to.

Nothing here is a new ink model. The weights and the recipe are the release's; this is the
same model made to run and to train without a Python stack, measured against it.

## What was measured

Every number is from a run of November 2026 and is given with its conditions in
[docs/results.md](docs/results.md). In short:

**The same map.** One fixed stack of 1,216 x 1,216 pixels (400 windows), the released weights,
`ink-burn` against `ink-studio`. The rule was fixed before the first run: greatest difference
in probability at most 0.002, Pearson r at least 0.9999, the 8-bit maps within one step on
99.9% of pixels (for float16: 0.02, the same r, the same share).

| Precision | Where | Greatest difference | r |
|---|---|---|---|
| float32 | Metal (M5 Max) | 0.0000013 | 0.9999999999999 |
| float32 | CUDA, Tesla T4 | 0.0000013 | 1.0000000000 |
| float32 | CUDA, A10G | 0.0000013 | 1.0000000 |
| float32 | CPU (a 256 px crop) | 0.0000082 | 0.99999999999 |
| split (two float16 parts) | Metal | 0.0000015 | |
| split | CUDA, T4 and A10G | 0.000026 | 0.99999999992 |
| half (float16) | Metal, T4, A10G, A100, H200 | 0.0032 to 0.0033 | 0.9999989 |

**Time, seconds a window** (16 planes of 128 x 128 pixels; one window a batch unless said):

| Machine | `ink-burn` half | `ink-burn` float32 | LibTorch float16 | LibTorch float32 |
|---|---|---|---|---|
| Apple M5 Max, Metal | 0.207 | 0.308 | | 0.385 |
| Jetson Orin Nano 8 GB | 0.638 | 2.854 | no build exists | no build exists |
| Tesla T4 | 0.124 | 1.335 | 0.112 | 0.339 |
| A10G, with its own plan | 0.049 (0.040 at 4 a batch) | 0.660 | 0.053 | 0.075 |
| A100, with its own plan | 0.046 | | 0.016 | 0.034 |
| H200, with its own plan | 0.025 (0.013 at 8 a batch) | | 0.0053 | 0.020 |

The float32 column is Burn's own choice of kernel on Metal, `--conv matmul` on the T4 and
the A10G and `--conv implicit-gemm` on the Jetson. LibTorch's times on the A10G, A100 and
H200 are from an earlier job on the same kind of card.

So: faster than LibTorch on the Apple GPU; on a T4 and an A10G about LibTorch's float16
speed (on the T4 with a peak of 1.9 GB of the card's memory, where the LibTorch process
peaked at 9.8 GB); on an A100 and an H200 LibTorch's float16 is three to five times faster.
In exact float32 on CUDA `ink-burn` is slow (four to nine times LibTorch). `split` is the
precision that reads as float32 does (0.116 s a window on an A10G).

**Training.** 3,000 updates of 64 examples from the release's parent weights on one H200:
92 minutes, 7.68 USD of rented time.

| Weights | AP on the release's PHerc0841 holdout | AUC |
|---|---|---|
| the parent, as published | 0.7791 | 0.8391 |
| the parent, scored by `ink-train eval` | 0.7795 | 0.8392 |
| the released model, as published | 0.7536 | |
| the released model, scored by `ink-train eval` | 0.7536 | 0.8251 |
| **our run of the last stage, final EMA weights** | **0.7535** | 0.8251 |

## Run the model

Build (made with Rust 1.99.1 and 1.100.1; nothing else on a Mac, the CUDA toolkit on Linux):

```sh
cd inference
cargo build --release --locked -p ink-burn --features cpu,metal    # Mac
cargo build --release --locked -p ink-burn --features cpu,cuda     # Linux; CUDARC_CUDA_VERSION=12080 or 12060
```

Get the released weights (CC BY-NC 4.0, not in this repository) and check them:

```sh
curl -fLO https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors
shasum -a 256 studio-softloss-20261023-ema.safetensors
# 96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90
```

Read a stack:

```sh
target/release/ink-burn selfcheck --backend metal
target/release/ink-burn infer studio-softloss-20261023-ema.safetensors STACK.npy OUT_DIR --backend metal
```

- **Input:** a NumPy file of uint8 `[P, H, W]` with at least 16 planes: the layers of a
  flattened surface, in the model's depth order, as the release's own `infer.sh` takes them.
  `--first-plane N` picks the sixteen planes read; `--reverse` gives them to the model in the
  opposite order. A pixel that is zero in every plane is taken as "no surface".
- **Output:** `OUT_DIR/probabilities.npy` (float32 `[H, W]`), `probabilities-u8.npy`, and
  `complete.json` with the hashes of the weights, the input and the outputs, every option,
  the kernels used and the times. `OUT_DIR` must not exist; nothing is overwritten.
- `--precision float32|half|split` and `--plan` choose the arithmetic and the kernels
  (`ink-burn` with no arguments prints all of it). On CUDA: `--precision half --plan r4-t4`,
  or a plan searched on your card by `ink-burn plan --backend cuda --out FILE` and used as
  `--plan @FILE`; the plans found on rented cards are in `inference/rust-ink-burn/plans/`.
  On Metal: `--plan r4`.
- `ink-burn read` reads one large stack at several depths, in both orders and on moved
  window grids in one run, keeping the stack on disk.
- `ink-burn compare A.npy B.npy --max-abs 0.002 --min-r 0.9999 --min-within-one-step 0.999`
  is the rule above as a command; it exits 1 when two maps are not the same.

The library and a whole small model in one file:
[inference/rust-burn-kernels/README.md](inference/rust-burn-kernels/README.md).

## Train the model

See [training/README.md](training/README.md): the LibTorch SDK, the sample rows for the
tests, the evaluation that reproduces the release's published scores, and the job scripts
that ran the reproduction on a rented GPU.

## Limits

- **Half precision is not the same instrument.** Its maps are within the float16 rule, yet on
  a set of real surface tiles one tile changed class under our own downstream screen. Use
  `split` or float32 where the map is measured, `half` where it is looked at.
- **Float32 by Burn's own choice is TF32 on recent NVIDIA cards** (SM 8.0 and later), about
  0.003 from the reference. Two of Burn 0.21's tensor-core product kernels also returned
  wrong values there (a map at r 0.375 on an A10G and r -0.139 on the Jetson). `ink-burn`
  now launches a float32 kernel by name on such cards and checks it before each run; the
  fix was read on an A10G and a T4 and not again on the Jetson. The fault has not been
  reported upstream yet: the small programs written to isolate it
  (`inference/rust-ink-burn/src/bin/matmul_repro.rs`) come out right on their own.
- A plan belongs to one model, one card and one batch size. No plan was searched for the
  Jetson. Half is not bit-repeatable across batch sizes; a card's `split` map and Metal's
  differ by 0.000026.
- The kernel library is inference only, for 3x3x3 convolutions with padding 1 and 1x1x1
  convolutions (the full list is in its README).
- The trainer does not reproduce the release's random streams, so no run matches the
  release update for update; the reproduction is of the final measures. On one test window
  the reproduced weights' map and the released weights' map agree at r 0.9955 and differ by
  0.016 in mean probability.
- A stack must be rendered first. These programs do not read a scroll volume or a surface
  mesh; the trainer reads the release's prepared training rows and, for the Reader rows, the
  organisers' public Zarr store.
- CUDA and the Jetson were measured in November 2026 on the sources as they then stood. The
  files here were built and tested again on a Mac only (see the end of
  [docs/results.md](docs/results.md)).

## Licences and sources

Code: MIT ([LICENSE](LICENSE)). The model, its training recipe and the file
`training/config/mixture.json` are from the Studio release (MIT); the weights and the
training data are CC BY-NC 4.0 and are fetched from their publishers, never copied here. See
[NOTICE.md](NOTICE.md).
