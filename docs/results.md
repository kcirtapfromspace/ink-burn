# What was measured

The programs were written and measured from 17 to 20 November 2026 in a private research
repository. Each rule below was written down before the run it judges. The numbers are
copied from that work's records with their dates and conditions; the records themselves
(job logs, maps, binaries) are not in this repository. The last section says what was run
again from these files.

Machines: an Apple M5 Max and an Apple M1 Ultra; a Jetson Orin Nano 8 GB (CUDA 12.6, 5 GiB
of memory allowed); rented cards on Hugging Face Jobs (Tesla T4, A10G, A100 80 GB, H200) at
0.40, 1.00, 2.50 and 5.00 USD an hour then.

## Inference: `ink-burn` against the reference

**The reference.** A stack of uint8 `[17, 1216, 1216]` rendered from a scroll surface
(SHA-256 `65d3d055cf07…e70046`), the released weights (`96b32628…0b0e90`), first plane 0,
stride 64: 400 windows. The reference map is `ink-studio`'s (LibTorch 2.11, float32) on the
M1 Ultra's GPU (SHA-256 `338efd293a7f…106d5783`). The stack is derived scan data and is not
here; `ink-burn compare` applies the same rule to any two maps of your own.

**The rule, R1.** The same map if all three hold: greatest absolute difference in
probability 0.002 or less; Pearson r 0.9999 or more; the 8-bit maps at most one step apart
on 99.9% of pixels or more. For float16 (R1h) the first bound is 0.02, set before any
float16 number existed, because float16 carries about three decimal digits.

| Precision, kernel | Where | Greatest difference | r | 8-bit maps | Word |
|---|---|---|---|---|---|
| float32 | CPU (Burn's ndarray), a 256 px crop | 8.2e-6 | 0.99999999999 | 19 of 65,536 one step apart, none further | SAME |
| float32, Burn's choice | Metal, M5 Max | 1.3e-6 | 0.9999999999999 | 29 of 1,478,656 one step apart, none further | SAME |
| float32 | CUDA, Tesla T4 | 1.3e-6 | 1.0000000000 | 30 one step apart, none further | SAME |
| float32, `--conv matmul` | CUDA, A10G and T4, after the fix below | 1.31e-6 | 1.0000000 | all within one step | SAME |
| float32, `--conv implicit-gemm` | Jetson, the crop | 0.0013 | 0.9999996 | all within one step | SAME |
| split | Metal | 1.49e-6 | | | SAME |
| split, the T4's plan | T4 and A10G (one file, to the byte) | 2.63e-5 | 0.99999999992 | 905 one step apart, none further | SAME |
| half | Metal, M5 Max | 0.0032 | 0.9999989 | 93.86% equal, 6.14% one step apart, none further | SAME IN HALF |
| half, the T4's plan | T4, A10G, A100 | 0.00327 | 0.9999989 | the same | SAME IN HALF |
| half, the T4's plan | H200 | 0.00323 | 0.9999989 | | SAME IN HALF |
| half, the T4's plan | Jetson, the crop | 0.0014 | 0.9999996 | all within one step | SAME IN HALF |

For scale, `ink-studio` on the M5 Max's GPU differs from the reference map (made on the M1
Ultra's GPU) by 5.1e-7. The split figure on Metal is the kernel builder's own reading.

**Time, seconds a window** (forward pass, median after warm-up, one window a batch unless
said; LibTorch on the same card in the same job where given):

| Machine | `ink-burn` half | `ink-burn` split | `ink-burn` float32 | LibTorch float16 | LibTorch float32 |
|---|---|---|---|---|---|
| M5 Max, Metal, GPU otherwise idle (two rounds) | 0.207, 0.242 | | 0.308, 0.384 | | 0.385, 0.448 |
| Jetson Orin Nano 8 GB, the T4's plan | 0.638 | | 2.854 (`implicit-gemm`) | | |
| Tesla T4, its plan | 0.124 | 0.312 | 1.335 (`matmul`) | 0.112 | 0.339 |
| A10G, the T4's plan | 0.079 | 0.204 | 0.660 (`matmul`) | 0.053 | 0.075 |
| A10G, its own plan | 0.049 | 0.116 | | | |
| A10G, its own plan, 4 windows a batch | 0.040 | 0.092 | | | |
| A100, the T4's plan | 0.055 | | | 0.016 | 0.034 |
| A100, its own plan (a thin search) | 0.046 | | | | |
| H200, the T4's plan | 0.039 | | | 0.0053 | 0.020 |
| H200, its own plan | 0.025 | | | | |
| H200, its own plan, 8 windows a batch | 0.013 | | | | |
| CPU, M5 Max, 8 threads | | | 87 | | 2.4 (6 threads) |

- On each card its own plan draws the same map, to the byte, as the T4's plan draws on that
  card: a tiling changes the time and not one value. The plans are in
  `inference/rust-ink-burn/plans/`, unchanged, so their SHA-256 are those the runs recorded;
  the files their `found_by` blocks name belong to the records and are not here.
- Memory at the peak: 1,865 MiB of the T4 in half by the plan, where the LibTorch process
  peaked at 9,793 MiB; 2,692 MiB on the A10G; about 1.6 GB of the Jetson's 7.76; 3.3 to
  3.6 GB on the Mac (`ink-studio` 3.2 GB).
- A million windows in half at the prices above, one a batch and in the best batch: T4 14
  and 13 USD; A10G 14 and 11; A100 32 and 17; H200 35 and 18.
- The first window on a new machine is slow (15 s to three minutes): Burn compiles and times
  its kernels once and keeps the choice in the tune cache (`--tune-cache DIR`).
- The stock port, before the kernels of `burn-kernels`, ran 5.79 s a window on the T4, 18
  times LibTorch's float32.

## The float32 product on TF32 cards

Two things were found on cards whose tensor cores take TF32 (SM 8.0 and later: A10G, A100,
H200, the Jetson) and neither on a T4.

1. Float32 by Burn's own choice (`--conv auto`) is computed in TF32 there: 0.0032 to 0.0033
   from the reference, outside R1's 0.002. Of the tensor-core product kernels that launch on
   such a card, all fourteen multiply float32 operands as TF32.
2. `--conv matmul` gave a wrong map on the A10G (greatest difference 0.82, r 0.375) and on
   the Jetson (0.678, r -0.139). Burn 0.21's `Tensor::matmul` hands a float32 product to an
   autotuner that keeps the fastest of cubek's kernels. Two of them,
   `matmul_specialized_cyclic_mma` and `matmul_specialized_cyclic_cmma`, returned values
   that depended on what earlier kernels of the process had left in memory, for products of
   some depths (the model has two such). A wrong map needs the tuner to keep one of the two
   and other data to lie where they read, which is why an A100 and an H200 were right.
   Not found: a small program through Burn's tensor API alone that goes wrong.

**The fix.** On such a card every float32 matrix product of the port is launched as cubek's
`matmul_simple_unit_max_tile_size` by name (float32 registers, no tensor core), and a
self-check runs every kernel path at the model's own shapes against a result computed
another way before the first window. Read after the fix: float32 `matmul` SAME by R1 on the
A10G (1.31e-6; 0.660 s a window) and unchanged on the T4 in value and in time (1.337 s
against 1.335). The self-check cannot catch a kernel that is right when checked and wrong
later. The fix was not run again on the Jetson. `src/bin/matmul_repro.rs` holds the small
programs written to isolate the fault (exact whole-number products through Burn's public
API); alone they came out right, and the fault showed only after another kernel had been
launched by name, and in the port.

## Tests on CUDA

19 November, the workspace's tests with `--features cpu,cuda`, each test in a process of its
own: 24 passed, none failed, none ignored, on an A10G and on a T4. Before that, four tests
had failed on the A10G, each naming Burn's own float32 choice (TF32, point 1 above); they
were mended in test code only, to hold on such a card the float32 kernels the port uses.

## Is it the same instrument

A map inside R1 can still move a count made from it. The research project counts stroke
features on tiles of a traced surface and sorts each tile into a class. On 7 tiles of one
winding and one strip of known writing, both plane orders:

- float32 on Metal: every count equal to `ink-studio`'s;
- split on Metal, and split on an A10G with its own plan (the winding only): every count
  equal;
- half: five counts moved by one bound and one tile changed class.

So half precision is for looking, and split or float32 for measuring.

## Training: `ink-train`

**Tests** (58 in the crate, on a Mac): the trainable model equals the inference program
exactly on equal weights in evaluation mode and its saved weights load back with all 214
tensors consumed once; both losses equal hand-worked values; AdamW equals two hand-worked
updates and resumes identically from its saved moments; crops of real dataset rows equal a
pixel-by-pixel construction that shares no code with the store (1,942 compared); every one
of 396 Blosc tiles decodes to its declared size; with every augmentation probability at zero
the output equals the centre of its input within 7.6e-6 of a grey level; over 1,000 draws
all 12 selection rates lie within three standard errors of the reference's probabilities.

**G0, the binary on a rented GPU** (17 Nov, Tesla T4, seeded random weights): the model on
CUDA against the CPU, 9.3e-9 on logits up to 0.0037.

**G1, the evaluation** (17 Nov, T4, 27 minutes). The release's fixed PHerc0841 holdout, all
1,334 patches, on the release's labelled pixels (15,791 ink, 29,558 background). The gate:
each AP within 0.003 of the published figure.

| Weights | Precision | AP | Published | AUC | Published |
|---|---|---|---|---|---|
| parent (`ec1f239a…`) | float32 | 0.77946 | 0.7791 | 0.83920 | 0.8391 |
| released (`96b32628…`) | float32 | 0.75360 | 0.7536 | 0.82506 | |
| parent | float16 | 0.77951 | | 0.83922 | |
| released | float16 | 0.75365 | | 0.82507 | |

On one fixed microbatch the loss fell from 0.264 to 0.0097 in fifty updates.

**The data, rehearsed on a CPU machine before any GPU was rented:** all 199 three-scroll
rows (37.17 GB, 195 s) and all 116 rows of the mixture (59.60 GB, 334 s) opened with no
refusal; 200 batches of 64 drawn in 52 ms each. The Reader rows: 48 rows, 99,693 samples,
25.45 GB; 4,520 chunks (4.7%) were absent from the public scan store and read as zeros, none
under a supervised pixel.

**G2, the last stage reproduced** (18 Nov, one H200, 92 minutes, 7.68 USD; 3,000 updates of
64 examples from the parent weights in bfloat16, 1.41 s an update, none skipped; seed
2026102301). The gate, fixed first: holdout AP between 0.735 and 0.770 (the release's own
three evaluations of this stage read 0.7538, 0.7448 and 0.7536); the map of a fixed test
stack against the released weights' map at r 0.95 or more; and a screen of two lines of
known writing no worse than the released model's.

| Update | AP | AUC | Median probability on background |
|---|---|---|---|
| 0 (the parent) | 0.7791 | 0.8391 | 0.081 |
| 1,000 | 0.7432 | 0.8182 | 0.222 |
| 2,000 | 0.7443 | 0.8193 | 0.233 |
| 3,000, final | **0.7535** | 0.8251 | 0.229 |
| the released model (G1) | 0.7536 | 0.8251 | 0.222 |

The test stack's map against the released weights' map: r 0.9955, mean difference in
probability 0.016, greatest 0.249. The screen read the same on both lines in both plane
orders for the two models. All three held: REPRODUCED. It shows that the training rows'
crops, the augmentation, the samplers, the loss and the optimizer do what the release's do
in the final measures. It does not show that two models agree letter for letter, nor
anything about surfaces unlike the training data.

That run was made from the source one step earlier than these files. The only difference is
the optional `--defect-bank` path (`defects.rs`, its flags and the `mask-bank` command in
`main.rs`, and its 20 lines of use in `train.rs`), which is off unless asked for.

## Run again from these files

1 December 2026, on an Apple M1 Ultra (macOS 27.2) with Rust 1.100.1 and the LibTorch 2.11
SDK, from commit `ec32090` of the copy on GitHub; the maps are from a fresh clone of it.

**Tests.**

| Crate | Command | Result |
|---|---|---|
| `burn-kernels` | `cargo test --release --locked --features cpu,metal`, tune caches empty | 56 of 56, and the small model's own test |
| `ink-burn` | the same run | 49 of 49; one ignored by default (two minutes on the CPU backend) |
| `ink-studio` | `cargo test --release --locked -- --test-threads=1` | 8 of 8 |
| `ink-train` | `cargo test --release --locked`, sample rows from `training/samples/fetch.sh` | 58 of 58; one ignored by default (it needs a GPU) |

The sample rows are 33 files, each of the size and SHA-256 in `fetched.tsv`; the fetched
`data.json` has the SHA-256 the release recorded (`01eecf6d…bda41a7f`).

**One thing found.** Run side by side with empty tune caches, three `ink-burn` tests failed:
`cpu_and_metal::agree_on_the_whole_network`, its TF32 variant and
`metal_half::half_agrees_with_float32_at_full_size`. Each asks two passes of one network for
the same bits. In the two float32 tests the passes differed by 1.9e-9 to 2.0e-8 on values
of 1e-2, for the kernels that go through Burn's autotuner (`auto`, `matmul`) and not for
`direct`, and agreement with the CPU held (4e-6 of the greatest logit, where the bound is
1e-4). In the half test they differed by about 1e-7 on values of 0.1.
Alone, or once the cache is filled, all three pass, with empty caches too. So the tests of
`inference/` now run one at a time (`inference/.cargo/config.toml`). It took both at
once, tests side by side and empty caches, which points at several threads timing kernels
for the same shapes together; that cause is likely, not proven. A run of the program is one
job on the device, and alone on an empty cache two passes gave the same bits.

**The reference stack on Metal**, each map against the LibTorch reference map of November:

| | Greatest difference | r | 8-bit maps | By the rule |
|---|---|---|---|---|
| `ink-burn` float32 | 1.07e-6 | 0.999999999996 | 26 of 1,478,656 one step apart, none further | same |
| `ink-burn` split, `--plan r4` | 1.25e-6 | 1.000000000000 | 34 one step apart, none further | same |
| `ink-burn` half, `--plan r4` | 0.00323 | 0.9999989 | 93.89% equal, 6.11% one step apart, none further | same in half |
| `ink-studio`, `--device mps` | 0 | 1 | all equal | the same file (SHA-256 `338efd293a7f…106d5783`) |

The self-check passed before each run. No time is given: the GPU was shared.

**Not run again:** anything on CUDA or on the Jetson, and `ink-train eval` and `train`, which
need the full datasets and a large card.

## The Mac download, v0.1.0

26 December 2026, on an Apple M1 Ultra (macOS 27.2.1) with Rust 1.101.0, from a fresh clone. The
program tested here is the one in the release's download.

**Tests.** `cargo test --release --locked --features cpu,metal` in `inference/`: 56 of 56 in
`burn-kernels` and 49 of 49 in `ink-burn`, one ignored by default (two minutes on the CPU
backend). The self-check passed on Metal.

**Three scrolls.** One public window of each, `[17, 384, 384]`, float32, first plane 0, each map
against `ink-studio`'s (LibTorch 2.11) of the same window on the same Mac. By the rule R1:

| Scroll | Plane order | Stride | Greatest difference | 8-bit maps, of 147,456 pixels | Word |
|---|---|---|---|---|---|
| PHerc0139 | as stored | 64 | 6.0e-7 | 3 one step apart, none further | SAME |
| PHerc0139 | `--reverse` | 64 | 5.4e-7 | all equal | SAME |
| PHerc0139 | as stored | 48 | 7.2e-7 | all equal | SAME |
| PHerc0009B | as stored | 64 | 4.5e-7 | 2 one step apart, none further | SAME |
| PHerc0009B | `--reverse` | 64 | 7.7e-7 | 1 one step apart, none further | SAME |
| PHerc0814 | as stored | 64 | 6.6e-7 | 2 one step apart, none further | SAME |
| PHerc0814 | `--reverse` | 64 | 8.6e-7 | 8 one step apart, none further | SAME |

As a control, a map against the map of the reversed planes is refused by the same rule. The
model was trained on parts of these three scrolls, so the table shows equal output and not
accuracy. No time is given: the GPU was shared.

**Not run:** other Macs, older versions of macOS, CUDA and the Jetson.
