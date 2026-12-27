# Training the Studio ink model in Rust

`rust-ink-train` builds one program, `ink-train`, on LibTorch 2.11 through `tch` 0.24. No
Python runs at any step: the release's Python was read as the reference, and LibTorch is
found by its path. `rust-ink-studio` is the reference inference program on the same library;
the trainer's model in evaluation mode equals it exactly on equal weights (a unit test), and
the weights it saves load back through `ink-studio` and `ink-burn`.

What it reproduces is the release's last stage (`studio-softloss-20261023`): from the parent's
EMA weights, a fresh AdamW (weight decay 0.01), 3,000 updates of 64 examples (4 microbatches
of 16; 20 replay examples from PHerc0814, PHerc0841 and PHerc0009B and 44 from the other
scroll groups by `config/mixture.json`), loss 0.5 masked BCE with label smoothing 0.25 plus
0.5 microbatch Dice on the central 96 pixels, warm-up 200, peak 6e-5, cosine to 2%, gradient
clip 1.0, EMA 0.998.

## Build and test

You need Rust and the LibTorch 2.11 SDK (the folder that holds `lib/` and `include/`; the
`torch` folder of a PyTorch 2.11 installation is one).

```sh
export LIBTORCH=/absolute/path/to/libtorch
export DYLD_LIBRARY_PATH="$LIBTORCH/lib"        # Linux: LD_LIBRARY_PATH

export HF_TOKEN=...                             # a read token; see below
sh training/samples/fetch.sh                    # 0.3 GB of sample rows, each checked by SHA-256
cd training/rust-ink-train
cargo test --release --locked                   # runs one test at a time (.cargo/config.toml)
cargo build --release --locked                  # target/release/ink-train
```

About half of the sample files are from the main Studio dataset, which since December 2026 asks for a
free Hugging Face login and for its terms to be accepted on
[its page](https://huggingface.co/datasets/paranke/vesuvius-814-841-9b-studio-training-data).
Do that once, then make a read token in your Hugging Face settings.

The data tests fail, and do not skip, when the sample rows are missing. `INK_TRAIN_SAMPLES`
names another folder for them. The tests of `rust-ink-studio` need no data:
`cargo test --release --locked -- --test-threads=1` in that folder.

## The commands

`ink-train` with no arguments prints every option. Each result is JSON on standard output.

```sh
# Does this device run the model as the CPU does, and what does a training example cost?
ink-train probe --device cuda --random-weights --precision bfloat16

# The release's fixed PHerc0841 holdout: AP and AUC over the central 32 pixels of 1,334 patches.
ink-train eval --device cuda --checkpoint studio-softloss-20261023-ema.safetensors \
    --checkpoint-sha256 96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90 \
    --studio-root /data/studio --batch 4

# The Reader v2 label rows for the mixture: labels from the dataset's archive, CT from the
# organisers' public Zarr store. The labels are moved onto the ink (see below).
ink-train prepare-reader --labels DIR --manifest manifest.csv --out DIR

# The last stage. A run found in --out with the same settings is continued.
ink-train train --device cuda --precision bfloat16 --seed 2026102301 \
    --checkpoint studio-multiscroll-cpt-20261023-ema.safetensors \
    --checkpoint-sha256 ec1f239a9764a6f5d5ed8ec5c217db07cc6c524ededa2467adbc4afd0c0606f5 \
    --studio-root /data/studio --mixture config/mixture.json --mixture-folder LAYOUT/a/b \
    --out RUN
```

`--studio-root` is the three-scroll dataset (the folder holding
`donor-studio-resunet-scratch-20260926`). The mixture names its rows relative to the
release's folders, as `../../expanded9/prepared/<id>` and `../../reader-rows/<id>`, so
`--mixture-folder` is a folder two levels under one that holds `expanded9` and `reader-rows`
(`jobs/train.sh` builds it from links). `ink-train` refuses a `data.json` whose SHA-256 is
not the release's.

### Labels that lay beside the ink

In 66 of the 70 segments of `reader-v2-labels`, the published labels lie about 7 pixels (0.1 mm
measured along the diagonal) away from the ink they mark. The four PHerc0172 segments are right.
The cause was reported in October 2026 in
[ScrollPrize/villa issue 2243](https://github.com/ScrollPrize/villa/issues/2243). We measured the
distance on all 70 segments and corrected it only after our own runs.

- `prepare-reader` now moves the labels onto the ink, and writes the distance into each row's
  `ready.json` as `label_shift_px`.
- `train` refuses Reader rows whose labels were not moved. Rows prepared by an older version of
  this program are among them: prepare them again into a new folder.
- **To repeat the release's last stage, use the labels as published**, because the released
  weights were trained on them: `prepare-reader --label-shift none`, then
  `train --published-labels`.

We have not measured how much the moved labels change a trained model.

### The scripts of our runs

`jobs/` holds the scripts that ran on rented GPUs, as they ran: `build.sh` (a Linux build
against the CUDA LibTorch inside the public image `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel`,
Python never started), `g1.sh` (the holdout scores and the fixed-batch learning test),
`reader.sh` (the Reader rows) and `train.sh` (a run, copied to storage every three minutes
and continued if found). They expect a storage folder at `/work` (sources with a
`SHA256SUMS`, binaries, weights, `config/mixture.json`, runs) and the datasets mounted read
only at `/data/studio`, `/data/expanded9` and `/data/reader-v2`. The reproduction was
`train.sh BIN RUN parent --precision bfloat16 --seed 2026102301`. They ran before the labels were
moved: with today's program the reproduction also needs the two options above, one in `reader.sh`
and one at the end of the `train.sh` line.

## What a run needs

| GPU | Seconds a 64-example update, bfloat16 | GPU memory at a microbatch of 16 | 3,000 updates |
|---|---|---|---|
| NVIDIA H200 | 1.38 (1.41 in the real run) | 51 of 144 GiB | 1.15 h |
| RTX PRO 6000 Blackwell | 2.19 | 51 of 98 GiB | 1.83 h |
| A100 80 GB | 2.75 | 53 of 82 GiB | 2.29 h |

- The data are held in host memory: 37 GB for the three-scroll rows and 60 GB for the 116
  rows of the mixture, as loaded in the rehearsal before the run.
- A card with 24 GB or less does not fit a microbatch of 16 (about 4.5 GiB for weights,
  gradients, moments and the average, and 3.5 GiB an example in float32). On a Tesla T4
  mixed precision is float16 with a gradient scaler written in Rust (0.29 to 0.31 s an
  example, a microbatch of 2).
- An Apple GPU can train (`--device mps`; GroupNorm is then computed from its definition,
  because LibTorch 2.11 has no backward pass for its own there) at 5.5 to 6.0 s an example:
  right for tests, twelve days for 3,000 updates.
- `--read-threads 2`: a mounted dataset read with four or more readers stalled.

## What was measured

The gates were written before the runs. Details and conditions:
[../docs/results.md](../docs/results.md).

- **The evaluation reproduces the published scores.** Parent weights AP 0.77946 (published
  0.7791), released weights 0.75360 (published 0.7536), float32 on a Tesla T4; float16 moves
  AP by 0.00005.
- **The last stage is reproduced**, on the labels as published. Final EMA weights: AP 0.7535
  and AUC 0.8251 on the holdout (released: 0.7536, 0.8251), 92 minutes on an H200. Against the
  released weights on one test window of 1,216 x 1,216 pixels: r 0.9955, mean difference 0.016,
  greatest 0.249.
- **Stated departures from the reference:** random draws come from a Rust generator, so no
  run matches the reference update for update; the warp samples (x, y) and then depth where
  the reference makes one 3D call (the two differ by at most 0.0041 of a grey level on
  warped noise); an absent chunk of the public scan store is read as zeros only where no
  supervised pixel lies on it; no `torch.compile`.

## Beyond the reproduction

`--defect-bank FILE` lays the defects of traced surfaces (holes, mask edges, the mirror
beside a region boundary) on a share of the training windows; `mask-bank` builds the bank
from valid masks of your own surfaces. We fine-tuned the released weights with it once. The
result was not adopted and its weights are not published; the option is here because the
code is.
