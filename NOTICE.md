# Sources and licences

## This repository's code

MIT, see [LICENSE](LICENSE).

## The model and its training recipe

The Studio ink model, its inference code and its training stack are the work of Priyank
Aranke, published at `github.com/priyankaranke/vesuvius-studio-multiscroll-cpt` under the MIT
licence (Copyright (c) 2026 Priyank Aranke; the licence text is in
[third-party/vesuvius-studio-multiscroll-cpt.LICENSE](third-party/vesuvius-studio-multiscroll-cpt.LICENSE)).
The copy read was commit `235e3be8a06749344862c89a1e52c81d90b15e0e`.

What here is a port of that code, written in Rust from a reading of the Python (which was
never run):

- the network: `training/rust-ink-studio/src/model.rs`, `training/rust-ink-train/src/model.rs`
  and `inference/rust-ink-burn/src/model.rs`;
- tiling, blending and output: `training/rust-ink-studio/src/lib.rs`,
  `inference/rust-ink-burn/src/lib.rs`;
- the training data stores, crops and sampling streams, the augmentation, the two losses, the
  learning-rate curve and the average of weights, the holdout evaluation and the preparation
  of the Reader rows: `training/rust-ink-train/src/`. Each module names the reference
  function it follows.

`training/config/mixture.json` is that release's file, unchanged (SHA-256
`1a03d65842209f287c49d47ef8451e1423e879f93afd8299058d774f5f04d68f`).

## Weights (not in this repository)

Released by the same author under CC BY-NC 4.0, the licence of the scan data:

| File | SHA-256 | From |
|---|---|---|
| `studio-softloss-20261023-ema.safetensors` (the released model) | `96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90` | release `studio-softloss-20261023` of the repository above |
| `studio-multiscroll-cpt-20261023-ema.safetensors` (its parent, where the last stage starts) | `ec1f239a9764a6f5d5ed8ec5c217db07cc6c524ededa2467adbc4afd0c0606f5` | release `studio-multiscroll-cpt-20261023` |

## Training data (not in this repository)

| Dataset | Licence | Revision used |
|---|---|---|
| `paranke/vesuvius-814-841-9b-studio-training-data` on Hugging Face (68.1 GB; since December 2026 it asks for a free login and for its terms to be accepted) | CC BY-NC 4.0 | `ad919d288ede1c4daf92725288bb6fe29c558591` |
| `paranke/vesuvius-expanded9-training-data` on Hugging Face (30.8 GB) | CC BY-NC 4.0 | `6049be1c45ddb7f659db8cb4daad023c75e1f98f` |
| `domenicor046/reader-v2-labels` on Hugging Face (1.1 GB) | MIT | `112fe71eb71b…` (as the release pinned it) |
| CT for the Reader rows: the Vesuvius Challenge's public scan store | the scan data's own terms | |

`training/samples/fetch.sh` fetches 32 files of the first two datasets (0.3 GB) for the
tests; for the first it needs your Hugging Face token. They stay on your disk and out of Git.

All of the above derive from the scans of the Herculaneum papyri made available by the
Vesuvius Challenge (scrollprize.org), under its data terms.

## The figure

`docs/images/three-scrolls.png` shows crops of the Vesuvius Challenge's scans of PHerc0139,
PHerc0009B and PHerc0814, with the contrast adjusted, and maps the released weights draw from
them. It is CC BY-NC 4.0, not MIT.

## Libraries

Fetched by Cargo at the versions in each `Cargo.lock`: Burn, CubeCL and cubek (MIT or
Apache-2.0), `tch` and LibTorch for the trainer and the reference program, and others, each
under its own licence. The released Mac program carries their licence texts in
`THIRD-PARTY.txt`.
