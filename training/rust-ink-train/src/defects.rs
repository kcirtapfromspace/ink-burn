//! An optional step beyond the reproduction (`--defect-bank`): the defects of our own
//! surfaces, laid on a training window after augmentation.
//!
//! Where one of our pieces has no surface (beyond its border, or in a hole) the renderer writes
//! zeros into every plane; and beside a region boundary `ink-studio` gives the model the mirror
//! image of the stack's edge. A window gets at most one of the two:
//!
//! - **mask:** a 128 px crop of a real piece's valid mask (from a bank built by [`Bank::build`]),
//!   turned and flipped at random; the CT is zero and the label unknown where the crop has no
//!   surface;
//! - **edge:** a straight edge along a row or a column; beyond it the CT is the mirror image of
//!   what lies before it, and the label is unknown.
//!
//! The label stays as it was on every pixel that keeps its CT, so the model is asked for the
//! same ink on a valid pixel whether or not its neighbours are there. It is never asked to draw
//! ink where there is no CT.
use anyhow::{Context, Result, ensure};
use ndarray::{Array2, Array3};
use ndarray_npy::{read_npy, write_npy};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::Path;
use tch::{Kind, Tensor};

pub const WINDOW: usize = 128;
const PIXELS: usize = WINDOW * WINDOW;

/// Crops of real valid masks: 1 where the piece has surface, 0 where it has none.
pub struct Bank {
    crops: Vec<u8>,
}

/// Where one crop of a bank came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Origin {
    pub mask: usize,
    pub y: usize,
    pub x: usize,
    pub valid_share: f64,
}

impl Bank {
    pub fn len(&self) -> usize {
        self.crops.len() / PIXELS
    }

    pub fn is_empty(&self) -> bool {
        self.crops.is_empty()
    }

    /// Crop `index`, row-major.
    pub fn crop(&self, index: usize) -> &[u8] {
        &self.crops[index * PIXELS..(index + 1) * PIXELS]
    }

    /// Reads a bank written by [`Bank::write`]: uint8 `[n,128,128]` holding 0 and 1 only.
    pub fn read(path: &Path) -> Result<Self> {
        let array: Array3<u8> =
            read_npy(path).with_context(|| format!("Cannot read {}", path.display()))?;
        ensure!(
            array.dim().1 == WINDOW && array.dim().2 == WINDOW && array.dim().0 > 0,
            "{} is not a bank of 128 px crops",
            path.display()
        );
        let crops: Vec<u8> = array.iter().copied().collect();
        ensure!(
            crops.iter().all(|&v| v <= 1),
            "{} holds values other than 0 and 1",
            path.display()
        );
        Ok(Self { crops })
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let array = Array3::from_shape_vec((self.len(), WINDOW, WINDOW), self.crops.clone())?;
        write_npy(path, &array)?;
        Ok(())
    }

    /// Draws up to `per_mask` crops from each valid mask (any value above 0 is surface), at
    /// uniform positions, keeping those whose share of surface lies within `shares`: enough
    /// missing to be a defect, enough left to learn from. A mask smaller than a window, or one
    /// that yields nothing in `50 * per_mask` tries, contributes nothing.
    pub fn build(
        masks: &[Array2<u8>],
        per_mask: usize,
        shares: (f64, f64),
        seed: u64,
    ) -> Result<(Self, Vec<Origin>)> {
        ensure!(
            0. <= shares.0 && shares.0 < shares.1 && shares.1 <= 1.,
            "The shares of surface must be ordered within 0 and 1"
        );
        let rng = &mut StdRng::seed_from_u64(seed);
        let (mut crops, mut origins) = (Vec::new(), Vec::new());
        for (index, mask) in masks.iter().enumerate() {
            let (h, w) = mask.dim();
            if h < WINDOW || w < WINDOW {
                continue;
            }
            let mut kept = 0;
            for _ in 0..50 * per_mask {
                if kept == per_mask {
                    break;
                }
                let (y, x) = (rng.gen_range(0..=h - WINDOW), rng.gen_range(0..=w - WINDOW));
                let crop: Vec<u8> = (y..y + WINDOW)
                    .flat_map(|row| (x..x + WINDOW).map(move |column| (row, column)))
                    .map(|at| u8::from(mask[at] > 0))
                    .collect();
                let share = crop.iter().map(|&v| f64::from(v)).sum::<f64>() / PIXELS as f64;
                if shares.0 <= share && share <= shares.1 {
                    crops.extend(crop);
                    origins.push(Origin {
                        mask: index,
                        y,
                        x,
                        valid_share: share,
                    });
                    kept += 1;
                }
            }
        }
        ensure!(
            !crops.is_empty(),
            "No mask yielded a crop within the shares asked for"
        );
        Ok((Self { crops }, origins))
    }
}

/// How often a window gets each defect; the rest get none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Defects {
    pub mask_share: f64,
    pub edge_share: f64,
}

/// What one call laid on a batch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Applied {
    pub masked: usize,
    pub edged: usize,
}

/// A straight edge in a window: positions beyond `at` along `rows` (or columns) are outside.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Edge {
    rows: bool,
    at: usize,
    /// The outside is the side of higher positions.
    high: bool,
}
impl Edge {
    fn outside(self, position: usize) -> bool {
        if self.high {
            position > self.at
        } else {
            position < self.at
        }
    }
    /// The position whose CT stands at `position`: itself inside, its mirror image outside.
    fn source(self, position: usize) -> usize {
        if self.outside(position) {
            (2 * self.at).saturating_sub(position).min(WINDOW - 1)
        } else {
            position
        }
    }
}

/// A bank crop turned by quarter turns and flipped, row-major.
fn turned(crop: &[u8], turns: u8, flip: bool) -> Vec<u8> {
    let mut out = vec![0u8; PIXELS];
    for y in 0..WINDOW {
        for x in 0..WINDOW {
            let (mut sy, mut sx) = (y, x);
            for _ in 0..turns {
                (sy, sx) = (sx, WINDOW - 1 - sy);
            }
            if flip {
                sx = WINDOW - 1 - sx;
            }
            out[y * WINDOW + x] = crop[sy * WINDOW + sx];
        }
    }
    out
}

/// Lays defects on augmented windows: `x` is `[n,1,16,128,128]`, `state` `[n,1,128,128]`
/// holding 0, 1 and 2. Returns both with the defects applied, and how many windows got each.
pub fn apply(
    x: &Tensor,
    state: &Tensor,
    bank: &Bank,
    defects: Defects,
    rng: &mut StdRng,
) -> Result<(Tensor, Tensor, Applied)> {
    let size = x.size();
    ensure!(
        size.len() == 5
            && size[3] == WINDOW as i64
            && size[4] == WINDOW as i64
            && state.size() == [size[0], 1, WINDOW as i64, WINDOW as i64],
        "Expected windows of 128 px and their states"
    );
    ensure!(
        defects.mask_share >= 0.
            && defects.edge_share >= 0.
            && defects.mask_share + defects.edge_share <= 1.,
        "The shares of defects must be 0 or more and sum to 1 or less"
    );
    let n = size[0] as usize;
    let mut keep = vec![1f32; n * PIXELS];
    let mut edges: Vec<(usize, Edge)> = Vec::new();
    let mut applied = Applied::default();
    for example in 0..n {
        let draw: f64 = rng.r#gen();
        let pixels = &mut keep[example * PIXELS..(example + 1) * PIXELS];
        if draw < defects.mask_share {
            let crop = turned(
                bank.crop(rng.gen_range(0..bank.len())),
                rng.gen_range(0..4),
                rng.r#gen(),
            );
            for (kept, &valid) in pixels.iter_mut().zip(&crop) {
                *kept = f32::from(valid);
            }
            applied.masked += 1;
        } else if draw < defects.mask_share + defects.edge_share {
            // The edge crosses the supervised core, never its very border.
            let edge = Edge {
                rows: rng.r#gen(),
                at: rng.gen_range(24..104),
                high: rng.r#gen(),
            };
            for y in 0..WINDOW {
                for x in 0..WINDOW {
                    if edge.outside(if edge.rows { y } else { x }) {
                        pixels[y * WINDOW + x] = 0.;
                    }
                }
            }
            edges.push((example, edge));
            applied.edged += 1;
        }
    }
    let device = x.device();
    let keep = Tensor::f_from_slice(&keep)?
        .f_view([n as i64, 1, WINDOW as i64, WINDOW as i64])?
        .f_to_device(device)?;
    // Masked windows lose their CT where there is no surface. Edge windows keep CT everywhere:
    // beyond the edge it is the mirror image, written below.
    let mut ct_keep = keep.shallow_clone();
    let mut out = x.shallow_clone();
    if !edges.is_empty() {
        let mut parts: Vec<Tensor> = (0..n as i64).map(|i| x.narrow(0, i, 1)).collect();
        let ones = Tensor::f_ones([1, 1, WINDOW as i64, WINDOW as i64], (Kind::Float, device))?;
        let mut keeps: Vec<Tensor> = (0..n as i64).map(|i| keep.narrow(0, i, 1)).collect();
        for &(example, edge) in &edges {
            let index: Vec<i64> = (0..WINDOW).map(|p| edge.source(p) as i64).collect();
            let index = Tensor::f_from_slice(&index)?.f_to_device(device)?;
            parts[example] =
                parts[example].f_index_select(if edge.rows { 3 } else { 4 }, &index)?;
            keeps[example] = ones.shallow_clone();
        }
        out = Tensor::f_cat(&parts, 0)?;
        ct_keep = Tensor::f_cat(&keeps, 0)?;
    }
    let out = out.f_mul(&ct_keep.f_unsqueeze(2)?)?;
    let state = state.f_mul(&keep)?;
    Ok((out, state, applied))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;

    fn windows(n: i64) -> (Tensor, Tensor) {
        // Every voxel holds a value of its own, never zero; states cycle through 1 and 2.
        let x = Tensor::arange(n * 16 * 128 * 128, (Kind::Float, Device::Cpu))
            .view([n, 1, 16, 128, 128])
            + 1.;
        let state = Tensor::arange(n * 128 * 128, (Kind::Float, Device::Cpu))
            .view([n, 1, 128, 128])
            .remainder(2)
            + 1.;
        (x, state)
    }
    fn at(t: &Tensor, index: &[i64]) -> f64 {
        t.double_value(index)
    }

    #[test]
    fn a_bank_keeps_crops_within_the_shares_and_round_trips() -> Result<()> {
        // Surface on the left 300 columns of a 400 x 500 mask, with one hole.
        let mut mask = Array2::<u8>::zeros((400, 500));
        for y in 0..400 {
            for x in 0..300 {
                mask[(y, x)] = 255;
            }
        }
        for y in 100..120 {
            for x in 100..130 {
                mask[(y, x)] = 0;
            }
        }
        let small = Array2::<u8>::ones((100, 500));
        let (bank, origins) = Bank::build(&[small, mask.clone()], 40, (0.3, 0.97), 7)?;
        assert_eq!(bank.len(), 40);
        assert!(
            origins.iter().all(|o| o.mask == 1),
            "the small mask yields nothing"
        );
        for (k, origin) in origins.iter().enumerate() {
            assert!((0.3..=0.97).contains(&origin.valid_share));
            let crop = bank.crop(k);
            assert!(crop.iter().all(|&v| v <= 1));
            for (dy, dx) in [(0usize, 0usize), (5, 100), (127, 127), (64, 3)] {
                assert_eq!(
                    crop[dy * WINDOW + dx],
                    u8::from(mask[(origin.y + dy, origin.x + dx)] > 0)
                );
            }
        }
        assert_eq!(
            Bank::build(&[mask.clone()], 40, (0.3, 0.97), 7)?.1[0],
            Origin {
                mask: 0,
                ..origins[0].clone()
            }
        );
        let all_surface = Array2::<u8>::ones((300, 300));
        assert!(Bank::build(&[all_surface], 5, (0.3, 0.97), 1).is_err());

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/defects-test");
        std::fs::create_dir_all(&root)?;
        let path = root.join(format!("{}.npy", std::process::id()));
        bank.write(&path)?;
        let again = Bank::read(&path)?;
        assert_eq!(again.len(), 40);
        assert_eq!(again.crop(17), bank.crop(17));
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn a_turned_crop_is_the_quarter_turns_then_the_flip() {
        let mut crop = vec![0u8; PIXELS];
        crop[3 * WINDOW + 10] = 1;
        let find = |t: &[u8]| {
            let k = t.iter().position(|&v| v == 1).expect("one pixel is set");
            (k / WINDOW, k % WINDOW)
        };
        assert_eq!(find(&turned(&crop, 0, false)), (3, 10));
        assert_eq!(find(&turned(&crop, 0, true)), (3, 117));
        // A quarter turn moves (3, 10) to (117, 3); four bring it back.
        assert_eq!(find(&turned(&crop, 1, false)), (117, 3));
        assert_eq!(find(&turned(&crop, 2, false)), (124, 117));
        let mut four = crop.clone();
        for _ in 0..4 {
            four = turned(&four, 1, false);
        }
        assert_eq!(four, crop);
    }

    #[test]
    fn a_mask_zeroes_ct_and_label_where_there_is_no_surface_and_nothing_else() -> Result<()> {
        // A bank of one crop: surface on the upper half only. Turns and flips keep it a half.
        let mut crop = vec![1u8; PIXELS];
        crop[PIXELS / 2..].fill(0);
        let bank = Bank { crops: crop };
        let (x, state) = windows(6);
        let defects = Defects {
            mask_share: 1.,
            edge_share: 0.,
        };
        let (out, out_state, applied) =
            apply(&x, &state, &bank, defects, &mut StdRng::seed_from_u64(3))?;
        assert_eq!(
            applied,
            Applied {
                masked: 6,
                edged: 0
            }
        );
        for example in 0..6 {
            let zeros = f64::try_from(
                out_state
                    .get(example)
                    .eq(0)
                    .to_kind(Kind::Float)
                    .sum(Kind::Float),
            )?;
            assert_eq!(
                zeros,
                (PIXELS / 2) as f64,
                "half of every window is without surface"
            );
            for (y, x_at) in [(0i64, 0i64), (5, 100), (64, 64), (127, 127), (100, 3)] {
                let kept = at(&out_state, &[example, 0, y, x_at]) != 0.;
                for plane in [0i64, 15] {
                    let (got, was) = (
                        at(&out, &[example, 0, plane, y, x_at]),
                        at(&x, &[example, 0, plane, y, x_at]),
                    );
                    assert_eq!(got, if kept { was } else { 0. });
                }
                if kept {
                    assert_eq!(
                        at(&out_state, &[example, 0, y, x_at]),
                        at(&state, &[example, 0, y, x_at])
                    );
                }
            }
        }
        // No defect asked for: nothing changes.
        let none = Defects {
            mask_share: 0.,
            edge_share: 0.,
        };
        let (same, same_state, applied) =
            apply(&x, &state, &bank, none, &mut StdRng::seed_from_u64(3))?;
        assert_eq!(applied, Applied::default());
        assert_eq!(f64::try_from((&same - &x).abs().max())?, 0.);
        assert_eq!(f64::try_from((&same_state - &state).abs().max())?, 0.);
        Ok(())
    }

    #[test]
    fn an_edge_mirrors_the_ct_beyond_it_and_makes_the_label_unknown_there() -> Result<()> {
        let bank = Bank {
            crops: vec![1u8; PIXELS],
        };
        let (x, state) = windows(40);
        let defects = Defects {
            mask_share: 0.,
            edge_share: 1.,
        };
        let (out, out_state, applied) =
            apply(&x, &state, &bank, defects, &mut StdRng::seed_from_u64(11))?;
        assert_eq!(
            applied,
            Applied {
                masked: 0,
                edged: 40
            }
        );
        let (mut along_rows, mut along_columns) = (0, 0);
        for example in 0..40 {
            // Find the edge from the state: the unknown pixels form a band of whole rows or columns.
            let unknown = |y: i64, x_at: i64| at(&out_state, &[example, 0, y, x_at]) == 0.;
            let rows = unknown(0, 64) != unknown(127, 64);
            if rows {
                along_rows += 1
            } else {
                along_columns += 1
            }
            let line = |p: i64| if rows { unknown(p, 64) } else { unknown(64, p) };
            let outside: Vec<i64> = (0..128).filter(|&p| line(p)).collect();
            assert!(!outside.is_empty() && outside.len() < 128);
            let high = outside[0] != 0;
            let edge = if high {
                outside[0] - 1
            } else {
                outside[outside.len() - 1] + 1
            };
            assert!((24..104).contains(&edge), "edge at {edge}");
            for p in [0i64, 10, edge - 1, edge, edge + 1, 100, 127] {
                let is_outside = if high { p > edge } else { p < edge };
                let source = if is_outside {
                    (2 * edge - p).clamp(0, 127)
                } else {
                    p
                };
                for other in [0i64, 77] {
                    let (index, from) = if rows {
                        ([example, 0, 9, p, other], [example, 0, 9, source, other])
                    } else {
                        ([example, 0, 9, other, p], [example, 0, 9, other, source])
                    };
                    assert_eq!(
                        at(&out, &index),
                        at(&x, &from),
                        "CT at {p} comes from {source}"
                    );
                    let label = if rows {
                        [example, 0, p, other]
                    } else {
                        [example, 0, other, p]
                    };
                    assert_eq!(
                        at(&out_state, &label),
                        if is_outside { 0. } else { at(&state, &label) }
                    );
                }
            }
        }
        assert!(
            along_rows > 5 && along_columns > 5,
            "{along_rows} rows, {along_columns} columns"
        );
        Ok(())
    }

    #[test]
    fn shares_are_followed_and_the_same_seed_repeats() -> Result<()> {
        let mut crop = vec![1u8; PIXELS];
        crop[..PIXELS / 4].fill(0);
        let bank = Bank { crops: crop };
        let (x, state) = windows(4);
        let defects = Defects {
            mask_share: 0.5,
            edge_share: 0.15,
        };
        let (mut masked, mut edged) = (0, 0);
        let rng = &mut StdRng::seed_from_u64(5);
        for _ in 0..250 {
            let (_, _, applied) = apply(&x, &state, &bank, defects, rng)?;
            masked += applied.masked;
            edged += applied.edged;
        }
        let n = 1000f64;
        assert!(
            (masked as f64 - 0.5 * n).abs() < 4. * (n * 0.25f64).sqrt(),
            "{masked} masked"
        );
        assert!(
            (edged as f64 - 0.15 * n).abs() < 4. * (n * 0.15 * 0.85f64).sqrt(),
            "{edged} edged"
        );
        let once = apply(&x, &state, &bank, defects, &mut StdRng::seed_from_u64(9))?;
        let twice = apply(&x, &state, &bank, defects, &mut StdRng::seed_from_u64(9))?;
        assert_eq!(f64::try_from((&once.0 - &twice.0).abs().max())?, 0.);
        assert_eq!(once.2, twice.2);
        assert!(
            apply(
                &x,
                &state,
                &bank,
                Defects {
                    mask_share: 0.9,
                    edge_share: 0.2
                },
                rng
            )
            .is_err()
        );
        Ok(())
    }
}
