//! The Reader v2 labels as rows of the other-scroll atlas
//! (`studio-multiscroll-cpt-20261023/prepare_reader.py`).
//!
//! For one segment of the label dataset: the label plane and the supervision plane become
//! `label.png` and `mask.png`; training patches are the 128 px cells whose central 96 px is at
//! least a quarter supervised, with cells of 5% ink or more entered twice; and the CT of every
//! 128 px tile under each patch's 352 px context is fetched from the organisers' public
//! surface volume, sixteen planes around the label plane, into `ct-tiles.npy`.
use crate::data::{parallel, unblosc};
use anyhow::{Context, Result, bail, ensure};
use ndarray::{Array2, Array4};
use ndarray_npy::write_npy;
use rand::{SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::BufWriter,
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};

/// The organisers' public bucket, as the manifest's keys are relative to it.
pub const OPEN_DATA: &str = "https://vesuvius-challenge-open-data.s3.amazonaws.com/";
/// `prepare_reader.prepare`'s seed for the choice of patches under a cap.
pub const PATCH_SEED: u64 = 2_026_102_304;
const TILE: usize = 128;
const PLANES: usize = 16;

/// One line of the label dataset's `manifest.csv`.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub object: String,
    pub segment: String,
    /// Depth, height and width of the surface volume and of the label volumes.
    pub canvas: [usize; 3],
    pub label_z: usize,
    pub surface_volume: String,
    pub teacher_map: String,
}

/// The scroll an object code of the manifest stands for (`prepare_reader.SCROLL`).
pub fn scroll(object: &str) -> Result<&'static str> {
    Ok(match object {
        "0139" => "PHerc0139",
        "0500P2" => "PHerc0500P2",
        "0343P" => "PHerc0343P",
        "0172" => "PHerc0172",
        "0814" => "PHerc0814",
        "0009B" => "PHerc0009B",
        other => bail!("The manifest names the unknown object {other}"),
    })
}

/// Parses `manifest.csv`. Its fields hold no commas or quotes.
pub fn manifest(text: &str) -> Result<Vec<Segment>> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .context("The manifest is empty")?
        .split(',')
        .collect();
    let column = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .with_context(|| format!("The manifest has no column {name}"))
    };
    let (object, segment, canvas, label_z, surface, teacher) = (
        column("object")?,
        column("segment")?,
        column("canvas_zyx")?,
        column("label_z")?,
        column("surface_volume_s3")?,
        column("teacher_map_s3")?,
    );
    lines
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            ensure!(
                fields.len() == header.len(),
                "A manifest line has {} fields where the header has {}",
                fields.len(),
                header.len()
            );
            let sizes: Vec<usize> = fields[canvas]
                .split('x')
                .map(|v| {
                    v.parse()
                        .context("canvas_zyx holds a size that is not a number")
                })
                .collect::<Result<_>>()?;
            ensure!(sizes.len() == 3, "canvas_zyx has {} sizes", sizes.len());
            Ok(Segment {
                object: fields[object].to_string(),
                segment: fields[segment].to_string(),
                canvas: [sizes[0], sizes[1], sizes[2]],
                label_z: fields[label_z].parse().context("label_z is not a number")?,
                surface_volume: fields[surface].trim_end_matches('/').to_string(),
                teacher_map: fields[teacher].to_string(),
            })
        })
        .collect()
}

/// Plane `z` of a label volume stored as Zarr v2 with chunks `[depth,128,128]`, the separator
/// `.`, and either no compressor or Blosc (`prepare_reader.label_plane`). A chunk that is not
/// stored is zero.
pub fn label_plane(zarr: &Path, z: usize, canvas: [usize; 3]) -> Result<Vec<u8>> {
    let level = zarr.join("0");
    let meta: Value = serde_json::from_slice(
        &fs::read(level.join(".zarray"))
            .with_context(|| format!("Cannot read {}", level.join(".zarray").display()))?,
    )?;
    let [depth, h, w] = canvas;
    ensure!(
        meta["shape"] == json!([depth, h, w])
            && meta["chunks"] == json!([depth, TILE, TILE])
            && meta["dtype"] == "|u1"
            && meta["dimension_separator"] == "."
            && meta["filters"].is_null()
            && z < depth,
        "{} is not a uint8 volume of {depth}x{h}x{w} in chunks of {depth}x128x128",
        zarr.display()
    );
    let blosc = match &meta["compressor"] {
        Value::Null => false,
        compressor if compressor["id"] == "blosc" => true,
        other => bail!("{} uses the compressor {other}", zarr.display()),
    };
    let mut plane = vec![0u8; h * w];
    let mut chunk = vec![0u8; depth * TILE * TILE];
    for entry in fs::read_dir(&level)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let index: Vec<usize> = name
            .split('.')
            .map(|v| {
                v.parse()
                    .with_context(|| format!("Unexpected chunk name {name}"))
            })
            .collect::<Result<_>>()?;
        ensure!(
            index.len() == 3 && index[0] == 0 && index[1] * TILE < h && index[2] * TILE < w,
            "Unexpected chunk {name} in {}",
            zarr.display()
        );
        let bytes = fs::read(entry.path())?;
        if blosc {
            unblosc(&bytes, &mut chunk)
                .with_context(|| format!("Chunk {name} of {}", zarr.display()))?;
        } else {
            ensure!(
                bytes.len() == chunk.len(),
                "Chunk {name} has {} bytes",
                bytes.len()
            );
            chunk.copy_from_slice(&bytes);
        }
        let (y0, x0) = (index[1] * TILE, index[2] * TILE);
        for y in y0..(y0 + TILE).min(h) {
            let source = z * TILE * TILE + (y - y0) * TILE;
            let columns = (x0 + TILE).min(w) - x0;
            plane[y * w + x0..y * w + x0 + columns]
                .copy_from_slice(&chunk[source..source + columns]);
        }
    }
    Ok(plane)
}

/// What one segment contributes: its state canvas, patches and the tiles to fetch.
pub struct Layout {
    /// 0 unknown, 1 background, 2 ink, row-major `[h,w]`.
    pub state: Vec<u8>,
    /// Top-left `(y, x)` of each supervised cell, then again of each cell with 5% ink or more.
    pub coordinates: Vec<[i64; 2]>,
    pub distinct_patches: usize,
    /// `(tile row, tile column)` of every 128 px tile under a patch's 352 px context, sorted.
    pub tiles: Vec<[usize; 2]>,
    pub supervised_pixels: usize,
    pub ink_pixels: usize,
}

/// `prepare_reader.prepare`'s choice of patches and tiles from the two label planes (ink and
/// supervised where the plane is above 127). `cap` keeps at most that many cells, chosen with a
/// generator seeded from [`PATCH_SEED`] and the segment's name; the reference's NumPy choice is
/// not reproduced, so a capped segment keeps another subset of the same size.
pub fn layout(
    ink: &[u8],
    supervised: &[u8],
    shape: [usize; 2],
    cap: Option<usize>,
    segment: &str,
) -> Result<Layout> {
    let [h, w] = shape;
    ensure!(
        ink.len() == h * w && supervised.len() == h * w,
        "Label planes do not fit the canvas"
    );
    let state: Vec<u8> = ink
        .iter()
        .zip(supervised)
        .map(|(&i, &s)| if s > 127 { 1 + u8::from(i > 127) } else { 0 })
        .collect();
    let mut cells = Vec::new();
    for y in (0..h.saturating_sub(TILE - 1)).step_by(TILE) {
        for x in (0..w.saturating_sub(TILE - 1)).step_by(TILE) {
            let (mut known, mut inked) = (0usize, 0usize);
            for row in y + 16..y + 112 {
                for value in &state[row * w + x + 16..row * w + x + 112] {
                    known += usize::from(*value > 0);
                    inked += usize::from(*value == 2);
                }
            }
            if known * 4 >= 96 * 96 {
                cells.push((y, x, inked as f64 / known.max(1) as f64));
            }
        }
    }
    if let Some(cap) = cap.filter(|&cap| cap > 0 && cells.len() > cap) {
        let digest = Sha256::digest(segment.as_bytes());
        let name = u64::from(u32::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3],
        ]));
        let rng = &mut StdRng::seed_from_u64(PATCH_SEED ^ (name << 32));
        let mut kept = rand::seq::index::sample(rng, cells.len(), cap).into_vec();
        kept.sort_unstable();
        cells = kept.into_iter().map(|i| cells[i]).collect();
    }
    let mut coordinates: Vec<[i64; 2]> = cells
        .iter()
        .map(|&(y, x, _)| [y as i64, x as i64])
        .collect();
    coordinates.extend(
        cells
            .iter()
            .filter(|cell| cell.2 >= 0.05)
            .map(|&(y, x, _)| [y as i64, x as i64]),
    );
    let mut tiles = BTreeSet::new();
    for &(y, x, _) in &cells {
        for ty in y.saturating_sub(112) / TILE..=(h - 1).min(y + 239) / TILE {
            for tx in x.saturating_sub(112) / TILE..=(w - 1).min(x + 239) / TILE {
                tiles.insert([ty, tx]);
            }
        }
    }
    Ok(Layout {
        supervised_pixels: state.iter().filter(|&&s| s > 0).count(),
        ink_pixels: state.iter().filter(|&&s| s == 2).count(),
        state,
        coordinates,
        distinct_patches: cells.len(),
        tiles: tiles.into_iter().collect(),
    })
}

/// Fetches an object by URL: its bytes, or `None` where the store answers 403 or 404.
pub type Fetch<'a> = dyn Fn(&str) -> Result<Option<Vec<u8>>> + Sync + 'a;

/// A fetcher over HTTPS with six tries, as `prepare_reader.fetch_chunk`.
pub fn https() -> Result<impl Fn(&str) -> Result<Option<Vec<u8>>> + Sync> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(120))
        .build()?;
    Ok(move |url: &str| {
        let mut last = None;
        for attempt in 0..6u64 {
            match client.get(url).send() {
                Ok(response) if matches!(response.status().as_u16(), 403 | 404) => return Ok(None),
                Ok(response) if response.status().is_success() => match response.bytes() {
                    Ok(bytes) => return Ok(Some(bytes.to_vec())),
                    Err(error) => last = Some(anyhow::Error::from(error)),
                },
                Ok(response) => last = Some(anyhow::anyhow!("{url}: HTTP {}", response.status())),
                Err(error) => last = Some(anyhow::Error::from(error)),
            }
            std::thread::sleep(std::time::Duration::from_secs(2 * (attempt + 1)));
        }
        Err(last
            .expect("six tries leave an error")
            .context(format!("Cannot fetch {url}")))
    })
}

fn write_png(path: &Path, pixels: &[u8], shape: [usize; 2]) -> Result<()> {
    let mut encoder = png::Encoder::new(
        BufWriter::new(File::create(path)?),
        shape[1] as u32,
        shape[0] as u32,
    );
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(pixels)?;
    writer.finish()?;
    Ok(())
}

/// How far (pixels, on both axes) the published labels of each object lie from the ink, from
/// the meshes of all 70 segments. Objects not named here need no shift.
pub const LABEL_SHIFTS: [(&str, usize); 5] = [
    ("0009B", 7),
    ("0139", 7),
    ("0814", 7),
    ("0343P", 7),
    ("0500P2", 8),
];

/// Refuses prepared Reader rows whose labels still lie beside the ink. A row's `ready.json`
/// says how far its labels were moved; rows prepared before that was recorded say nothing,
/// which counts as 0. Rows of other sources are not looked at.
pub fn refuse_misplaced(folders: &[PathBuf]) -> Result<()> {
    let mut misplaced = Vec::new();
    for folder in folders {
        let path = folder.join("ready.json");
        let ready: Value = serde_json::from_slice(
            &fs::read(&path).with_context(|| format!("Cannot read {}", path.display()))?,
        )?;
        let id = ready["id"].as_str().unwrap_or_default();
        let due = LABEL_SHIFTS
            .iter()
            .any(|(object, _)| id.starts_with(&format!("reader-{object}-")));
        if due && ready["label_shift_px"].as_u64().unwrap_or(0) == 0 {
            misplaced.push(id.to_string());
        }
    }
    ensure!(
        misplaced.is_empty(),
        "{} Reader rows hold labels that lie about 0.1 mm beside the ink (first: {}). Prepare them \
         again with this program's prepare-reader into a new folder, or give --published-labels to \
         train on them as they are, which is how the released weights were trained",
        misplaced.len(),
        misplaced[0]
    );
    Ok(())
}

/// `new[y][x] = old[y + shift][x + shift]`; what would come from outside the canvas is 0.
///
/// The published labels of a finer scan's map were made by a plain resize onto the native canvas,
/// while the finer mesh is a regrid about node centres. Per axis, native pixel `i` belongs to the
/// stored label at `i + 10 (1 - m/n)` (`m`, `n`: native and finer node counts).
pub fn shift_plane(old: &[u8], shape: [usize; 2], shift: usize) -> Vec<u8> {
    let [h, w] = shape;
    let mut new = vec![0u8; h * w];
    for y in 0..h.saturating_sub(shift) {
        for x in 0..w.saturating_sub(shift) {
            new[y * w + x] = old[(y + shift) * w + x + shift];
        }
    }
    new
}

const FILES: [&str; 5] = [
    "ct-tiles.npy",
    "tiles.npy",
    "coordinates.npy",
    "label.png",
    "mask.png",
];

/// Prepares one segment under `out/reader-<object>-<segment>` and returns its `ready.json`.
/// A folder that is already complete is left as it is. `fetch` is `None` to plan only: the
/// layout is computed and reported, and nothing is fetched or written. `shift` moves both label
/// planes by that many pixels towards the origin ([`shift_plane`]); 0 takes them as published.
/// A planned row's counts are taken before invalid CT is removed.
pub fn prepare(
    row: &Segment,
    labels: &Path,
    out: &Path,
    cap: Option<usize>,
    workers: usize,
    fetch: Option<&Fetch>,
    shift: usize,
) -> Result<Value> {
    let id = format!("reader-{}-{}", row.object, row.segment);
    let folder = out.join(&id);
    if let Ok(bytes) = fs::read(folder.join("ready.json")) {
        let ready: Value = serde_json::from_slice(&bytes)?;
        ensure!(
            ready["label_shift_px"].as_u64().unwrap_or(0) == shift as u64,
            "{id}: this folder was prepared with another label shift; use a new --out"
        );
        if ready["status"] == "empty"
            || (ready["status"] == "complete"
                && ready["missing_chunks"] == 0
                && FILES.iter().all(|name| folder.join(name).is_file()))
        {
            return Ok(ready);
        }
    }
    let began = Instant::now();
    let [depth, h, w] = row.canvas;
    ensure!(
        row.label_z >= 8 && row.label_z + 8 <= depth,
        "{id}: planes {} to {} do not lie in a depth of {depth}",
        row.label_z as i64 - 8,
        row.label_z + 7
    );
    let source = labels.join(&row.object).join(&row.segment);
    let mut ink = label_plane(
        &source.join(format!("{}_inklabels.zarr", row.segment)),
        row.label_z,
        row.canvas,
    )?;
    let mut supervised = label_plane(
        &source.join(format!("{}_supervision_mask.zarr", row.segment)),
        row.label_z,
        row.canvas,
    )?;
    // As published, supervision lies inside the native render's valid area: this is what an
    // absent CT chunk is checked against below.
    let published = supervised.clone();
    if shift > 0 {
        ink = shift_plane(&ink, [h, w], shift);
        supervised = shift_plane(&supervised, [h, w], shift);
    }
    let layout = layout(&ink, &supervised, [h, w], cap, &row.segment)?;
    let mut ready = json!({
        "id": id, "scroll": scroll(&row.object)?, "role": "train", "shape": [h, w],
        "samples": layout.coordinates.len(), "distinct_patches": layout.distinct_patches,
        "tiles": layout.tiles.len(),
        "source": "reader-v2-labels (domenicor046/reader-v2-labels, MIT; labels behind Reader v2 and Reader V3)",
        "segment": row.segment, "surface_volume": format!("{OPEN_DATA}{}", row.surface_volume),
        "teacher_map": format!("{OPEN_DATA}{}", row.teacher_map), "label_z": row.label_z,
        "planes": [row.label_z - 8, row.label_z + 7], "canvas_zyx": [depth, h, w],
        "supervised_pixels": layout.supervised_pixels, "ink_pixels": layout.ink_pixels,
        "prepared_by": "rust-ink-train reader_rows, after prepare_reader.py",
        "label_shift_px": shift,
    });
    let Some(fetch) = fetch else {
        ready["status"] = json!("planned");
        return Ok(ready);
    };
    fs::create_dir_all(&folder)?;
    if layout.coordinates.is_empty() {
        ready = json!({"id": id, "status": "empty", "label_shift_px": shift});
        fs::write(
            folder.join("ready.json"),
            serde_json::to_vec_pretty(&ready)?,
        )?;
        return Ok(ready);
    }
    let volume = format!("{OPEN_DATA}{}/0/", row.surface_volume);
    let meta: Value = serde_json::from_slice(
        &fetch(&format!("{volume}.zarray"))?
            .with_context(|| format!("{id}: the surface volume has no .zarray"))?,
    )?;
    ensure!(
        meta["shape"] == json!([depth, h, w])
            && meta["chunks"] == json!([depth, TILE, TILE])
            && meta["compressor"].is_null()
            && meta["dtype"] == "|u1",
        "{id}: the surface volume is not uncompressed uint8 {depth}x{h}x{w} in chunks of {depth}x128x128: {meta}"
    );
    let separator = meta["dimension_separator"]
        .as_str()
        .unwrap_or(".")
        .to_string();
    let first = row.label_z - 8;
    let mut ct = vec![0u8; layout.tiles.len() * TILE * TILE * PLANES];
    let missing = Mutex::new(Vec::new());
    parallel(
        layout
            .tiles
            .iter()
            .zip(ct.as_chunks_mut::<{ TILE * TILE * PLANES }>().0.iter_mut()),
        workers,
        |(&[ty, tx], tile)| {
            let url = format!("{volume}0{separator}{ty}{separator}{tx}");
            let Some(bytes) = fetch(&url)? else {
                missing
                    .lock()
                    .expect("no worker panics while holding it")
                    .push([ty, tx]);
                return Ok(());
            };
            ensure!(
                bytes.len() == depth * TILE * TILE,
                "{url} holds {} bytes where {} are expected",
                bytes.len(),
                depth * TILE * TILE
            );
            // The chunk is (plane, y, x); a tile is (y, x, plane).
            for plane in 0..PLANES {
                let from = &bytes[(first + plane) * TILE * TILE..(first + plane + 1) * TILE * TILE];
                for (pixel, value) in from.iter().enumerate() {
                    tile[pixel * PLANES + plane] = *value;
                }
            }
            Ok(())
        },
    )?;
    let absent = missing
        .into_inner()
        .expect("no worker panics while holding it");
    // The public store keeps no chunk that is all zeros: Zarr reads an absent chunk as its fill
    // value, 0. Such a chunk is taken as zeros only where no supervised pixel lies on it. An
    // absent chunk under labels would put made-up CT under a training target, and is refused
    // as the reference refuses every absent chunk.
    let labelled: Vec<[usize; 2]> = absent
        .iter()
        .copied()
        .filter(|&[ty, tx]| {
            (ty * TILE..((ty + 1) * TILE).min(h)).any(|y| {
                published[y * w + tx * TILE..y * w + ((tx + 1) * TILE).min(w)]
                    .iter()
                    .any(|&s| s > 127)
            })
        })
        .collect();
    ensure!(
        labelled.is_empty(),
        "{id}: {} CT chunks are unavailable under labelled pixels (first at tile {:?}); the training row is incomplete",
        labelled.len(),
        labelled[0]
    );
    ready["absent_chunks_read_as_zero"] = json!(absent.len());
    if shift > 0 {
        // A moved label may reach past the native render: no CT on the label plane, no target.
        for (&[ty, tx], tile) in layout
            .tiles
            .iter()
            .zip(ct.as_chunks::<{ TILE * TILE * PLANES }>().0)
        {
            for y in ty * TILE..((ty + 1) * TILE).min(h) {
                for x in tx * TILE..((tx + 1) * TILE).min(w) {
                    let pixel = (y - ty * TILE) * TILE + x - tx * TILE;
                    if tile[pixel * PLANES + 8] == 0 {
                        ink[y * w + x] = 0;
                        supervised[y * w + x] = 0;
                    }
                }
            }
        }
        // The layout's counts were taken before the removal; report what is written.
        let known = || ink.iter().zip(&supervised).filter(|&(_, &s)| s > 127);
        ready["supervised_pixels"] = json!(known().count());
        ready["ink_pixels"] = json!(known().filter(|&(&i, _)| i > 127).count());
    }
    let partial = folder.join("ct-tiles.partial.npy");
    write_npy(
        &partial,
        &Array4::from_shape_vec((layout.tiles.len(), TILE, TILE, PLANES), ct)?,
    )?;
    fs::rename(&partial, folder.join("ct-tiles.npy"))?;
    let pairs = |rows: Vec<[i64; 2]>| -> Result<Array2<i64>> {
        Ok(Array2::from_shape_vec(
            (rows.len(), 2),
            rows.into_iter().flatten().collect(),
        )?)
    };
    write_npy(
        folder.join("tiles.npy"),
        &pairs(
            layout
                .tiles
                .iter()
                .map(|&[ty, tx]| [(ty * TILE) as i64, (tx * TILE) as i64])
                .collect(),
        )?,
    )?;
    write_npy(folder.join("coordinates.npy"), &pairs(layout.coordinates)?)?;
    let white = |plane: &[u8]| {
        plane
            .iter()
            .map(|&v| if v > 127 { 255 } else { 0 })
            .collect::<Vec<u8>>()
    };
    write_png(&folder.join("label.png"), &white(&ink), [h, w])?;
    write_png(&folder.join("mask.png"), &white(&supervised), [h, w])?;
    ready["missing_chunks"] = json!(0);
    ready["status"] = json!("complete");
    ready["seconds"] = json!((began.elapsed().as_secs_f64() * 10.).round() / 10.);
    let tmp = folder.join("ready.json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(&ready)?)?;
    fs::rename(&tmp, folder.join("ready.json"))?;
    Ok(ready)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Atlas, CONTEXT, CONTEXT_CT, CONTEXT_STATE};

    #[test]
    fn a_shifted_plane_takes_the_pixel_further_from_the_origin() {
        let mut old = vec![0u8; 32 * 32];
        old[20 * 32 + 17] = 255;
        let new = shift_plane(&old, [32, 32], 7);
        assert_eq!(new[13 * 32 + 10], 255);
        assert_eq!(new.iter().filter(|&&v| v > 0).count(), 1);
    }

    #[test]
    fn rows_with_labels_beside_the_ink_are_refused_by_name() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/reader-shift-test")
            .join(std::process::id().to_string());
        let _ = fs::remove_dir_all(&root);
        let row = |id: &str, shift: Option<usize>| -> Result<PathBuf> {
            let folder = root.join(format!("{id}-{shift:?}"));
            fs::create_dir_all(&folder)?;
            let mut ready = json!({"id": id, "status": "complete"});
            if let Some(pixels) = shift {
                ready["label_shift_px"] = json!(pixels);
            }
            fs::write(folder.join("ready.json"), serde_json::to_vec(&ready)?)?;
            Ok(folder)
        };
        // Moved rows, an object that needs no shift, and a row of another source pass.
        let good = [
            row("reader-0139-a", Some(7))?,
            row("reader-0500P2-b", Some(8))?,
            row("reader-0172-c", None)?,
            row("repo-20241102160330", None)?,
        ];
        refuse_misplaced(&good)?;
        // A row prepared before the shift was recorded, and one prepared with a shift of 0.
        for (id, shift) in [("reader-0814-old", None), ("reader-0009B-zero", Some(0))] {
            let mut rows = good.to_vec();
            rows.push(row(id, shift)?);
            let error = refuse_misplaced(&rows).unwrap_err().to_string();
            assert!(
                error.starts_with("1 Reader rows") && error.contains(id),
                "{error}"
            );
        }
        fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn manifest_lines_parse_and_bad_ones_are_refused() -> Result<()> {
        let text = "object,segment,canvas_zyx,label_z,ink_frac_of_supervised,supervised_px,surface_volume_s3,teacher_map_s3\n\
            0139,seg-a,28x7280x6800,14,0.2,10,PHerc0139/segments/seg-a/sv.zarr/,PHerc0139/t.tif\n";
        let rows = manifest(text)?;
        assert_eq!(
            rows,
            [Segment {
                object: "0139".into(),
                segment: "seg-a".into(),
                canvas: [28, 7280, 6800],
                label_z: 14,
                surface_volume: "PHerc0139/segments/seg-a/sv.zarr".into(),
                teacher_map: "PHerc0139/t.tif".into(),
            }]
        );
        assert_eq!(scroll("0500P2")?, "PHerc0500P2");
        assert!(scroll("9999").is_err());
        assert!(manifest("object,segment\n0139,a\n").is_err());
        assert!(manifest(&text.replace("28x7280x6800", "28x7280")).is_err());
        Ok(())
    }

    #[test]
    fn layout_follows_the_supervised_quarter_the_ink_twentieth_and_the_context() -> Result<()> {
        // A 300 x 420 canvas holds cells at y 0 and 128, x 0, 128 and 256.
        let (h, w) = (300usize, 420usize);
        let mut supervised = vec![0u8; h * w];
        let mut ink = vec![0u8; h * w];
        let fill = |plane: &mut Vec<u8>, y: usize, x: usize, rows: usize, columns: usize| {
            for row in y..y + rows {
                plane[row * w + x..row * w + x + columns].fill(255);
            }
        };
        // Cell (0, 0): its core (16..112) is supervised on 24 of 96 rows: exactly a quarter.
        fill(&mut supervised, 16, 16, 24, 96);
        // Cell (0, 128): one row less than a quarter.
        fill(&mut supervised, 16, 144, 23, 96);
        // Cell (128, 256): fully supervised, ink on 5 of 96 rows (5.2%).
        fill(&mut supervised, 144, 272, 96, 96);
        fill(&mut ink, 144, 272, 5, 96);
        // Ink outside the supervised area and a value of 127 do not count.
        fill(&mut ink, 16, 16, 24, 96);
        supervised[(16 * w + 16)..(16 * w + 112)].fill(128);
        ink[(16 * w + 16)..(16 * w + 112)].fill(127);
        let got = layout(&ink, &supervised, [h, w], None, "seg")?;
        // Cell (0, 0) is all ink but for its first row (ink 127 there): far above 5%.
        assert_eq!(got.distinct_patches, 2);
        assert_eq!(got.coordinates, [[0, 0], [128, 256], [0, 0], [128, 256]]);
        assert_eq!(got.state[16 * w + 16], 1);
        assert_eq!(got.state[17 * w + 16], 2);
        assert_eq!(got.state[0], 0);
        // Context of (0, 0): rows 0..240 and columns 0..240: tiles 0 and 1 each way.
        // Context of (128, 256): rows 16..299 (canvas edge), columns 144..419: tiles 0..=2, 1..=3.
        let expected: Vec<[usize; 2]> = [[0, 0], [0, 1], [1, 0], [1, 1]]
            .into_iter()
            .chain((0..3).flat_map(|ty| (1..4).map(move |tx| [ty, tx])))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        assert_eq!(got.tiles, expected);
        // A cap keeps that many cells, the same ones each time, and their tiles only.
        let capped = layout(&ink, &supervised, [h, w], Some(1), "seg")?;
        assert_eq!(capped.distinct_patches, 1);
        assert_eq!(
            capped.coordinates,
            layout(&ink, &supervised, [h, w], Some(1), "seg")?.coordinates
        );
        assert!(capped.tiles.len() < got.tiles.len());
        Ok(())
    }

    /// The made-up CT of the fake store: a value from the tile, the plane and the pixel.
    fn ct_value(ty: usize, tx: usize, plane: usize, y: usize, x: usize) -> u8 {
        ((ty * 7 + tx * 13 + plane * 5 + y * 3 + x) % 251) as u8
    }

    #[test]
    fn a_prepared_row_opens_in_the_atlas_and_its_crops_hold_the_fetched_planes() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/reader-rows-test")
            .join(std::process::id().to_string());
        let _ = fs::remove_dir_all(&root);
        let (depth, h, w, label_z) = (20usize, 384usize, 384usize, 9usize);
        let row = Segment {
            object: "0139".into(),
            segment: "seg-test".into(),
            canvas: [depth, h, w],
            label_z,
            surface_volume: "PHerc0139/segments/seg-test/sv.zarr".into(),
            teacher_map: "PHerc0139/teacher.tif".into(),
        };
        // Label volumes: uncompressed chunks; plane `label_z` is supervised everywhere, with
        // ink in the upper half. Other planes hold a value that must not be read.
        for (name, upper_only) in [("inklabels", true), ("supervision_mask", false)] {
            let level = root
                .join("labels/0139/seg-test")
                .join(format!("seg-test_{name}.zarr/0"));
            fs::create_dir_all(&level)?;
            fs::write(
                level.join(".zarray"),
                serde_json::to_vec(&json!({"shape": [depth, h, w], "chunks": [depth, 128, 128],
                    "dtype": "|u1", "fill_value": 0, "order": "C", "filters": null,
                    "dimension_separator": ".", "compressor": null, "zarr_format": 2}))?,
            )?;
            for cy in 0..3 {
                for cx in 0..3 {
                    let mut chunk = vec![77u8; depth * 128 * 128];
                    // The lower right chunk is unsupervised, and the fake store does not hold its CT.
                    let unsupervised = !upper_only && (cy, cx) == (2, 2);
                    let value = if (upper_only && cy > 0) || unsupervised {
                        0
                    } else {
                        255
                    };
                    chunk[label_z * 128 * 128..(label_z + 1) * 128 * 128].fill(value);
                    fs::write(level.join(format!("0.{cy}.{cx}")), chunk)?;
                }
            }
        }
        let fetched = Mutex::new(0usize);
        let store = |url: &str| -> Result<Option<Vec<u8>>> {
            let name = url.rsplit('/').next().expect("a URL has a last part");
            if name == ".zarray" {
                return Ok(Some(serde_json::to_vec(&json!({"shape": [depth, h, w],
                    "chunks": [depth, 128, 128], "dtype": "|u1", "compressor": null,
                    "dimension_separator": "/"}))?));
            }
            // With the separator "/" a chunk's URL ends in 0/<ty>/<tx>.
            let parts: Vec<&str> = url.rsplit('/').take(3).collect();
            let (tx, ty): (usize, usize) = (parts[0].parse()?, parts[1].parse()?);
            ensure!(parts[2] == "0", "Unexpected chunk URL {url}");
            if (ty, tx) == (2, 2) {
                return Ok(None);
            }
            *fetched.lock().expect("test") += 1;
            let mut chunk = vec![0u8; depth * 128 * 128];
            for plane in 0..depth {
                for y in 0..128 {
                    for x in 0..128 {
                        chunk[(plane * 128 + y) * 128 + x] = ct_value(ty, tx, plane, y, x);
                    }
                }
            }
            Ok(Some(chunk))
        };

        let planned = prepare(
            &row,
            &root.join("labels"),
            &root.join("rows"),
            None,
            4,
            None,
            0,
        )?;
        assert_eq!(planned["status"], "planned");
        assert_eq!(
            planned["samples"], 11,
            "eight supervised cells, the three of the upper row twice"
        );
        assert_eq!(planned["tiles"], 9);
        assert!(!root.join("rows").exists(), "a plan writes nothing");

        let ready = prepare(
            &row,
            &root.join("labels"),
            &root.join("rows"),
            None,
            4,
            Some(&store),
            0,
        )?;
        assert_eq!(ready["status"], "complete");
        assert_eq!(ready["planes"], json!([1, 16]));
        assert_eq!(ready["absent_chunks_read_as_zero"], 1);
        assert_eq!(*fetched.lock().expect("test"), 8);
        // A second call finds the row complete and fetches nothing.
        prepare(
            &row,
            &root.join("labels"),
            &root.join("rows"),
            None,
            4,
            Some(&store),
            0,
        )?;
        assert_eq!(*fetched.lock().expect("test"), 8);

        let atlas = Atlas::open(&[root.join("rows/reader-0139-seg-test")], 2)?;
        let rows = atlas.rows();
        assert_eq!(
            (rows[0].scroll.as_str(), rows[0].shape),
            ("PHerc0139", [h, w])
        );
        assert_eq!(rows[0].coordinates().len(), 11);
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);
        // The context whose top-left is canvas (100, 60).
        atlas.crop(0, 100, 60, CONTEXT, &mut ct, &mut state)?;
        for (cy, cx) in [(0usize, 0usize), (27, 68), (28, 67), (200, 223), (223, 5)] {
            let (y, x) = (100 + cy, 60 + cx);
            // The lower right chunk: absent from the store and unsupervised, so zeros.
            let absent = y >= 256 && x >= 256;
            for plane in [0usize, 7, 15] {
                let expected = if absent {
                    0
                } else {
                    ct_value(y / 128, x / 128, label_z - 8 + plane, y % 128, x % 128)
                };
                assert_eq!(
                    ct[(cy * CONTEXT + cx) * 16 + plane],
                    expected,
                    "canvas ({y}, {x}), plane {plane}"
                );
            }
            let expected = if absent {
                0
            } else if y < 128 {
                2
            } else {
                1
            };
            assert_eq!(state[cy * CONTEXT + cx], expected);
        }

        // A chunk the store lacks makes the row incomplete, by name.
        let lacking = |url: &str| -> Result<Option<Vec<u8>>> {
            if url.ends_with("0/1/1") {
                Ok(None)
            } else {
                store(url)
            }
        };
        let error = prepare(
            &row,
            &root.join("labels"),
            &root.join("rows-lacking"),
            None,
            4,
            Some(&lacking),
            0,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("1 CT chunks are unavailable under labelled pixels"),
            "{error}"
        );
        fs::remove_dir_all(&root)?;
        Ok(())
    }
}
