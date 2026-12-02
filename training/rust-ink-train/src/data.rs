//! The data side of training: the Studio tile store,
//! the other-scroll atlas, their crops, the sampling streams and the mixture.
//!
//! It follows the release's `sparse_data.py` (`GpuData`), `studio_env.py` (`localize`),
//! `multiscroll_data.py` (`categorical`, `HostAtlas`, `GroupStream`), `reproduction.py`
//! (`validate_rows`) and `train_softloss.py` (`studio_epoch`, `StudioStream`, `hash_seed`, the
//! group table of `main`). Everything is held in host memory; nothing here uses `tch`.
//!
//! A crop is CT `[width, width, 16]` in row-major order (y, x, plane) and a categorical state
//! `[width, width]`: 0 unknown, 1 background, 2 ink.
//!
//! Deliberate differences from the reference:
//! - Random draws come from `StdRng`. Each stream has the reference's structure and not its
//!   numbers (plan.md, "Deliberate differences").
//! - Both stores keep the state as tiles beside the CT tiles, as `GpuData` does; `HostAtlas`
//!   keeps each row's whole canvas. A crop reads the state only where it reads CT, and CT exists
//!   only in prepared tiles, so every crop that succeeds holds the same bytes.
//! - Tile positions that are off the tile grid, outside the canvas or used twice, and label
//!   values above 2, are refused when a row is opened. The reference does not look.
use anyhow::{Context, Result, anyhow, bail, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    ops::Range,
    path::{Component, Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

/// Depth planes of every CT tile and crop.
pub const PLANES: usize = 16;
/// Side of a training crop: the model's window with the margin the augmentation consumes.
pub const CONTEXT: usize = 224;
/// Side of the model's window, of a labelled patch and of a validation crop.
pub const WINDOW: usize = 128;
/// A training crop starts `MARGIN` before its patch, plus an offset of 0 to `MAX_OFFSET`.
pub const MARGIN: i64 = 112;
/// Greatest offset of a training crop on each axis (`sparse_data.parameters`: 0..=128).
pub const MAX_OFFSET: i64 = 128;
/// Side of a CT tile of the Studio store.
pub const STUDIO_TILE: usize = 512;
/// Side of a CT tile of the atlas.
pub const ATLAS_TILE: usize = 128;
/// CT bytes of one training crop.
pub const CONTEXT_CT: usize = CONTEXT * CONTEXT * PLANES;
/// State bytes of one training crop.
pub const CONTEXT_STATE: usize = CONTEXT * CONTEXT;
/// `train_softloss.STUDIO_SCROLLS`: the replay scrolls, in the order an epoch concatenates them.
pub const STUDIO_SCROLLS: [&str; 3] = ["PHerc0814", "PHerc0841", "PHerc0009B"];
/// `train_softloss.studio_epoch`: the seed of epoch 0; epoch `e` adds `e`.
pub const STUDIO_EPOCH_SEED: u64 = 2_026_091_201;
/// `studio_env.FOLDERS`: the top-level folders of the release's layout.
pub const RELEASE_FOLDERS: [&str; 7] = [
    "donor-studio-resunet-scratch-20260926",
    "donor-spirals-20260921",
    "donor-continued-training-20260910",
    "donor-original-recipe-20260910",
    "donor-resunet-scratch-20260912",
    "donor-labels-20260906",
    "pherc1447-architecture-study-20260906",
];
const ATLAS_TILE_CT: usize = ATLAS_TILE * ATLAS_TILE * PLANES;
const ATLAS_TILE_STATE: usize = ATLAS_TILE * ATLAS_TILE;
/// Grid value of a tile position that was not prepared.
const MISSING: u32 = u32::MAX;

/// `multiscroll_data.categorical` for one pixel: 0 unknown (mask 0, or a label strictly between
/// 64 and 128), 1 background (label 64 or under), 2 ink (label 128 or over).
pub fn categorical(label: u8, mask: u8) -> u8 {
    if mask == 0 {
        0
    } else if label <= 64 {
        1
    } else if label >= 128 {
        2
    } else {
        0
    }
}

/// `studio_env.localize`: maps a path recorded on the original training host onto `root`, the
/// folder that holds the release's layout. The first component that names a release folder
/// decides where the path lands; a path that names none is returned unchanged.
pub fn localize(root: &Path, recorded: &str) -> PathBuf {
    let parts: Vec<Component> = Path::new(recorded).components().collect();
    let known = |part: &Component| matches!(part, Component::Normal(name) if RELEASE_FOLDERS.iter().any(|folder| name.to_str() == Some(folder)));
    match parts.iter().position(known) {
        Some(first) => root.join(parts[first..].iter().collect::<PathBuf>()),
        None => PathBuf::from(recorded),
    }
}

/// `train_softloss.hash_seed`: the first four bytes, little endian, of the SHA-256 of
/// `"2026102301:" + name`. Seeds a group's stream.
pub fn hash_seed(name: &str) -> u64 {
    let digest = Sha256::digest(format!("2026102301:{name}"));
    u64::from(u32::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3],
    ]))
}

/// The inner codec a Blosc chunk names in its header (byte 2, bits 5 to 7).
pub fn blosc_codec(chunk: &[u8]) -> Result<&'static str> {
    ensure!(
        chunk.len() >= 16,
        "A Blosc chunk starts with 16 header bytes, this one has {}",
        chunk.len()
    );
    Ok(match chunk[2] >> 5 {
        0 => "blosclz",
        1 => "lz4",
        2 => "snappy",
        3 => "zlib",
        4 => "zstd",
        other => bail!("A Blosc header names the unknown codec {other}"),
    })
}

/// Decodes one Blosc chunk into `out`. The chunk's header must declare exactly `out.len()` bytes.
pub(crate) fn unblosc(chunk: &[u8], out: &mut [u8]) -> Result<()> {
    let mut declared = 0usize;
    // SAFETY: the pointer and length describe `chunk`, which the call only reads.
    let valid = unsafe {
        blosc_src::blosc_cbuffer_validate(chunk.as_ptr().cast(), chunk.len(), &mut declared)
    };
    ensure!(valid == 0, "{} bytes are not a Blosc chunk", chunk.len());
    ensure!(
        declared == out.len(),
        "The Blosc header declares {declared} bytes where {} are expected",
        out.len()
    );
    // SAFETY: the chunk passed validation, and `out` holds the `declared` bytes the call writes.
    let written = unsafe {
        blosc_src::blosc_decompress_ctx(
            chunk.as_ptr().cast(),
            out.as_mut_ptr().cast(),
            out.len(),
            1,
        )
    };
    ensure!(
        usize::try_from(written) == Ok(declared),
        "Blosc ({}) returned {written} for a chunk that declares {declared} bytes",
        blosc_codec(chunk)?
    );
    Ok(())
}

fn read_json(path: &Path) -> Result<Value> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("Cannot read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("{} is not JSON", path.display()))
}

fn string_of<'a>(value: &'a Value, key: &str, of: &str) -> Result<&'a str> {
    value[key]
        .as_str()
        .with_context(|| format!("{of} has no text under {key}"))
}

fn count_of(value: &Value, key: &str, of: &str) -> Result<usize> {
    let count = value[key]
        .as_u64()
        .with_context(|| format!("{of} has no count under {key}"))?;
    Ok(usize::try_from(count)?)
}

fn shape_of(value: &Value, of: &str) -> Result<[usize; 2]> {
    let sides: Vec<usize> = value["shape"]
        .as_array()
        .with_context(|| format!("{of} has no shape"))?
        .iter()
        .filter_map(|side| side.as_u64().and_then(|side| usize::try_from(side).ok()))
        .collect();
    <[usize; 2]>::try_from(sides).map_err(|_| anyhow!("{of} has no shape of two sides"))
}

/// Python's truth of a JSON value, as `validate_rows` reads `missing_chunks`.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() != Some(0.),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// Removes `.` and `name/..` from a path without asking the file system.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir) => {}
                _ => out.push(".."),
            },
            other => out.push(other),
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Element {
    U1,
    I1,
    U2,
    I2,
    U4,
    I4,
    U8,
    I8,
}
impl Element {
    fn size(self) -> usize {
        match self {
            Self::U1 | Self::I1 => 1,
            Self::U2 | Self::I2 => 2,
            Self::U4 | Self::I4 => 4,
            Self::U8 | Self::I8 => 8,
        }
    }
}

/// An open `.npy` file of little-endian integers in C order. The release's files hold uint8
/// tiles and labels, int32 positions, int64 entry maps and uint64 offsets, so the element type
/// is read from the header and not fixed by the caller.
struct Npy {
    file: File,
    path: PathBuf,
    element: Element,
    shape: Vec<usize>,
    start: u64,
}
impl Npy {
    fn open(path: &Path) -> Result<Self> {
        let shown = path.display();
        let mut file = File::open(path).with_context(|| format!("Cannot open {shown}"))?;
        let mut head = [0u8; 10];
        file.read_exact(&mut head)
            .with_context(|| format!("{shown} is shorter than an npy header"))?;
        ensure!(&head[..6] == b"\x93NUMPY", "{shown} is not an npy file");
        let (length, mut start) = match head[6] {
            1 => (usize::from(u16::from_le_bytes([head[8], head[9]])), 10),
            2 | 3 => {
                let mut more = [0u8; 2];
                file.read_exact(&mut more)?;
                let length = u32::from_le_bytes([head[8], head[9], more[0], more[1]]);
                (usize::try_from(length)?, 12)
            }
            version => bail!("{shown} has the npy version {version}"),
        };
        let mut header = vec![0u8; length];
        file.read_exact(&mut header)
            .with_context(|| format!("{shown} is shorter than its npy header"))?;
        start += length;
        let header = String::from_utf8_lossy(&header);
        let field = |key: &str| {
            let at = header
                .find(&format!("'{key}':"))
                .with_context(|| format!("{shown} has no {key} in its header"))?;
            Ok::<&str, anyhow::Error>(header[at + key.len() + 3..].trim_start())
        };
        let descr = field("descr")?
            .strip_prefix('\'')
            .and_then(|rest| rest.split('\'').next())
            .with_context(|| format!("{shown} has a structured element type"))?;
        let element = match descr {
            "|u1" => Element::U1,
            "|i1" => Element::I1,
            "<u2" => Element::U2,
            "<i2" => Element::I2,
            "<u4" => Element::U4,
            "<i4" => Element::I4,
            "<u8" => Element::U8,
            "<i8" => Element::I8,
            other => bail!("{shown} holds {other}, not little-endian integers"),
        };
        ensure!(
            field("fortran_order")?.starts_with("False"),
            "{shown} is in Fortran order"
        );
        let shape = field("shape")?
            .strip_prefix('(')
            .and_then(|rest| rest.split(')').next())
            .with_context(|| format!("{shown} has no shape in its header"))?
            .split(',')
            .map(str::trim)
            .filter(|side| !side.is_empty())
            .map(|side| {
                side.parse::<usize>()
                    .with_context(|| format!("{shown} has the side {side}"))
            })
            .collect::<Result<Vec<usize>>>()?;
        let bytes = shape
            .iter()
            .try_fold(element.size(), |total, side| total.checked_mul(*side))
            .with_context(|| format!("{shown} declares more elements than can be counted"))?;
        let (found, declared) = (file.metadata()?.len(), (start + bytes) as u64);
        ensure!(
            found == declared,
            "{shown} has {found} bytes where its header declares {declared}"
        );
        Ok(Self {
            file,
            path: path.to_path_buf(),
            element,
            shape,
            start: start as u64,
        })
    }

    fn count(&self) -> usize {
        self.shape.iter().product()
    }

    /// Reads `out.len()` elements of a uint8 array, from element `first` on.
    fn bytes(&mut self, first: usize, out: &mut [u8]) -> Result<()> {
        let shown = self.path.display();
        ensure!(
            self.element == Element::U1 && first + out.len() <= self.count(),
            "{shown} does not hold uint8 elements {first} to {}",
            first + out.len()
        );
        self.file.seek(SeekFrom::Start(self.start + first as u64))?;
        self.file
            .read_exact(out)
            .with_context(|| format!("Cannot read {shown}"))
    }

    /// Every element, widened to `i64`.
    fn integers(&mut self) -> Result<Vec<i64>> {
        let mut raw = vec![0u8; self.count() * self.element.size()];
        self.file.seek(SeekFrom::Start(self.start))?;
        self.file
            .read_exact(&mut raw)
            .with_context(|| format!("Cannot read {}", self.path.display()))?;
        raw.chunks_exact(self.element.size())
            .map(|b| {
                Ok(match self.element {
                    Element::U1 => i64::from(b[0]),
                    Element::I1 => i64::from(b[0] as i8),
                    Element::U2 => i64::from(u16::from_le_bytes(b.try_into()?)),
                    Element::I2 => i64::from(i16::from_le_bytes(b.try_into()?)),
                    Element::U4 => i64::from(u32::from_le_bytes(b.try_into()?)),
                    Element::I4 => i64::from(i32::from_le_bytes(b.try_into()?)),
                    Element::U8 => {
                        i64::try_from(u64::from_le_bytes(b.try_into()?)).with_context(|| {
                            format!("{} holds a value above 2^63", self.path.display())
                        })?
                    }
                    Element::I8 => i64::from_le_bytes(b.try_into()?),
                })
            })
            .collect()
    }
}

/// An `[n, 2]` integer array as (y, x) pairs.
fn read_pairs(path: &Path) -> Result<Vec<[i64; 2]>> {
    let mut npy = Npy::open(path)?;
    ensure!(
        npy.shape.len() == 2 && npy.shape[1] == 2,
        "{} has the shape {:?}, not [n, 2]",
        path.display(),
        npy.shape
    );
    Ok(npy.integers()?.as_chunks::<2>().0.to_vec())
}

/// An `[n]` integer array.
fn read_vector(path: &Path) -> Result<Vec<i64>> {
    let mut npy = Npy::open(path)?;
    ensure!(
        npy.shape.len() == 1,
        "{} has the shape {:?}, not [n]",
        path.display(),
        npy.shape
    );
    npy.integers()
}

/// The first channel of a PNG as bytes, with its (height, width), as
/// `np.asarray(Image.open(..))` then `[..., 0]` gives it to `HostAtlas`. 16-bit grey saturates at
/// 255 and 1-bit grey reads 0 or 1; neither changes a comparison of `categorical`. Other kinds
/// (palette, 2 and 4 bit grey, 16-bit colour) are refused, since Pillow rescales some of them.
fn read_png(path: &Path) -> Result<(Vec<u8>, [usize; 2])> {
    use png::{BitDepth, ColorType};
    let shown = path.display();
    let file = File::open(path).with_context(|| format!("Cannot open {shown}"))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder
        .read_info()
        .with_context(|| format!("{shown} is not a PNG"))?;
    let mut raw = vec![0u8; reader.output_buffer_size()];
    let frame = reader
        .next_frame(&mut raw)
        .with_context(|| format!("Cannot decode {shown}"))?;
    let (height, width) = (frame.height as usize, frame.width as usize);
    raw.truncate(frame.buffer_size());
    let first_of = |channels: usize| raw.chunks_exact(channels).map(|pixel| pixel[0]).collect();
    let values: Vec<u8> = match (frame.color_type, frame.bit_depth) {
        (ColorType::Grayscale, BitDepth::Eight) => raw,
        (ColorType::GrayscaleAlpha, BitDepth::Eight) => first_of(2),
        (ColorType::Rgb, BitDepth::Eight) => first_of(3),
        (ColorType::Rgba, BitDepth::Eight) => first_of(4),
        (ColorType::Grayscale, BitDepth::Sixteen) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[high, low]| if *high == 0 { *low } else { 255 })
            .collect(),
        (ColorType::Grayscale, BitDepth::One) => raw
            .chunks_exact(frame.line_size)
            .flat_map(|line| (0..width).map(|x| (line[x / 8] >> (7 - x % 8)) & 1))
            .collect(),
        (color, depth) => bail!("{shown} is a {color:?} PNG of {depth:?} bits, which is not read"),
    };
    ensure!(
        values.len() == height * width,
        "{shown} decoded to {} values for {height} by {width} pixels",
        values.len()
    );
    Ok((values, [height, width]))
}

/// Runs `work` over `items` on `threads` threads and returns the first error.
pub(crate) fn parallel<I, F>(items: I, threads: usize, work: F) -> Result<()>
where
    I: Iterator + Send,
    F: Fn(I::Item) -> Result<()> + Sync,
{
    ensure!(threads > 0, "A thread count of zero was given");
    if threads == 1 {
        for item in items {
            work(item)?;
        }
        return Ok(());
    }
    let (queue, stop) = (Mutex::new(items), AtomicBool::new(false));
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        let next = queue
                            .lock()
                            .map_err(|_| anyhow!("A worker thread panicked"))?
                            .next();
                        let Some(item) = next else { break };
                        if let Err(error) = work(item) {
                            stop.store(true, Ordering::Relaxed);
                            return Err(error);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        let mut result = Ok(());
        for worker in workers {
            let outcome = worker
                .join()
                .unwrap_or_else(|_| Err(anyhow!("A worker thread panicked")));
            if result.is_ok() {
                result = outcome;
            }
        }
        result
    })
}

/// Places a row's tiles on its canvas grid and returns the grid with its width. A tile's
/// top-left must be a multiple of `tile` inside the canvas, and no position may be used twice.
fn tile_grid(
    tiles: &[[i64; 2]],
    shape: [usize; 2],
    tile: usize,
    first: usize,
    row: &str,
) -> Result<(Vec<u32>, usize)> {
    let [height, width] = shape;
    let grid_width = width.div_ceil(tile);
    let mut grid = vec![MISSING; height.div_ceil(tile) * grid_width];
    for (k, &[y, x]) in tiles.iter().enumerate() {
        let place = usize::try_from(y)
            .ok()
            .zip(usize::try_from(x).ok())
            .filter(|(y, x)| *y < height && *x < width && y % tile == 0 && x % tile == 0);
        let Some((y, x)) = place else {
            bail!(
                "Row {row}: tile {k} at ({y}, {x}) is not a {tile} px tile of the {height} by {width} canvas"
            )
        };
        let slot = &mut grid[y / tile * grid_width + x / tile];
        ensure!(*slot == MISSING, "Row {row}: two tiles at ({y}, {x})");
        *slot = u32::try_from(first + k)
            .ok()
            .filter(|index| *index != MISSING)
            .with_context(|| format!("Row {row}: more tiles than a grid can number"))?;
    }
    Ok((grid, grid_width))
}

/// Where one output row or column of a crop is read from: a canvas coordinate, and whether the
/// output pixel itself lies on the canvas (the state is zero where it does not).
#[derive(Clone, Copy)]
struct Tap {
    source: usize,
    inside: bool,
}

/// `GpuData.crops`' `reflect`: a coordinate off the canvas reads the CT mirrored at the canvas's
/// edge pixel, with the period `2n - 2`.
fn studio_taps(start: i64, width: usize, extent: usize) -> Vec<Tap> {
    let extent = extent as i64;
    let period = 2 * extent - 2;
    (start..start + width as i64)
        .map(|at| {
            let folded = at.rem_euclid(period);
            Tap {
                source: (if folded < extent {
                    folded
                } else {
                    period - folded
                }) as usize,
                inside: (0..extent).contains(&at),
            }
        })
        .collect()
}

/// `HostAtlas.crop`: the crop is clipped to the canvas and `np.pad(mode='reflect')` fills the
/// rest from the clipped window, mirrored at the window's edge pixel. That equals the canvas
/// mirror of `studio_taps` except when the part off the canvas is as long as the part on it
/// (112 px of a training crop, at offset 0 or 128 of a patch on the canvas edge): NumPy then
/// reflects a second time inside the window, and so does this. A window one pixel long repeats
/// its pixel, as NumPy does. `None` when no pixel of the crop is on the canvas.
fn atlas_taps(start: i64, width: usize, extent: usize) -> Option<Vec<Tap>> {
    let (low, high) = (start.max(0), (start + width as i64).min(extent as i64));
    if high <= low {
        return None;
    }
    let (length, period) = (high - low, 2 * (high - low) - 2);
    Some(
        (start..start + width as i64)
            .map(|at| {
                let folded = if period == 0 {
                    0
                } else {
                    (at - low).rem_euclid(period)
                };
                Tap {
                    source: (low
                        + if folded < length {
                            folded
                        } else {
                            period - folded
                        }) as usize,
                    inside: (low..high).contains(&at),
                }
            })
            .collect(),
    )
}

/// A stretch of output columns read from one tile column in one direction.
struct Run {
    at: usize,
    len: usize,
    tile: usize,
    first: usize,
    forward: bool,
    inside: bool,
}

fn runs(taps: &[Tap], tile: usize) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for (at, tap) in taps.iter().enumerate() {
        if let Some(run) = out.last_mut() {
            let last = taps[at - 1].source;
            let (ahead, back) = (tap.source == last + 1, tap.source + 1 == last);
            let follows = match run.len {
                1 => ahead || back,
                _ if run.forward => ahead,
                _ => back,
            };
            if follows && run.tile == tap.source / tile && run.inside == tap.inside {
                run.forward = ahead;
                run.len += 1;
                continue;
            }
        }
        out.push(Run {
            at,
            len: 1,
            tile: tap.source / tile,
            first: tap.source % tile,
            forward: true,
            inside: tap.inside,
        });
    }
    out
}

/// The tiles one canvas is cut from: `grid` maps a tile position to its index in `ct`
/// (`[n, size, size, 16]`) and `state` (`[n, size, size]`).
struct Tiles<'a> {
    size: usize,
    grid: &'a [u32],
    grid_width: usize,
    ct: &'a [u8],
    state: &'a [u8],
}

/// Copies a crop out of tiles. The error is the canvas position of a tile that was not prepared.
fn cut(
    tiles: &Tiles,
    rows: &[Tap],
    columns: &[Tap],
    ct: &mut [u8],
    state: &mut [u8],
) -> std::result::Result<(), [usize; 2]> {
    let (size, width) = (tiles.size, columns.len());
    let runs = runs(columns, size);
    for (i, row) in rows.iter().enumerate() {
        let ct_row = &mut ct[i * width * PLANES..(i + 1) * width * PLANES];
        let state_row = &mut state[i * width..(i + 1) * width];
        for run in &runs {
            let index = tiles.grid[row.source / size * tiles.grid_width + run.tile];
            if index == MISSING {
                return Err([row.source / size * size, run.tile * size]);
            }
            let from = (index as usize * size + row.source % size) * size + run.first;
            let out = &mut ct_row[run.at * PLANES..(run.at + run.len) * PLANES];
            if run.forward {
                out.copy_from_slice(&tiles.ct[from * PLANES..(from + run.len) * PLANES]);
            } else {
                for (k, pixel) in out.as_chunks_mut::<PLANES>().0.iter_mut().enumerate() {
                    pixel.copy_from_slice(&tiles.ct[(from - k) * PLANES..(from - k + 1) * PLANES]);
                }
            }
            let out = &mut state_row[run.at..run.at + run.len];
            if row.inside && run.inside {
                // A stretch on the canvas reads its own coordinates, so it runs forward.
                out.copy_from_slice(&tiles.state[from..from + run.len]);
            } else {
                out.fill(0);
            }
        }
    }
    Ok(())
}

fn check_crop(width: usize, ct: &[u8], state: &[u8]) -> Result<()> {
    ensure!(
        ct.len() == width * width * PLANES && state.len() == width * width,
        "A {width} px crop takes {} CT bytes and {} state bytes, not {} and {}",
        width * width * PLANES,
        width * width,
        ct.len(),
        state.len()
    );
    Ok(())
}

fn check_offset(offset: [i64; 2]) -> Result<()> {
    ensure!(
        offset.iter().all(|side| (0..=MAX_OFFSET).contains(side)),
        "A crop offset lies in 0..={MAX_OFFSET}, not {offset:?}"
    );
    Ok(())
}

/// The use `data.json` gives a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Train,
    Validation,
}

/// One row of `data.json`'s `segments` that has samples.
#[derive(Clone, Debug)]
pub struct StudioRow {
    pub id: String,
    pub scroll: String,
    pub role: Role,
    /// Training entries of a training row; patches of the validation row.
    pub samples: usize,
    /// Canvas (height, width).
    pub shape: [usize; 2],
    /// Prepared 512 px tiles.
    pub tiles: usize,
    /// The row's folder as recorded on the original training host; see `localize`.
    pub folder: String,
    /// `entry_offset .. entry_offset + samples` of a training row; empty for the validation row.
    pub entries: Range<usize>,
}

/// The parts of the Studio run's `data.json` that the store and the epoch stream read
/// (`sparse_data.GpuData.__init__`, `train_softloss.studio_epoch`).
#[derive(Clone, Debug)]
pub struct StudioDoc {
    pub validation_id: String,
    pub training_entries: usize,
    /// Training entries of each scroll, in the file's order.
    pub entry_counts: Vec<(String, usize)>,
    /// The rows that have samples, in the file's order.
    pub rows: Vec<StudioRow>,
}
impl StudioDoc {
    /// Reads `donor-studio-resunet-scratch-20260926/data.json` (`train_softloss.main`).
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Cannot read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("In {}", path.display()))
    }

    /// Refuses a document that is not `complete` (`train_softloss.main`), and one whose training
    /// rows do not hold every entry exactly once: the reference fills its entry tables row by
    /// row and never looks for a gap.
    pub fn parse(text: &str) -> Result<Self> {
        let doc: Value = serde_json::from_str(text).context("data.json is not JSON")?;
        ensure!(
            doc["status"] == "complete",
            "data.json has the status {}, not complete",
            doc["status"]
        );
        let training_entries = count_of(&doc, "training_entries", "data.json")?;
        let counts = &doc["entry_counts"];
        let entry_counts = counts
            .as_object()
            .context("data.json has no entry_counts")?
            .keys()
            .map(|scroll| Ok((scroll.clone(), count_of(counts, scroll, "entry_counts")?)))
            .collect::<Result<Vec<_>>>()?;
        let mut rows = Vec::new();
        for row in doc["segments"]
            .as_array()
            .context("data.json has no segments")?
        {
            let samples = count_of(row, "samples", "A row of data.json")?;
            if samples == 0 {
                continue;
            }
            let id = string_of(row, "id", "A row of data.json")?.to_string();
            let of = format!("Row {id} of data.json");
            let (role, entries) = match string_of(row, "role", &of)? {
                "train" => {
                    let first = count_of(row, "entry_offset", &of)?;
                    (Role::Train, first..first + samples)
                }
                "validation" => (Role::Validation, 0..0),
                other => bail!("{of} has the role {other}"),
            };
            rows.push(StudioRow {
                scroll: string_of(row, "scroll", &of)?.to_string(),
                role,
                samples,
                shape: shape_of(row, &of)?,
                tiles: count_of(row, "tiles", &of)?,
                folder: string_of(row, "folder", &of)?.to_string(),
                entries,
                id,
            });
        }
        let mut ranges: Vec<&Range<usize>> = rows
            .iter()
            .filter(|row| row.role == Role::Train)
            .map(|row| &row.entries)
            .collect();
        ranges.sort_by_key(|range| range.start);
        let mut next = 0;
        for range in ranges {
            ensure!(
                range.start == next,
                "The training rows of data.json leave or share entries at {next} and {}",
                range.start
            );
            next = range.end;
        }
        ensure!(
            next == training_entries,
            "The training rows of data.json hold {next} entries, training_entries says {training_entries}"
        );
        let validation_id = string_of(&doc, "validation_id", "data.json")?.to_string();
        if let Some(row) = rows.iter().find(|row| row.role == Role::Validation) {
            ensure!(
                row.id == validation_id,
                "The validation row of data.json is {}, validation_id says {validation_id}",
                row.id
            );
        }
        Ok(Self {
            validation_id,
            training_entries,
            entry_counts,
            rows,
        })
    }
}

/// One training example of the Studio store: an entry and its crop offset (oy, ox).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StudioItem {
    pub entry: usize,
    pub offset: [i64; 2],
}

struct StudioTiles {
    row: StudioRow,
    grid: Vec<u32>,
    grid_width: usize,
    ct: Vec<u8>,
    state: Vec<u8>,
    coordinates: Vec<[i64; 2]>,
    /// `entry-to-patch.npy` of a training row: the patch of each of its entries.
    patches: Vec<u32>,
}
impl StudioTiles {
    fn load(root: &Path, row: &StudioRow) -> Result<Self> {
        let folder = localize(root, &row.folder);
        let (id, [height, width]) = (&row.id, row.shape);
        ensure!(
            height >= 2 && width >= 2,
            "Row {id}: a canvas of {height} by {width} cannot be mirrored"
        );
        let tiles = read_pairs(&folder.join("tiles.npy"))?;
        ensure!(
            tiles.len() == row.tiles,
            "Row {id}: tiles.npy lists {} tiles, data.json says {}",
            tiles.len(),
            row.tiles
        );
        let (grid, grid_width) = tile_grid(&tiles, row.shape, STUDIO_TILE, 0, id)?;

        let mut file = Npy::open(&folder.join("ct-tiles.npy"))?;
        ensure!(
            file.element == Element::U1
                && file.shape == [tiles.len(), STUDIO_TILE, STUDIO_TILE, PLANES],
            "Row {id}: ct-tiles.npy holds {:?} of shape {:?}, not {} uint8 tiles of 512 by 512 by 16",
            file.element,
            file.shape,
            tiles.len()
        );
        let mut ct = vec![0u8; file.count()];
        file.bytes(0, &mut ct)?;

        // The state tile of GpuData: labels[y:y+512, x:x+512], zero beyond the canvas. The
        // labels are read one band of 512 canvas rows at a time, not as a whole canvas.
        let mut labels = Npy::open(&folder.join("labels.npy"))?;
        ensure!(
            labels.element == Element::U1 && labels.shape == [height, width],
            "Row {id}: labels.npy holds {:?} of shape {:?}, not uint8 of {height} by {width}",
            labels.element,
            labels.shape
        );
        let mut state = vec![0u8; tiles.len() * STUDIO_TILE * STUDIO_TILE];
        let mut order: Vec<usize> = (0..tiles.len()).collect();
        order.sort_by_key(|&k| tiles[k]);
        let (mut band, mut band_y) = (Vec::new(), None);
        for k in order {
            let (y, x) = (tiles[k][0] as usize, tiles[k][1] as usize);
            let (rows, columns) = (STUDIO_TILE.min(height - y), STUDIO_TILE.min(width - x));
            if band_y != Some(y) {
                band.resize(rows * width, 0);
                labels.bytes(y * width, &mut band)?;
                band_y = Some(y);
            }
            for r in 0..rows {
                let to = (k * STUDIO_TILE + r) * STUDIO_TILE;
                state[to..to + columns]
                    .copy_from_slice(&band[r * width + x..r * width + x + columns]);
            }
        }
        ensure!(
            state.iter().all(|&value| value <= 2),
            "Row {id}: labels.npy holds a value above 2 (0 unknown, 1 background, 2 ink)"
        );

        let coordinates = read_pairs(&folder.join("coordinates.npy"))?;
        let patches = match row.role {
            Role::Validation => Vec::new(),
            Role::Train => {
                let patches = read_vector(&folder.join("entry-to-patch.npy"))?;
                ensure!(
                    patches.len() == row.samples,
                    "Row {id}: entry-to-patch.npy maps {} entries, data.json says {}",
                    patches.len(),
                    row.samples
                );
                patches
                    .iter()
                    .map(|&patch| {
                        usize::try_from(patch)
                            .ok()
                            .filter(|patch| *patch < coordinates.len())
                            .and_then(|patch| u32::try_from(patch).ok())
                            .with_context(|| {
                                format!(
                                    "Row {id}: entry-to-patch.npy names patch {patch} of {}",
                                    coordinates.len()
                                )
                            })
                    })
                    .collect::<Result<Vec<u32>>>()?
            }
        };
        Ok(Self {
            row: row.clone(),
            grid,
            grid_width,
            ct,
            state,
            coordinates,
            patches,
        })
    }
}

/// The three-scroll store: `sparse_data.GpuData`, in host memory. Every opened row's 512 px CT
/// tiles and the label tiles beside them, the patch coordinates and the entry tables.
pub struct StudioStore {
    rows: Vec<StudioTiles>,
    /// The opened row of each training entry; `MISSING` for an entry of a row that was not.
    entry_row: Vec<u32>,
    validation: Option<usize>,
}
impl StudioStore {
    /// `GpuData.__init__`. `root` holds the release's layout (`localize`); `only` names the row
    /// ids to open, for tests and small machines, and `None` opens every row with samples.
    /// Rows are read on `threads` threads and kept in the order of `data.json`.
    pub fn open(
        root: &Path,
        doc: &StudioDoc,
        only: Option<&[&str]>,
        threads: usize,
    ) -> Result<Self> {
        for id in only.unwrap_or_default() {
            ensure!(
                doc.rows.iter().any(|row| row.id == *id),
                "data.json has no row with samples named {id}"
            );
        }
        let wanted: Vec<&StudioRow> = doc
            .rows
            .iter()
            .filter(|row| only.is_none_or(|ids| ids.contains(&row.id.as_str())))
            .collect();
        let mut loaded: Vec<Option<StudioTiles>> = wanted.iter().map(|_| None).collect();
        parallel(
            wanted.iter().zip(loaded.iter_mut()),
            threads,
            |(row, slot)| {
                *slot = Some(
                    StudioTiles::load(root, row)
                        .with_context(|| format!("Opening Studio row {}", row.id))?,
                );
                Ok(())
            },
        )?;
        let rows = loaded
            .into_iter()
            .collect::<Option<Vec<StudioTiles>>>()
            .context("A Studio row was left unread")?;
        let mut entry_row = vec![MISSING; doc.training_entries];
        for (index, tiles) in rows.iter().enumerate() {
            entry_row
                .get_mut(tiles.row.entries.clone())
                .with_context(|| format!("Row {} holds entries past the last", tiles.row.id))?
                .fill(u32::try_from(index)?);
        }
        let validation = rows
            .iter()
            .position(|tiles| tiles.row.role == Role::Validation);
        Ok(Self {
            rows,
            entry_row,
            validation,
        })
    }

    /// `doc['training_entries']`: the length of the entry tables, whichever rows were opened.
    pub fn training_entries(&self) -> usize {
        self.entry_row.len()
    }

    /// The opened rows, in the order their indices count.
    pub fn rows(&self) -> impl Iterator<Item = &StudioRow> {
        self.rows.iter().map(|tiles| &tiles.row)
    }

    /// Bytes of CT and state tiles held (`GpuData.bytes`).
    pub fn bytes(&self) -> usize {
        self.rows
            .iter()
            .map(|tiles| tiles.ct.len() + tiles.state.len())
            .sum()
    }

    /// The opened row and the patch coordinate (y, x) of a training entry
    /// (`GpuData.entry_row`, `GpuData.entry_yx`).
    pub fn entry_patch(&self, entry: usize) -> Result<(usize, [i64; 2])> {
        let row = *self.entry_row.get(entry).with_context(|| {
            format!(
                "Entry {entry} is beyond the {} training entries",
                self.entry_row.len()
            )
        })?;
        ensure!(
            row != MISSING,
            "Entry {entry} belongs to a row that was not opened"
        );
        let tiles = &self.rows[row as usize];
        let patch = tiles.patches[entry - tiles.row.entries.start];
        Ok((row as usize, tiles.coordinates[patch as usize]))
    }

    /// The scroll of a training entry (`data.rows[data.entry_row[e]]['scroll']` in
    /// `train_softloss.produce`).
    pub fn entry_scroll(&self, entry: usize) -> Result<&str> {
        Ok(&self.rows[self.entry_patch(entry)?.0].row.scroll)
    }

    /// `GpuData.crops` for one crop with its top-left at (y, x) of an opened row: CT mirrored at
    /// the canvas edge, state zero off the canvas. A pixel whose tile was not prepared is an
    /// error and never a fill.
    pub fn crop(
        &self,
        row: usize,
        y: i64,
        x: i64,
        width: usize,
        ct: &mut [u8],
        state: &mut [u8],
    ) -> Result<()> {
        let tiles = self
            .rows
            .get(row)
            .with_context(|| format!("The Studio store has no row {row}"))?;
        check_crop(width, ct, state)?;
        let [height, canvas_width] = tiles.row.shape;
        cut(
            &Tiles {
                size: STUDIO_TILE,
                grid: &tiles.grid,
                grid_width: tiles.grid_width,
                ct: &tiles.ct,
                state: &tiles.state,
            },
            &studio_taps(y, width, height),
            &studio_taps(x, width, canvas_width),
            ct,
            state,
        )
        .map_err(|[y, x]| {
            anyhow!(
                "Unprepared input context tile: row {}, tile at ({y}, {x})",
                tiles.row.id
            )
        })
    }

    /// `GpuData.fetch` for one entry: the 224 px crop whose top-left is
    /// `(y - 112 + oy, x - 112 + ox)` for the entry's patch coordinate (y, x).
    pub fn training_crop(
        &self,
        entry: usize,
        offset: [i64; 2],
        ct: &mut [u8],
        state: &mut [u8],
    ) -> Result<()> {
        check_offset(offset)?;
        let (row, [y, x]) = self.entry_patch(entry)?;
        self.crop(
            row,
            y - MARGIN + offset[0],
            x - MARGIN + offset[1],
            CONTEXT,
            ct,
            state,
        )
    }

    /// `GpuData.fetch`: the training crops of `items` on `threads` threads, into
    /// `ct` `[n, 224, 224, 16]` and `state` `[n, 224, 224]`.
    pub fn fill(
        &self,
        items: &[StudioItem],
        ct: &mut [u8],
        state: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        ensure!(
            ct.len() == items.len() * CONTEXT_CT && state.len() == items.len() * CONTEXT_STATE,
            "{} training crops take {} CT bytes and {} state bytes, not {} and {}",
            items.len(),
            items.len() * CONTEXT_CT,
            items.len() * CONTEXT_STATE,
            ct.len(),
            state.len()
        );
        let outputs = ct
            .as_chunks_mut::<CONTEXT_CT>()
            .0
            .iter_mut()
            .zip(state.as_chunks_mut::<CONTEXT_STATE>().0);
        parallel(items.iter().zip(outputs), threads, |(item, (ct, state))| {
            self.training_crop(item.entry, item.offset, ct, state)
        })
    }

    /// `GpuData.validation_coords`: the (y, x) of every patch of the validation row.
    pub fn validation_coords(&self) -> Result<&[[i64; 2]]> {
        let row = self
            .validation
            .context("The validation row was not opened")?;
        Ok(&self.rows[row].coordinates)
    }

    /// `GpuData.validation_batch`: the 128 px crops of the validation patches from `start` on,
    /// as many as `state` (`[n, 128, 128]`) holds, with `ct` `[n, 128, 128, 16]`.
    pub fn validation_batch(
        &self,
        start: usize,
        ct: &mut [u8],
        state: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        let coordinates = self.validation_coords()?;
        let row = self.validation.context("No validation row")?;
        let count = state.len() / (WINDOW * WINDOW);
        ensure!(
            state.len() == count * WINDOW * WINDOW
                && ct.len() == count * WINDOW * WINDOW * PLANES
                && start + count <= coordinates.len(),
            "Validation crops {start} to {} of {} do not fit {} CT bytes and {} state bytes",
            start + count,
            coordinates.len(),
            ct.len(),
            state.len()
        );
        let outputs = ct
            .as_chunks_mut::<{ WINDOW * WINDOW * PLANES }>()
            .0
            .iter_mut()
            .zip(state.as_chunks_mut::<{ WINDOW * WINDOW }>().0);
        parallel(
            coordinates[start..start + count].iter().zip(outputs),
            threads,
            |(&[y, x], (ct, state))| self.crop(row, y, x, WINDOW, ct, state),
        )
    }
}

/// `reproduction.validate_rows`: refuses a prepared-row folder that lacks a file or whose
/// `ready.json` is not complete, so that a partial download cannot change the mixture.
pub fn validate_rows(folders: &[PathBuf]) -> Result<()> {
    for folder in folders {
        let mut required = vec![
            "ready.json",
            "tiles.npy",
            "coordinates.npy",
            "label.png",
            "mask.png",
        ];
        if !folder.join("ct-tiles.npy").is_file() {
            required.extend(["ct-tiles.blosc", "ct-tile-offsets.npy"]);
        }
        required.retain(|name| !folder.join(name).is_file());
        ensure!(
            required.is_empty(),
            "Incomplete training row {}: missing {required:?}",
            folder.display()
        );
        let meta = read_json(&folder.join("ready.json"))?;
        ensure!(
            meta["status"] == "complete" && !truthy(&meta["missing_chunks"]),
            "Incomplete CT data in {}: status {}, missing_chunks {}",
            folder.display(),
            meta["status"],
            meta["missing_chunks"]
        );
    }
    Ok(())
}

/// One training patch of the atlas: an opened row and an index into its coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Patch {
    pub row: usize,
    pub index: usize,
}

/// One training example of the atlas: a patch and its crop offset (oy, ox).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasItem {
    pub patch: Patch,
    pub offset: [i64; 2],
}

/// One prepared row of the atlas (a row of `HostAtlas.rows`).
pub struct AtlasRow {
    pub id: String,
    pub scroll: String,
    /// `ready.json`'s role is `train`, or absent.
    pub train: bool,
    /// Canvas (height, width).
    pub shape: [usize; 2],
    /// Prepared 128 px tiles.
    pub tiles: usize,
    /// Pixels of the whole canvas in state 2.
    pub ink: usize,
    /// Pixels of the whole canvas in state 1.
    pub background: usize,
    grid: Vec<u32>,
    grid_width: usize,
    coordinates: Vec<[i64; 2]>,
}
impl AtlasRow {
    /// The (y, x) of every 128 px training patch of the row (`coordinates.npy`).
    pub fn coordinates(&self) -> &[[i64; 2]] {
        &self.coordinates
    }

    /// Reads one row into its part of the atlas: `ct` and `state` are the row's tiles.
    fn load(
        folder: &Path,
        tiles: &[[i64; 2]],
        first: usize,
        ct: &mut [u8],
        state: &mut [u8],
        threads: usize,
    ) -> Result<Self> {
        let meta = read_json(&folder.join("ready.json"))?;
        let of = folder.join("ready.json").display().to_string();
        let id = string_of(&meta, "id", &of)?;
        let shape @ [height, width] = shape_of(&meta, &of)?;
        let (grid, grid_width) = tile_grid(tiles, shape, ATLAS_TILE, first, id)?;

        let plain = folder.join("ct-tiles.npy");
        if plain.is_file() {
            let mut file = Npy::open(&plain)?;
            ensure!(
                file.element == Element::U1
                    && file.shape == [tiles.len(), ATLAS_TILE, ATLAS_TILE, PLANES],
                "Row {id}: ct-tiles.npy holds {:?} of shape {:?}, not {} uint8 tiles of 128 by 128 by 16",
                file.element,
                file.shape,
                tiles.len()
            );
            file.bytes(0, ct)?;
        } else {
            let blob = std::fs::read(folder.join("ct-tiles.blosc"))
                .with_context(|| format!("Row {id}: cannot read ct-tiles.blosc"))?;
            let offsets: Vec<usize> = read_vector(&folder.join("ct-tile-offsets.npy"))?
                .into_iter()
                .filter_map(|offset| usize::try_from(offset).ok())
                .collect();
            ensure!(
                offsets.len() == tiles.len() + 1
                    && offsets.last() == Some(&blob.len())
                    && offsets.is_sorted(),
                "Row {id}: ct-tile-offsets.npy does not divide the {} bytes of ct-tiles.blosc into {} tiles",
                blob.len(),
                tiles.len()
            );
            parallel(
                ct.as_chunks_mut::<ATLAS_TILE_CT>().0.iter_mut().enumerate(),
                threads,
                |(k, out)| {
                    unblosc(&blob[offsets[k]..offsets[k + 1]], out)
                        .with_context(|| format!("Row {id}: CT tile {k}"))
                },
            )?;
        }

        let (label, label_shape) = read_png(&folder.join("label.png"))?;
        let (mask, mask_shape) = read_png(&folder.join("mask.png"))?;
        ensure!(
            label_shape == shape && mask_shape == shape,
            "Row {id}: label.png is {label_shape:?} and mask.png {mask_shape:?}, ready.json says {shape:?}"
        );
        let (mut ink, mut background) = (0, 0);
        for (&label, &mask) in label.iter().zip(&mask) {
            match categorical(label, mask) {
                1 => background += 1,
                2 => ink += 1,
                _ => {}
            }
        }
        for (&[y, x], out) in tiles
            .iter()
            .zip(state.as_chunks_mut::<ATLAS_TILE_STATE>().0)
        {
            let (y, x) = (y as usize, x as usize);
            for r in 0..ATLAS_TILE.min(height - y) {
                let from = (y + r) * width + x;
                let columns = ATLAS_TILE.min(width - x);
                for ((out, &label), &mask) in out[r * ATLAS_TILE..r * ATLAS_TILE + columns]
                    .iter_mut()
                    .zip(&label[from..from + columns])
                    .zip(&mask[from..from + columns])
                {
                    *out = categorical(label, mask);
                }
            }
        }
        Ok(Self {
            id: id.to_string(),
            scroll: string_of(&meta, "scroll", &of)?.to_string(),
            train: meta.get("role").is_none_or(|role| role == "train"),
            shape,
            tiles: tiles.len(),
            ink,
            background,
            grid,
            grid_width,
            coordinates: read_pairs(&folder.join("coordinates.npy"))?,
        })
    }
}

/// The other-scroll atlas: `multiscroll_data.HostAtlas`. Every row's 128 px CT tiles in one
/// `[count, 128, 128, 16]` buffer, and the categorical state of the same tiles beside it.
pub struct Atlas {
    rows: Vec<AtlasRow>,
    ct: Vec<u8>,
    state: Vec<u8>,
}
impl Atlas {
    /// `HostAtlas.__init__`, after `validate_rows`. Rows are read one after another; the Blosc
    /// tiles of a row are decoded on `threads` threads.
    pub fn open(folders: &[PathBuf], threads: usize) -> Result<Self> {
        validate_rows(folders)?;
        let tiles = folders
            .iter()
            .map(|folder| read_pairs(&folder.join("tiles.npy")))
            .collect::<Result<Vec<_>>>()?;
        let count: usize = tiles.iter().map(Vec::len).sum();
        let mut ct = vec![0u8; count * ATLAS_TILE_CT];
        let mut state = vec![0u8; count * ATLAS_TILE_STATE];
        let (mut rows, mut first) = (Vec::new(), 0);
        for (folder, tiles) in folders.iter().zip(&tiles) {
            let end = first + tiles.len();
            rows.push(
                AtlasRow::load(
                    folder,
                    tiles,
                    first,
                    &mut ct[first * ATLAS_TILE_CT..end * ATLAS_TILE_CT],
                    &mut state[first * ATLAS_TILE_STATE..end * ATLAS_TILE_STATE],
                    threads,
                )
                .with_context(|| format!("Opening the atlas row {}", folder.display()))?,
            );
            first = end;
        }
        Ok(Self { rows, ct, state })
    }

    /// The opened rows, in the order of the folders given.
    pub fn rows(&self) -> &[AtlasRow] {
        &self.rows
    }

    /// Bytes of CT and state tiles held (`HostAtlas.bytes`, with the state as tiles).
    pub fn bytes(&self) -> usize {
        self.ct.len() + self.state.len()
    }

    /// `HostAtlas.crop`: the crop with its top-left at (y, x) of a row, cut from the tiles under
    /// its part on the canvas, the CT then mirrored outwards (see `atlas_taps` for the one case
    /// where that is not the canvas mirror) and the state zero off the canvas. A tile that was
    /// not prepared is an error and never a fill.
    pub fn crop(
        &self,
        row: usize,
        y: i64,
        x: i64,
        width: usize,
        ct: &mut [u8],
        state: &mut [u8],
    ) -> Result<()> {
        let found = self
            .rows
            .get(row)
            .with_context(|| format!("The atlas has no row {row}"))?;
        check_crop(width, ct, state)?;
        let [height, canvas_width] = found.shape;
        let (Some(rows), Some(columns)) = (
            atlas_taps(y, width, height),
            atlas_taps(x, width, canvas_width),
        ) else {
            bail!(
                "A {width} px crop at ({y}, {x}) has no pixel on the canvas of row {}",
                found.id
            )
        };
        cut(
            &Tiles {
                size: ATLAS_TILE,
                grid: &found.grid,
                grid_width: found.grid_width,
                ct: &self.ct,
                state: &self.state,
            },
            &rows,
            &columns,
            ct,
            state,
        )
        .map_err(|[y, x]| {
            anyhow!(
                "Unprepared context tile: row {}, tile at ({y}, {x})",
                found.id
            )
        })
    }

    /// `HostAtlas.fill` for one item: the 224 px crop whose top-left is
    /// `(y - 112 + oy, x - 112 + ox)` for the patch's coordinate (y, x).
    pub fn training_crop(&self, item: AtlasItem, ct: &mut [u8], state: &mut [u8]) -> Result<()> {
        check_offset(item.offset)?;
        let &[y, x] = self
            .rows
            .get(item.patch.row)
            .and_then(|row| row.coordinates.get(item.patch.index))
            .with_context(|| format!("The atlas has no {:?}", item.patch))?;
        self.crop(
            item.patch.row,
            y - MARGIN + item.offset[0],
            x - MARGIN + item.offset[1],
            CONTEXT,
            ct,
            state,
        )
    }

    /// `HostAtlas.fill`: the training crops of `items` on `threads` threads, into
    /// `ct` `[n, 224, 224, 16]` and `state` `[n, 224, 224]`.
    pub fn fill(
        &self,
        items: &[AtlasItem],
        ct: &mut [u8],
        state: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        ensure!(
            ct.len() == items.len() * CONTEXT_CT && state.len() == items.len() * CONTEXT_STATE,
            "{} training crops take {} CT bytes and {} state bytes, not {} and {}",
            items.len(),
            items.len() * CONTEXT_CT,
            items.len() * CONTEXT_STATE,
            ct.len(),
            state.len()
        );
        let outputs = ct
            .as_chunks_mut::<CONTEXT_CT>()
            .0
            .iter_mut()
            .zip(state.as_chunks_mut::<CONTEXT_STATE>().0);
        parallel(items.iter().zip(outputs), threads, |(item, (ct, state))| {
            self.training_crop(*item, ct, state)
        })
    }
}

/// Fisher-Yates with 64-bit draws, written out so that an order depends on the generator's
/// stream alone and is the same on every machine.
fn shuffle<T>(values: &mut [T], rng: &mut StdRng) {
    for last in (1..values.len()).rev() {
        values.swap(last, rng.gen_range(0..=last as u64) as usize);
    }
}

/// The entry pools of the three replay scrolls and the draws an epoch takes from each.
struct Pools {
    pools: Vec<Vec<u32>>,
    draws: usize,
}
impl Pools {
    fn of(doc: &StudioDoc) -> Result<Self> {
        let most = doc
            .entry_counts
            .iter()
            .map(|(_, count)| *count)
            .max()
            .context("data.json counts no entries")?;
        let draws = most.div_ceil(64) * 64;
        let mut pools = Vec::new();
        for scroll in STUDIO_SCROLLS {
            let pool = doc
                .rows
                .iter()
                .filter(|row| row.role == Role::Train && row.scroll == scroll)
                .flat_map(|row| row.entries.clone())
                .map(u32::try_from)
                .collect::<Result<Vec<u32>, _>>()?;
            ensure!(
                !pool.is_empty() && pool.len() <= draws,
                "Scroll {scroll} has {} training entries where an epoch draws {draws} for each scroll",
                pool.len()
            );
            pools.push(pool);
        }
        Ok(Self { pools, draws })
    }

    fn epoch(&self, epoch: u64) -> Vec<u32> {
        let mut rng = StdRng::seed_from_u64(STUDIO_EPOCH_SEED + epoch);
        let mut order = Vec::with_capacity(self.pools.len() * self.draws);
        for pool in &self.pools {
            order.extend_from_slice(pool);
            for _ in pool.len()..self.draws {
                order.push(pool[rng.gen_range(0..pool.len() as u64) as usize]);
            }
        }
        shuffle(&mut order, &mut rng);
        order
    }
}

/// `train_softloss.studio_epoch`: the scroll-balanced order of one epoch. Each replay scroll
/// gives its whole pool of training entries, then draws with replacement up to
/// `ceil(max(entry_counts) / 64) * 64`; the three are concatenated and shuffled. The generator
/// is `StdRng` seeded with `2026091201 + epoch`, so the order is not NumPy's.
pub fn studio_epoch(doc: &StudioDoc, epoch: u64) -> Result<Vec<usize>> {
    let order = Pools::of(doc)?.epoch(epoch);
    Ok(order.into_iter().map(|entry| entry as usize).collect())
}

/// Where a `StudioStream` stands (`StudioStream.state`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StudioStreamState {
    pub epoch: u64,
    pub position: usize,
}

/// `train_softloss.StudioStream`: the epochs of `studio_epoch`, consumed continuously.
pub struct StudioStream {
    pools: Pools,
    epoch: u64,
    position: usize,
    order: Vec<u32>,
}
impl StudioStream {
    /// `StudioStream.__init__`: stands at the start of epoch 0.
    pub fn new(doc: &StudioDoc) -> Result<Self> {
        let pools = Pools::of(doc)?;
        let order = pools.epoch(0);
        Ok(Self {
            pools,
            epoch: 0,
            position: 0,
            order,
        })
    }

    /// `StudioStream.take`: the next `n` training entries, running into the next epoch.
    pub fn take(&mut self, n: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            if self.position == self.order.len() {
                self.epoch += 1;
                self.position = 0;
                self.order = self.pools.epoch(self.epoch);
            }
            let k = (n - out.len()).min(self.order.len() - self.position);
            let next = &self.order[self.position..self.position + k];
            out.extend(next.iter().map(|&entry| entry as usize));
            self.position += k;
        }
        out
    }

    /// `StudioStream.state`.
    pub fn state(&self) -> StudioStreamState {
        StudioStreamState {
            epoch: self.epoch,
            position: self.position,
        }
    }

    /// `StudioStream.load`: continues from a saved state with the identical sequence.
    pub fn load(&mut self, state: StudioStreamState) -> Result<()> {
        ensure!(
            state.position <= self.order.len(),
            "A Studio stream state at position {} is beyond an epoch of {}",
            state.position,
            self.order.len()
        );
        self.epoch = state.epoch;
        self.position = state.position;
        self.order = self.pools.epoch(state.epoch);
        Ok(())
    }
}

/// Where a `GroupStream` stands (`GroupStream.state`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupStreamState {
    pub cycle: u64,
    pub position: usize,
}

/// `multiscroll_data.GroupStream`: cycles over every training patch of a scroll group without
/// replacement, in a fresh permutation for each cycle. The generator of a cycle is `StdRng`
/// keyed with the pair (seed, cycle), in place of `SeedSequence([seed, cycle])`.
pub struct GroupStream {
    patches: Vec<Patch>,
    seed: u64,
    cycle: u64,
    position: usize,
    order: Vec<u32>,
}
impl GroupStream {
    /// `GroupStream.__init__`: stands at the start of cycle 0. A stream over no patch is
    /// refused; the reference's would never return from `take`.
    pub fn new(patches: Vec<Patch>, seed: u64) -> Result<Self> {
        ensure!(
            !patches.is_empty() && u32::try_from(patches.len()).is_ok(),
            "A group stream cycles over 1 to 2^32 patches, not {}",
            patches.len()
        );
        let mut stream = Self {
            patches,
            seed,
            cycle: 0,
            position: 0,
            order: Vec::new(),
        };
        stream.permute();
        Ok(stream)
    }

    /// `GroupStream._perm`.
    fn permute(&mut self) {
        let mut key = [0u8; 32];
        key[..8].copy_from_slice(&self.seed.to_le_bytes());
        key[8..16].copy_from_slice(&self.cycle.to_le_bytes());
        self.order = (0..self.patches.len() as u32).collect();
        shuffle(&mut self.order, &mut StdRng::from_seed(key));
    }

    /// The patches the stream cycles over (`GroupStream.entries`).
    pub fn patches(&self) -> &[Patch] {
        &self.patches
    }

    /// `GroupStream.take`: the next `n` patches, running into the next cycle.
    pub fn take(&mut self, n: usize) -> Vec<Patch> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            if self.position == self.order.len() {
                self.cycle += 1;
                self.position = 0;
                self.permute();
            }
            let k = (n - out.len()).min(self.order.len() - self.position);
            let next = &self.order[self.position..self.position + k];
            out.extend(next.iter().map(|&index| self.patches[index as usize]));
            self.position += k;
        }
        out
    }

    /// `GroupStream.state`.
    pub fn state(&self) -> GroupStreamState {
        GroupStreamState {
            cycle: self.cycle,
            position: self.position,
        }
    }

    /// `GroupStream.load`: continues from a saved state with the identical sequence.
    pub fn load(&mut self, state: GroupStreamState) -> Result<()> {
        ensure!(
            state.position <= self.patches.len(),
            "A group stream state at position {} is beyond a cycle of {}",
            state.position,
            self.patches.len()
        );
        self.cycle = state.cycle;
        self.position = state.position;
        self.permute();
        Ok(())
    }
}

/// One scroll group of `mixture.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub name: String,
    pub scrolls: Vec<String>,
    pub weight: f64,
}

/// A group of the mixture that has data: its weight renormalised over the groups present, its
/// training patches (row after row, as `members[name]`) and the ids of its rows, sorted.
#[derive(Clone, Debug, PartialEq)]
pub struct Member {
    pub name: String,
    pub weight: f64,
    pub patches: Vec<Patch>,
    pub rows: Vec<String>,
}
impl Member {
    /// The group's stream, seeded with `hash_seed` of its name (`train_softloss.main`).
    pub fn stream(&self) -> Result<GroupStream> {
        GroupStream::new(self.patches.clone(), hash_seed(&self.name))
    }
}

/// `mixture.json`: the scroll groups with their weights, in the file's order, and the row
/// folders, resolved against the file's own folder.
#[derive(Clone, Debug, PartialEq)]
pub struct Mixture {
    pub groups: Vec<Group>,
    pub rows: Vec<PathBuf>,
}
impl Mixture {
    /// Reads `studio-multiscroll-cpt-20261023/mixture.json` (`train_softloss.main`).
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Cannot read {}", path.display()))?;
        let folder = path.parent().context("A mixture file has a folder")?;
        Self::parse(&text, folder).with_context(|| format!("In {}", path.display()))
    }

    /// `folder` is where the row paths start from (`CPT / p` in `train_softloss.main`).
    pub fn parse(text: &str, folder: &Path) -> Result<Self> {
        let doc: Value = serde_json::from_str(text).context("The mixture is not JSON")?;
        let mut groups: Vec<Group> = Vec::new();
        for (name, group) in doc["groups"]
            .as_object()
            .context("The mixture has no groups")?
        {
            let scrolls = group["scrolls"]
                .as_array()
                .with_context(|| format!("Group {name} has no scrolls"))?
                .iter()
                .map(|scroll| scroll.as_str().map(str::to_string))
                .collect::<Option<Vec<String>>>()
                .with_context(|| format!("Group {name} has a scroll that is not text"))?;
            let weight = group["weight"]
                .as_f64()
                .filter(|weight| weight.is_finite() && *weight >= 0.)
                .with_context(|| format!("Group {name} has no weight of 0 or more"))?;
            for scroll in &scrolls {
                ensure!(
                    !groups.iter().any(|group| group.scrolls.contains(scroll)),
                    "Scroll {scroll} is in two groups of the mixture"
                );
            }
            groups.push(Group {
                name: name.clone(),
                scrolls,
                weight,
            });
        }
        let rows = doc["rows"]
            .as_array()
            .context("The mixture has no rows")?
            .iter()
            .map(|row| row.as_str().map(|row| normalize(&folder.join(row))))
            .collect::<Option<Vec<PathBuf>>>()
            .context("The mixture has a row that is not text")?;
        Ok(Self { groups, rows })
    }

    /// The group table of `train_softloss.main` (`members`, `names`, `weights`, `group_rows`):
    /// every training row of the atlas goes to the group of its scroll, groups without data are
    /// dropped and the weights of the rest are divided by their sum. A training row whose
    /// scroll is in no group is an error. A group whose rows hold no patch counts as without
    /// data; the reference would keep it and never return from its stream.
    pub fn members(&self, atlas: &Atlas) -> Result<Vec<Member>> {
        let mut members: Vec<Member> = self
            .groups
            .iter()
            .map(|group| Member {
                name: group.name.clone(),
                weight: group.weight,
                patches: Vec::new(),
                rows: Vec::new(),
            })
            .collect();
        for (row, found) in atlas.rows().iter().enumerate() {
            if !found.train {
                continue;
            }
            let group = self
                .groups
                .iter()
                .position(|group| group.scrolls.contains(&found.scroll))
                .with_context(|| {
                    format!(
                        "Row scroll is in no group: row {}, scroll {}",
                        found.id, found.scroll
                    )
                })?;
            let patches = (0..found.coordinates.len()).map(|index| Patch { row, index });
            members[group].patches.extend(patches);
            members[group].rows.push(found.id.clone());
        }
        members.retain(|member| !member.patches.is_empty());
        let total: f64 = members.iter().map(|member| member.weight).sum();
        ensure!(
            total > 0.,
            "No group of the mixture has both data and weight"
        );
        for member in &mut members {
            member.weight /= total;
            member.rows.sort();
            member.rows.dedup();
        }
        Ok(members)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, Array4, Axis, ShapeBuilder, s};
    use ndarray_npy::{read_npy, write_npy};
    use rand::RngCore;
    use serde_json::json;
    use std::{
        collections::{HashMap, HashSet},
        io::BufWriter,
        sync::OnceLock,
    };

    const STUDIO_FOLDER: &str = "donor-studio-resunet-scratch-20260926";
    const TRAINING: &str = "814-native";
    const VALIDATION: &str = "841-expanded-layer-03-approved-r000001";
    const EXPANDED: [&str; 2] = ["repo-20241102160330", "fragment5-exposed"];
    const CORNERS: [[i64; 2]; 4] = [[0, 0], [0, 128], [128, 0], [128, 128]];

    /// The sample rows of gate 1. A missing folder fails the test that needs it.
    fn samples() -> PathBuf {
        let folder = std::env::var_os("INK_TRAIN_SAMPLES")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../samples"));
        assert!(
            folder
                .join("release/donor-studio-resunet-scratch-20260926/data.json")
                .is_file(),
            "The sample rows are not at {} (INK_TRAIN_SAMPLES names them; training/samples/fetch.sh fetches them)",
            folder.display()
        );
        folder
    }

    /// An empty folder for one test's files, under the build's target directory.
    fn scratch(name: &str) -> PathBuf {
        let target = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let folder = target
            .join("data-test")
            .join(format!("{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    fn random_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut bytes = vec![0u8; len];
        StdRng::seed_from_u64(seed).fill_bytes(&mut bytes);
        bytes
    }

    fn message(result: Result<()>) -> String {
        format!("{:#}", result.expect_err("an error was expected"))
    }

    /// What the compared crops of one row covered.
    #[derive(Default, Debug)]
    struct Tally {
        compared: usize,
        refused_by_both: usize,
        across_tile_joins: usize,
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
        top_left: usize,
        top_right: usize,
        bottom_left: usize,
        bottom_right: usize,
        /// Training crops among the compared ones that lie partly off their canvas.
        training_off_canvas: usize,
    }
    impl Tally {
        fn note(&mut self, y: i64, x: i64, width: i64, shape: [i64; 2], tile: i64) {
            let spans = |start: i64, extent: i64| {
                start.max(0) / tile != ((start + width).min(extent) - 1) / tile
            };
            let (top, bottom) = (y < 0, y + width > shape[0]);
            let (left, right) = (x < 0, x + width > shape[1]);
            self.compared += 1;
            self.across_tile_joins += usize::from(spans(y, shape[0]) || spans(x, shape[1]));
            self.top += usize::from(top);
            self.bottom += usize::from(bottom);
            self.left += usize::from(left);
            self.right += usize::from(right);
            self.top_left += usize::from(top && left);
            self.top_right += usize::from(top && right);
            self.bottom_left += usize::from(bottom && left);
            self.bottom_right += usize::from(bottom && right);
        }

        fn every_edge_and_corner(&self) -> bool {
            [
                self.top,
                self.bottom,
                self.left,
                self.right,
                self.top_left,
                self.top_right,
                self.bottom_left,
                self.bottom_right,
            ]
            .iter()
            .all(|count| *count > 0)
        }
    }

    /// Crop positions on a canvas: each edge and each corner at four depths (1, 57, 111 and 112
    /// pixels off the canvas, the last being the deepest a training crop goes), swept along
    /// the edge, then `random` seeded positions anywhere a training crop can start.
    fn probes(shape: [i64; 2], width: i64, tile: i64, seed: u64, random: usize) -> Vec<(i64, i64)> {
        const OVER: [i64; 4] = [1, 57, 111, 112];
        let along = |extent: i64| -> Vec<i64> {
            if extent < width {
                return vec![(extent - width) / 2];
            }
            let mut at: Vec<i64> = (0..=extent - width)
                .step_by((tile / 2 + 37) as usize)
                .collect();
            at.push(extent - width);
            at
        };
        let before: Vec<i64> = OVER.iter().map(|over| -over).collect();
        let after =
            |extent: i64| -> Vec<i64> { OVER.iter().map(|over| extent - width + over).collect() };
        let (ys, xs) = (along(shape[0]), along(shape[1]));
        let (top, bottom, left, right) = (&before, &after(shape[0]), &before, &after(shape[1]));
        let mut out = Vec::new();
        for (rows, columns) in [
            (top, &xs),
            (bottom, &xs),
            (&ys, left),
            (&ys, right),
            (top, left),
            (top, right),
            (bottom, left),
            (bottom, right),
        ] {
            for &y in rows {
                out.extend(columns.iter().map(|&x| (y, x)));
            }
        }
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..random {
            out.push((
                rng.gen_range(-112..=shape[0] - width + 112),
                rng.gen_range(-112..=shape[1] - width + 112),
            ));
        }
        out
    }

    /// True when a training crop of the patch at (y, x) can lie partly off a canvas: the crop
    /// starts at most 112 px before the patch and ends at most 240 px after its start.
    fn leaves(y: i64, x: i64, shape: [i64; 2]) -> bool {
        y < 112 || x < 112 || y + 240 > shape[0] || x + 240 > shape[1]
    }

    fn off_canvas(y: i64, x: i64, shape: [i64; 2]) -> bool {
        y < 0 || x < 0 || y + 224 > shape[0] || x + 224 > shape[1]
    }

    /// Seeded training examples of a row with `patches` patches: 200 patches with offsets
    /// anywhere in 0..=128, then ten patches at each of the four extreme offsets.
    fn examples(patches: usize, seed: u64) -> Vec<(usize, [i64; 2])> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut out: Vec<(usize, [i64; 2])> = (0..200)
            .map(|_| {
                (
                    rng.gen_range(0..patches as u64) as usize,
                    [rng.gen_range(0..=128i64), rng.gen_range(0..=128i64)],
                )
            })
            .collect();
        for k in 0..10 {
            out.extend(CORNERS.iter().map(|offset| (k * patches / 10, *offset)));
        }
        out
    }

    /// True when the store and the direct construction both cut the crop and agree on every
    /// byte; false when both refuse it, the store by naming the row.
    fn agree(
        fast: Result<()>,
        ct: &[u8],
        state: &[u8],
        slow: Option<(Vec<u8>, Vec<u8>)>,
        id: &str,
        what: &str,
    ) -> bool {
        match (fast, slow) {
            (Ok(()), Some((slow_ct, slow_state))) => {
                assert!(
                    ct == slow_ct,
                    "CT differs from the direct construction: {what}"
                );
                assert!(
                    state == slow_state,
                    "state differs from the direct construction: {what}"
                );
                true
            }
            (Err(error), None) => {
                let text = format!("{error:#}");
                assert!(
                    text.contains("Unprepared") && text.contains(id),
                    "{what}: the refusal does not name the row: {text}"
                );
                false
            }
            (Ok(()), None) => {
                panic!("the store filled a crop that needs an unprepared tile: {what}")
            }
            (Err(error), Some(_)) => panic!("the store refused a prepared crop: {what}: {error:#}"),
        }
    }

    /// A Studio row as its files give it, read through `ndarray-npy` and indexed one pixel at a
    /// time. Shares no code with the store.
    struct SlowStudio {
        shape: [i64; 2],
        tiles: HashMap<(i64, i64), usize>,
        ct: Array4<u8>,
        labels: Array2<u8>,
        coordinates: Array2<i32>,
    }
    impl SlowStudio {
        fn read(folder: &Path) -> Self {
            let tiles: Array2<i32> = read_npy(folder.join("tiles.npy")).unwrap();
            let labels: Array2<u8> = read_npy(folder.join("labels.npy")).unwrap();
            Self {
                shape: [labels.nrows() as i64, labels.ncols() as i64],
                tiles: tiles
                    .outer_iter()
                    .enumerate()
                    .map(|(k, tile)| ((i64::from(tile[0]), i64::from(tile[1])), k))
                    .collect(),
                ct: read_npy(folder.join("ct-tiles.npy")).unwrap(),
                labels,
                coordinates: read_npy(folder.join("coordinates.npy")).unwrap(),
            }
        }

        /// Mirrors a coordinate at the canvas's first or last pixel until it lies on the canvas.
        fn fold(mut at: i64, extent: i64) -> i64 {
            while at < 0 || at >= extent {
                at = if at < 0 { -at } else { 2 * (extent - 1) - at };
            }
            at
        }

        /// `None` where a pixel needs a tile that was not prepared.
        fn crop(&self, y: i64, x: i64, width: i64) -> Option<(Vec<u8>, Vec<u8>)> {
            let [height, canvas_width] = self.shape;
            let (mut ct, mut state) = (Vec::new(), Vec::new());
            for ys in y..y + width {
                for xs in x..x + width {
                    let (yy, xx) = (Self::fold(ys, height), Self::fold(xs, canvas_width));
                    let tile = *self.tiles.get(&(yy - yy % 512, xx - xx % 512))?;
                    let within = s![tile, (yy % 512) as usize, (xx % 512) as usize, ..];
                    ct.extend(self.ct.slice(within).iter());
                    let on_canvas = (0..height).contains(&ys) && (0..canvas_width).contains(&xs);
                    state.push(if on_canvas {
                        self.labels[[ys as usize, xs as usize]]
                    } else {
                        0
                    });
                }
            }
            Some((ct, state))
        }
    }

    fn decode_tile(chunk: &[u8]) -> Vec<u8> {
        let (mut bytes, mut compressed, mut block) = (0usize, 0usize, 0usize);
        // SAFETY: the chunk holds a Blosc header, which is all the call reads.
        unsafe {
            blosc_src::blosc_cbuffer_sizes(
                chunk.as_ptr().cast(),
                &mut bytes,
                &mut compressed,
                &mut block,
            )
        };
        assert_eq!(compressed, chunk.len(), "the offsets do not bound a chunk");
        let mut out = vec![0u8; bytes];
        // SAFETY: `out` holds the bytes the header declares.
        let written = unsafe {
            blosc_src::blosc_decompress_ctx(
                chunk.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                out.len(),
                1,
            )
        };
        assert_eq!(written as usize, bytes);
        out
    }

    /// An 8-bit grey PNG read row by row.
    fn grey_png(path: &Path) -> (Vec<u8>, [i64; 2]) {
        let mut reader = png::Decoder::new(File::open(path).unwrap())
            .read_info()
            .unwrap();
        let (width, height) = (reader.info().width, reader.info().height);
        assert_eq!(
            (reader.info().color_type, reader.info().bit_depth),
            (png::ColorType::Grayscale, png::BitDepth::Eight)
        );
        let mut values = Vec::new();
        while let Some(row) = reader.next_row().unwrap() {
            values.extend_from_slice(row.data());
        }
        assert_eq!(values.len(), (width * height) as usize);
        (values, [i64::from(height), i64::from(width)])
    }

    /// An atlas row as its files give it: tiles decoded one by one, the PNGs read row by row,
    /// each pixel placed by NumPy's own padding steps. Shares no code with the atlas.
    struct SlowAtlas {
        id: String,
        shape: [i64; 2],
        tiles: HashMap<(i64, i64), Vec<u8>>,
        label: Vec<u8>,
        mask: Vec<u8>,
        coordinates: Vec<[i64; 2]>,
    }
    impl SlowAtlas {
        fn read(folder: &Path) -> Self {
            let meta: Value =
                serde_json::from_str(&std::fs::read_to_string(folder.join("ready.json")).unwrap())
                    .unwrap();
            let shape = [
                meta["shape"][0].as_i64().unwrap(),
                meta["shape"][1].as_i64().unwrap(),
            ];
            let places: Array2<i32> = read_npy(folder.join("tiles.npy")).unwrap();
            let decoded: Vec<Vec<u8>> = if folder.join("ct-tiles.npy").is_file() {
                let plain: Array4<u8> = read_npy(folder.join("ct-tiles.npy")).unwrap();
                plain
                    .outer_iter()
                    .map(|tile| tile.iter().copied().collect())
                    .collect()
            } else {
                let blob = std::fs::read(folder.join("ct-tiles.blosc")).unwrap();
                let offsets: Array1<u64> = read_npy(folder.join("ct-tile-offsets.npy")).unwrap();
                assert_eq!(offsets[offsets.len() - 1] as usize, blob.len());
                offsets
                    .to_vec()
                    .windows(2)
                    .map(|pair| decode_tile(&blob[pair[0] as usize..pair[1] as usize]))
                    .collect()
            };
            assert_eq!(decoded.len(), places.nrows());
            let (label, label_shape) = grey_png(&folder.join("label.png"));
            let (mask, mask_shape) = grey_png(&folder.join("mask.png"));
            assert_eq!((label_shape, mask_shape), (shape, shape));
            let coordinates: Array2<i32> = read_npy(folder.join("coordinates.npy")).unwrap();
            Self {
                id: meta["id"].as_str().unwrap().to_string(),
                shape,
                tiles: places
                    .outer_iter()
                    .zip(decoded)
                    .map(|(place, tile)| ((i64::from(place[0]), i64::from(place[1])), tile))
                    .collect(),
                label,
                mask,
                coordinates: coordinates
                    .outer_iter()
                    .map(|pair| [i64::from(pair[0]), i64::from(pair[1])])
                    .collect(),
            }
        }

        /// `np.pad(mode='reflect')` along one axis of `length` elements, as index positions:
        /// NumPy 2.4.6 `_arraypad_impl.py`, the `reflect` branch of `pad` and
        /// `_set_reflect_both` with `method='even'`, statement for statement.
        fn padded(length: usize, left: usize, right: usize) -> Vec<usize> {
            let total = left + length + right;
            let mut padded = vec![usize::MAX; total];
            for (k, slot) in padded[left..left + length].iter_mut().enumerate() {
                *slot = k;
            }
            if length == 1 {
                padded.fill(0);
                return padded;
            }
            let (mut left_pad, mut right_pad) = (left, right);
            while left_pad > 0 || right_pad > 0 {
                let mut old_length = total - right_pad - left_pad;
                old_length = (old_length - 1) / (length - 1) * (length - 1) + 1;
                old_length -= 1;
                if left_pad > 0 {
                    let chunk_length = old_length.min(left_pad);
                    let stop = left_pad;
                    let start = stop + chunk_length;
                    let chunk: Vec<usize> = (stop + 1..=start).rev().map(|at| padded[at]).collect();
                    padded[left_pad - chunk_length..left_pad].copy_from_slice(&chunk);
                    left_pad -= chunk_length;
                }
                if right_pad > 0 {
                    let chunk_length = old_length.min(right_pad);
                    let start = total - right_pad - 2;
                    let chunk: Vec<usize> = (0..chunk_length).map(|k| padded[start - k]).collect();
                    let at = total - right_pad;
                    padded[at..at + chunk_length].copy_from_slice(&chunk);
                    right_pad -= chunk_length;
                }
            }
            padded
        }

        /// `multiscroll_data.categorical` at one canvas pixel, in the reference's own steps.
        fn state_at(&self, y: i64, x: i64) -> u8 {
            let at = (y * self.shape[1] + x) as usize;
            let (label, valid) = (self.label[at], self.mask[at] > 0);
            let mut state = 0;
            if valid && label <= 64 {
                state = 1;
            }
            if valid && label >= 128 {
                state = 2;
            }
            state
        }

        /// `HostAtlas.crop`: `None` where the crop's part on the canvas needs a tile that was
        /// not prepared.
        fn crop(&self, y: i64, x: i64, width: i64) -> Option<(Vec<u8>, Vec<u8>)> {
            let [height, canvas_width] = self.shape;
            let (y1, y2) = (y.max(0), (y + width).min(height));
            let (x1, x2) = (x.max(0), (x + width).min(canvas_width));
            let rows = Self::padded(
                (y2 - y1) as usize,
                (-y).max(0) as usize,
                (y + width - height).max(0) as usize,
            );
            let columns = Self::padded(
                (x2 - x1) as usize,
                (-x).max(0) as usize,
                (x + width - canvas_width).max(0) as usize,
            );
            let (mut ct, mut state) = (Vec::new(), Vec::new());
            for (i, row) in rows.iter().enumerate() {
                for (j, column) in columns.iter().enumerate() {
                    let (yy, xx) = (y1 + *row as i64, x1 + *column as i64);
                    let tile = self.tiles.get(&(yy / 128 * 128, xx / 128 * 128))?;
                    let within = ((yy % 128) * 128 + xx % 128) as usize * 16;
                    ct.extend_from_slice(&tile[within..within + 16]);
                    let (ys, xs) = (y + i as i64, x + j as i64);
                    let on_canvas = (0..height).contains(&ys) && (0..canvas_width).contains(&xs);
                    state.push(if on_canvas { self.state_at(ys, xs) } else { 0 });
                }
            }
            Some((ct, state))
        }
    }

    /// Compares the store with the direct construction at every probe of a row.
    fn probe_studio(store: &StudioStore, row: usize, slow: &SlowStudio, seed: u64) -> Tally {
        let id = store.rows().nth(row).unwrap().id.clone();
        let mut tally = Tally::default();
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);
        for (y, x) in probes(slow.shape, 224, 512, seed, 150) {
            ct.fill(0xAA);
            state.fill(0xAA);
            let fast = store.crop(row, y, x, CONTEXT, &mut ct, &mut state);
            let what = format!("row {id}, 224 px at ({y}, {x})");
            if agree(fast, &ct, &state, slow.crop(y, x, 224), &id, &what) {
                tally.note(y, x, 224, slow.shape, 512);
            } else {
                tally.refused_by_both += 1;
            }
        }
        tally
    }

    /// Compares the training crops of seeded entries of a training row, cut through the entry
    /// tables, with the direct construction at the position `entry-to-patch.npy` and
    /// `coordinates.npy` give when read through `ndarray-npy`.
    fn train_studio(
        store: &StudioStore,
        folder: &Path,
        first_entry: usize,
        slow: &SlowStudio,
        seed: u64,
        tally: &mut Tally,
    ) {
        let entry_to_patch: Array1<i64> = read_npy(folder.join("entry-to-patch.npy")).unwrap();
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);
        // Seeded entries, then one entry of every patch whose crops can leave the canvas, at
        // the four extreme offsets.
        let mut list = examples(entry_to_patch.len(), seed);
        let mut seen = HashSet::new();
        for (k, &patch) in entry_to_patch.iter().enumerate() {
            let y = i64::from(slow.coordinates[[patch as usize, 0]]);
            let x = i64::from(slow.coordinates[[patch as usize, 1]]);
            if leaves(y, x, slow.shape) && seen.insert(patch) {
                list.extend(CORNERS.iter().map(|offset| (k, *offset)));
            }
        }
        for (k, offset) in list {
            let patch = entry_to_patch[k] as usize;
            let y = i64::from(slow.coordinates[[patch, 0]]) - 112 + offset[0];
            let x = i64::from(slow.coordinates[[patch, 1]]) - 112 + offset[1];
            ct.fill(0xAA);
            state.fill(0xAA);
            let fast = store.training_crop(first_entry + k, offset, &mut ct, &mut state);
            let what = format!("entry {} offset {offset:?}", first_entry + k);
            assert!(
                agree(fast, &ct, &state, slow.crop(y, x, 224), "", &what),
                "a training crop was refused: {what}"
            );
            tally.note(y, x, 224, slow.shape, 512);
            tally.training_off_canvas += usize::from(off_canvas(y, x, slow.shape));
        }
    }

    /// Compares the atlas with the direct construction at every probe of a row and, where
    /// `train` says every patch of the row has its context prepared, at seeded training
    /// examples of it.
    fn probe_atlas(atlas: &Atlas, row: usize, slow: &SlowAtlas, seed: u64, train: bool) -> Tally {
        let mut tally = Tally::default();
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);
        for (y, x) in probes(slow.shape, 224, 128, seed, 150) {
            ct.fill(0xAA);
            state.fill(0xAA);
            let fast = atlas.crop(row, y, x, CONTEXT, &mut ct, &mut state);
            let what = format!("row {}, 224 px at ({y}, {x})", slow.id);
            if agree(fast, &ct, &state, slow.crop(y, x, 224), &slow.id, &what) {
                tally.note(y, x, 224, slow.shape, 128);
            } else {
                tally.refused_by_both += 1;
            }
        }
        if !train {
            return tally;
        }
        // Seeded patches, then every patch whose crops can leave the canvas, at the four
        // extreme offsets.
        let mut list = examples(slow.coordinates.len(), seed + 1);
        for (index, &[y, x]) in slow.coordinates.iter().enumerate() {
            if leaves(y, x, slow.shape) {
                list.extend(CORNERS.iter().map(|offset| (index, *offset)));
            }
        }
        for (index, offset) in list {
            let [y, x] = slow.coordinates[index];
            let (y, x) = (y - 112 + offset[0], x - 112 + offset[1]);
            ct.fill(0xAA);
            state.fill(0xAA);
            let item = AtlasItem {
                patch: Patch { row, index },
                offset,
            };
            let fast = atlas.training_crop(item, &mut ct, &mut state);
            let what = format!("row {}, patch {index} offset {offset:?}", slow.id);
            assert!(
                agree(fast, &ct, &state, slow.crop(y, x, 224), &slow.id, &what),
                "a training crop was refused: {what}"
            );
            tally.note(y, x, 224, slow.shape, 128);
            tally.training_off_canvas += usize::from(off_canvas(y, x, slow.shape));
        }
        tally
    }

    fn sample_doc() -> StudioDoc {
        let path = samples()
            .join("release")
            .join(STUDIO_FOLDER)
            .join("data.json");
        StudioDoc::read(&path).unwrap()
    }

    fn sample_store() -> &'static StudioStore {
        static STORE: OnceLock<StudioStore> = OnceLock::new();
        STORE.get_or_init(|| {
            let (only, doc, clock) = (
                [VALIDATION, TRAINING],
                sample_doc(),
                std::time::Instant::now(),
            );
            let store =
                StudioStore::open(&samples().join("release"), &doc, Some(&only), 2).unwrap();
            eprintln!(
                "TIME Studio open, {} bytes of tiles on 2 threads: {:?}",
                store.bytes(),
                clock.elapsed()
            );
            store
        })
    }

    fn sample_folders() -> Vec<PathBuf> {
        EXPANDED
            .iter()
            .map(|row| samples().join("expanded9/prepared").join(row))
            .collect()
    }

    fn sample_atlas() -> &'static Atlas {
        static ATLAS: OnceLock<Atlas> = OnceLock::new();
        ATLAS.get_or_init(|| {
            let clock = std::time::Instant::now();
            let atlas = Atlas::open(&sample_folders(), 6).unwrap();
            eprintln!(
                "TIME atlas open, {} bytes of tiles on 6 threads: {:?}",
                atlas.bytes(),
                clock.elapsed()
            );
            atlas
        })
    }

    fn write_png(
        path: &Path,
        shape: [usize; 2],
        color: png::ColorType,
        depth: png::BitDepth,
        data: &[u8],
    ) {
        let file = BufWriter::new(File::create(path).unwrap());
        let mut encoder = png::Encoder::new(file, shape[1] as u32, shape[0] as u32);
        encoder.set_color(color);
        encoder.set_depth(depth);
        if color == png::ColorType::Indexed {
            encoder.set_palette(vec![0, 0, 0, 255, 255, 255]);
        }
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(data).unwrap();
    }

    fn blosc(bytes: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; bytes.len() + blosc_src::BLOSC_MAX_OVERHEAD as usize];
        // SAFETY: source and destination are described by their own lengths.
        let written = unsafe {
            blosc_src::blosc_compress_ctx(
                1,
                1,
                1,
                bytes.len(),
                bytes.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                out.len(),
                c"zstd".as_ptr(),
                0,
                1,
            )
        };
        assert!(written > 0);
        out.truncate(written as usize);
        out
    }

    fn every_tile(shape: [usize; 2], tile: usize) -> Vec<[i32; 2]> {
        let mut tiles = Vec::new();
        for y in (0..shape[0]).step_by(tile) {
            tiles.extend((0..shape[1]).step_by(tile).map(|x| [y as i32, x as i32]));
        }
        tiles
    }

    fn pairs(values: &[[i32; 2]]) -> Array2<i32> {
        Array2::from_shape_vec((values.len(), 2), values.concat()).unwrap()
    }

    /// A row of random bytes, written in either store's layout.
    struct Fixture {
        id: &'static str,
        scroll: &'static str,
        role: Option<&'static str>,
        shape: [usize; 2],
        tiles: Vec<[i32; 2]>,
        coordinates: Vec<[i32; 2]>,
        seed: u64,
    }
    impl Fixture {
        /// Writes the row under `root` in the release's Studio layout and returns its entry of
        /// `segments`. Every patch has two entries, in a mixed order.
        fn write_studio(&self, root: &Path, entry_offset: usize) -> Value {
            let folder = root.join(STUDIO_FOLDER).join("prepared").join(self.id);
            std::fs::create_dir_all(&folder).unwrap();
            let (n, [height, width]) = (self.tiles.len(), self.shape);
            let ct = random_bytes(n * 512 * 512 * 16, self.seed);
            let labels: Vec<u8> = random_bytes(height * width, self.seed + 1)
                .iter()
                .map(|byte| byte % 3)
                .collect();
            let patches = self.coordinates.len();
            let entry_to_patch: Vec<i64> = (0..2 * patches)
                .map(|k| ((k * 7 + 3) % patches) as i64)
                .collect();
            write_npy(folder.join("tiles.npy"), &pairs(&self.tiles)).unwrap();
            write_npy(
                folder.join("ct-tiles.npy"),
                &Array4::from_shape_vec((n, 512, 512, 16), ct).unwrap(),
            )
            .unwrap();
            write_npy(
                folder.join("labels.npy"),
                &Array2::from_shape_vec((height, width), labels).unwrap(),
            )
            .unwrap();
            write_npy(folder.join("coordinates.npy"), &pairs(&self.coordinates)).unwrap();
            write_npy(
                folder.join("entry-to-patch.npy"),
                &Array1::from(entry_to_patch),
            )
            .unwrap();
            json!({
                "id": self.id, "scroll": self.scroll, "role": self.role.unwrap(),
                "samples": 2 * patches, "shape": self.shape, "tiles": n,
                "folder": format!("/home/ubuntu/{STUDIO_FOLDER}/prepared/{}", self.id),
                "entry_offset": entry_offset,
            })
        }

        /// Writes the row as a prepared-row folder of the atlas, with Blosc tiles or, when
        /// `plain`, with `ct-tiles.npy`. Labels and masks take the values around each bound.
        fn write_atlas(&self, parent: &Path, plain: bool) -> PathBuf {
            let folder = parent.join(self.id);
            std::fs::create_dir_all(&folder).unwrap();
            let (n, [height, width]) = (self.tiles.len(), self.shape);
            let ct = random_bytes(n * ATLAS_TILE_CT, self.seed);
            let pick = |values: &[u8], seed: u64| -> Vec<u8> {
                random_bytes(height * width, seed)
                    .iter()
                    .map(|byte| values[usize::from(*byte) % values.len()])
                    .collect()
            };
            let label = pick(&[0, 1, 64, 65, 100, 127, 128, 200, 255], self.seed + 1);
            let mask = pick(&[0, 0, 1, 128, 255], self.seed + 2);
            let mut meta = json!({
                "id": self.id, "scroll": self.scroll, "shape": self.shape,
                "samples": self.coordinates.len(), "status": "complete",
            });
            if let Some(role) = self.role {
                meta["role"] = json!(role);
            }
            std::fs::write(folder.join("ready.json"), meta.to_string()).unwrap();
            write_npy(folder.join("tiles.npy"), &pairs(&self.tiles)).unwrap();
            write_npy(folder.join("coordinates.npy"), &pairs(&self.coordinates)).unwrap();
            let (grey, eight) = (png::ColorType::Grayscale, png::BitDepth::Eight);
            write_png(&folder.join("label.png"), self.shape, grey, eight, &label);
            write_png(&folder.join("mask.png"), self.shape, grey, eight, &mask);
            if plain {
                let tiles = Array4::from_shape_vec((n, 128, 128, 16), ct).unwrap();
                write_npy(folder.join("ct-tiles.npy"), &tiles).unwrap();
            } else {
                let (mut blob, mut offsets) = (Vec::new(), vec![0u64]);
                for tile in ct.as_chunks::<ATLAS_TILE_CT>().0 {
                    blob.extend(blosc(tile));
                    offsets.push(blob.len() as u64);
                }
                std::fs::write(folder.join("ct-tiles.blosc"), blob).unwrap();
                write_npy(folder.join("ct-tile-offsets.npy"), &Array1::from(offsets)).unwrap();
            }
            folder
        }
    }

    fn copy_row(from: &Path, to: &Path) -> PathBuf {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
        to.to_path_buf()
    }

    /// The index in `tiles.npy` of the tile at each position of a block of a row's grid, row
    /// after row. Every tile of the block must have been prepared.
    fn block(
        tiles: &Array2<i32>,
        tile: usize,
        rows: &Range<usize>,
        columns: &Range<usize>,
    ) -> Vec<usize> {
        let mut picked = Vec::new();
        for row in rows.clone() {
            for column in columns.clone() {
                let at = [(row * tile) as i32, (column * tile) as i32];
                let found = tiles
                    .outer_iter()
                    .position(|place| place[0] == at[0] && place[1] == at[1]);
                picked.push(found.expect("every tile of the block is prepared"));
            }
        }
        picked
    }

    /// The canvas of a window over a block of whole tiles: the block less 37 px at the bottom
    /// and the right, so that those edges fall inside a tile as a real canvas's do.
    fn window_shape(tile: usize, rows: &Range<usize>, columns: &Range<usize>) -> [usize; 2] {
        [rows.len() * tile - 37, columns.len() * tile - 37]
    }

    /// Writes a window of a real Studio row as a row of its own: a fully prepared block of its
    /// tiles and the labels under them. The real rows prepared no tile at some of their canvas
    /// edges; a window has real CT and labels at all four. Returns its entry of `segments`.
    fn studio_window(
        from: &Path,
        root: &Path,
        id: &str,
        rows: Range<usize>,
        columns: Range<usize>,
        entry: usize,
    ) -> Value {
        let tiles: Array2<i32> = read_npy(from.join("tiles.npy")).unwrap();
        let ct: Array4<u8> = read_npy(from.join("ct-tiles.npy")).unwrap();
        let labels: Array2<u8> = read_npy(from.join("labels.npy")).unwrap();
        let shape = window_shape(512, &rows, &columns);
        let (top, left) = (rows.start * 512, columns.start * 512);
        let folder = root.join(STUDIO_FOLDER).join("prepared").join(id);
        std::fs::create_dir_all(&folder).unwrap();
        let picked = ct.select(Axis(0), &block(&tiles, 512, &rows, &columns));
        let under = labels.slice(s![top..top + shape[0], left..left + shape[1]]);
        write_npy(folder.join("tiles.npy"), &pairs(&every_tile(shape, 512))).unwrap();
        write_npy(folder.join("ct-tiles.npy"), &picked).unwrap();
        write_npy(folder.join("labels.npy"), &under).unwrap();
        write_npy(folder.join("coordinates.npy"), &pairs(&[[0, 0]])).unwrap();
        write_npy(folder.join("entry-to-patch.npy"), &Array1::from(vec![0i64])).unwrap();
        json!({
            "id": id, "scroll": "PHerc0814", "role": "train", "samples": 1, "shape": shape,
            "tiles": rows.len() * columns.len(), "entry_offset": entry,
            "folder": format!("/home/ubuntu/{STUDIO_FOLDER}/prepared/{id}"),
        })
    }

    /// Writes a window of a real atlas row as a row of its own: a fully prepared block of its
    /// Blosc tiles, byte for byte, and the label and mask under them.
    fn atlas_window(
        from: &Path,
        parent: &Path,
        id: &str,
        rows: Range<usize>,
        columns: Range<usize>,
    ) -> PathBuf {
        let tiles: Array2<i32> = read_npy(from.join("tiles.npy")).unwrap();
        let blob = std::fs::read(from.join("ct-tiles.blosc")).unwrap();
        let offsets: Array1<u64> = read_npy(from.join("ct-tile-offsets.npy")).unwrap();
        let shape = window_shape(128, &rows, &columns);
        let (top, left) = (rows.start * 128, columns.start * 128);
        let folder = parent.join(id);
        std::fs::create_dir_all(&folder).unwrap();
        let (mut chunks, mut ends) = (Vec::new(), vec![0u64]);
        for k in block(&tiles, 128, &rows, &columns) {
            chunks.extend_from_slice(&blob[offsets[k] as usize..offsets[k + 1] as usize]);
            ends.push(chunks.len() as u64);
        }
        std::fs::write(folder.join("ct-tiles.blosc"), chunks).unwrap();
        write_npy(folder.join("ct-tile-offsets.npy"), &Array1::from(ends)).unwrap();
        write_npy(folder.join("tiles.npy"), &pairs(&every_tile(shape, 128))).unwrap();
        write_npy(folder.join("coordinates.npy"), &pairs(&[[0, 0]])).unwrap();
        for name in ["label.png", "mask.png"] {
            let (canvas, [_, width]) = grey_png(&from.join(name));
            let under: Vec<u8> = (top..top + shape[0])
                .flat_map(|y| {
                    let at = y * width as usize + left;
                    canvas[at..at + shape[1]].to_vec()
                })
                .collect();
            let (grey, eight) = (png::ColorType::Grayscale, png::BitDepth::Eight);
            write_png(&folder.join(name), shape, grey, eight, &under);
        }
        let meta = json!({
            "id": id, "scroll": "S1", "role": "train", "shape": shape, "samples": 1,
            "status": "complete",
        });
        std::fs::write(folder.join("ready.json"), meta.to_string()).unwrap();
        folder
    }

    #[test]
    fn categorical_state_covers_every_branch() {
        // Hand-made: each label against a mask of 0, 1 and 255.
        let labels = [0u8, 1, 63, 64, 65, 96, 127, 128, 129, 200, 255];
        let expected_where_valid = [1u8, 1, 1, 1, 0, 0, 0, 2, 2, 2, 2];
        for (label, expected) in labels.into_iter().zip(expected_where_valid) {
            assert_eq!(categorical(label, 0), 0, "label {label} outside the mask");
            assert_eq!(categorical(label, 1), expected, "label {label}, mask 1");
            assert_eq!(categorical(label, 255), expected, "label {label}, mask 255");
        }
        // Every label and mask against the reference's two array statements.
        for label in 0..=255u8 {
            for mask in 0..=255u8 {
                let mut state = 0;
                if mask > 0 && label <= 64 {
                    state = 1;
                }
                if mask > 0 && label >= 128 {
                    state = 2;
                }
                assert_eq!(categorical(label, mask), state);
            }
        }
    }

    #[test]
    fn fetched_samples_are_the_hashed_ones() {
        let root = samples();
        let listing = std::fs::read_to_string(root.join("fetched.tsv")).unwrap();
        let mut files = 0;
        for line in listing.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            let [url, bytes, hash] = fields[..] else {
                panic!("fetched.tsv has a line that is not URL, bytes, SHA-256: {line}")
            };
            let path = if url.starts_with("local-copy:") {
                root.join("release/studio-multiscroll-cpt-20261023/mixture.json")
            } else {
                let (dataset, rest) = url.split_once("/resolve/").unwrap();
                let file = rest.split_once('/').unwrap().1;
                let folder = if dataset.ends_with("vesuvius-expanded9-training-data") {
                    "expanded9"
                } else {
                    assert!(dataset.ends_with("vesuvius-814-841-9b-studio-training-data"));
                    "release"
                };
                root.join(folder).join(file)
            };
            let content = std::fs::read(&path).unwrap();
            assert_eq!(content.len().to_string(), bytes, "{}", path.display());
            let digest: String = Sha256::digest(&content)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            assert_eq!(digest, hash, "{}", path.display());
            files += 1;
        }
        assert_eq!(files, 33);
    }

    #[test]
    fn npy_reader_reads_every_integer_kind_and_refuses_the_rest() {
        let folder = scratch("npy");
        let path = folder.join("a.npy");
        let read = |path: &Path| Npy::open(path).and_then(|mut npy| npy.integers());

        write_npy(&path, &Array1::from(vec![i64::MIN, -1, 0, i64::MAX])).unwrap();
        assert_eq!(read(&path).unwrap(), [i64::MIN, -1, 0, i64::MAX]);
        write_npy(&path, &Array1::from(vec![i32::MIN, -1, 0, i32::MAX])).unwrap();
        assert_eq!(read(&path).unwrap(), [-2_147_483_648, -1, 0, 2_147_483_647]);
        write_npy(&path, &Array1::from(vec![i16::MIN, -1, 0, i16::MAX])).unwrap();
        assert_eq!(read(&path).unwrap(), [-32_768, -1, 0, 32_767]);
        write_npy(&path, &Array1::from(vec![i8::MIN, -1, 0, i8::MAX])).unwrap();
        assert_eq!(read(&path).unwrap(), [-128, -1, 0, 127]);
        write_npy(&path, &Array1::from(vec![0u64, 7, i64::MAX as u64])).unwrap();
        assert_eq!(read(&path).unwrap(), [0, 7, i64::MAX]);
        write_npy(&path, &Array1::from(vec![0u32, 7, u32::MAX])).unwrap();
        assert_eq!(read(&path).unwrap(), [0, 7, 4_294_967_295]);
        write_npy(&path, &Array1::from(vec![0u16, 7, u16::MAX])).unwrap();
        assert_eq!(read(&path).unwrap(), [0, 7, 65_535]);
        write_npy(&path, &Array1::from(vec![0u8, 7, u8::MAX])).unwrap();
        assert_eq!(read(&path).unwrap(), [0, 7, 255]);

        // Shapes, and a part of a uint8 array.
        write_npy(&path, &pairs(&[[1, 2], [3, 4], [5, 6]])).unwrap();
        assert_eq!(read_pairs(&path).unwrap(), [[1, 2], [3, 4], [5, 6]]);
        assert!(message(read_vector(&path).map(|_| ())).contains("not [n]"));
        let bytes = Array2::from_shape_vec((3, 4), (0u8..12).collect()).unwrap();
        write_npy(&path, &bytes).unwrap();
        let mut npy = Npy::open(&path).unwrap();
        assert_eq!((npy.element, npy.shape.clone()), (Element::U1, vec![3, 4]));
        let mut part = [0u8; 5];
        npy.bytes(6, &mut part).unwrap();
        assert_eq!(part, [6, 7, 8, 9, 10]);
        assert!(npy.bytes(8, &mut part).is_err());
        assert!(message(read_pairs(&path).map(|_| ())).contains("not [n, 2]"));

        // Refused: a value above 2^63, floats, Fortran order, a file cut short.
        write_npy(&path, &Array1::from(vec![u64::MAX])).unwrap();
        assert!(message(read(&path).map(|_| ())).contains("above 2^63"));
        write_npy(&path, &Array1::from(vec![1f32, 2.])).unwrap();
        assert!(message(Npy::open(&path).map(|_| ())).contains("not little-endian integers"));
        let fortran = Array2::from_shape_vec((2, 3).f(), (0u8..6).collect()).unwrap();
        write_npy(&path, &fortran).unwrap();
        assert!(message(Npy::open(&path).map(|_| ())).contains("Fortran order"));
        write_npy(&path, &bytes).unwrap();
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..whole.len() - 1]).unwrap();
        let cut = message(Npy::open(&path).map(|_| ()));
        assert!(
            cut.contains("a.npy") && cut.contains("where its header declares"),
            "{cut}"
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn png_reader_takes_the_first_channel_and_refuses_rescaled_kinds() {
        use png::{BitDepth, ColorType};
        let folder = scratch("png");
        let path = folder.join("canvas.png");
        let values = [0u8, 64, 65, 127, 128, 255];
        let with = |extra: &[u8]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| std::iter::once(*value).chain(extra.iter().copied()))
                .collect()
        };
        write_png(
            &path,
            [2, 3],
            ColorType::Grayscale,
            BitDepth::Eight,
            &values,
        );
        assert_eq!(read_png(&path).unwrap(), (values.to_vec(), [2, 3]));
        write_png(
            &path,
            [3, 2],
            ColorType::Grayscale,
            BitDepth::Eight,
            &values,
        );
        assert_eq!(read_png(&path).unwrap(), (values.to_vec(), [3, 2]));
        write_png(
            &path,
            [2, 3],
            ColorType::GrayscaleAlpha,
            BitDepth::Eight,
            &with(&[9]),
        );
        assert_eq!(read_png(&path).unwrap(), (values.to_vec(), [2, 3]));
        write_png(
            &path,
            [2, 3],
            ColorType::Rgb,
            BitDepth::Eight,
            &with(&[9, 200]),
        );
        assert_eq!(read_png(&path).unwrap(), (values.to_vec(), [2, 3]));
        write_png(
            &path,
            [2, 3],
            ColorType::Rgba,
            BitDepth::Eight,
            &with(&[9, 200, 31]),
        );
        assert_eq!(read_png(&path).unwrap(), (values.to_vec(), [2, 3]));
        // 16-bit grey, big endian: 64, 65, 256, 255, 65535, 0. Values above 255 saturate.
        let wide = [0, 64, 0, 65, 1, 0, 0, 255, 255, 255, 0, 0];
        write_png(
            &path,
            [2, 3],
            ColorType::Grayscale,
            BitDepth::Sixteen,
            &wide,
        );
        assert_eq!(
            read_png(&path).unwrap(),
            (vec![64, 65, 255, 255, 255, 0], [2, 3])
        );
        // 1-bit grey, each row packed from the high bit: 1 0 1 / 0 1 1.
        let bits = [0b1010_0000, 0b0110_0000];
        write_png(&path, [2, 3], ColorType::Grayscale, BitDepth::One, &bits);
        assert_eq!(read_png(&path).unwrap(), (vec![1, 0, 1, 0, 1, 1], [2, 3]));

        write_png(
            &path,
            [2, 3],
            ColorType::Indexed,
            BitDepth::Eight,
            &[0, 1, 0, 1, 1, 0],
        );
        let refused = message(read_png(&path).map(|_| ()));
        assert!(
            refused.contains("canvas.png") && refused.contains("Indexed"),
            "{refused}"
        );
        write_png(&path, [1, 2], ColorType::Grayscale, BitDepth::Four, &[0x1F]);
        assert!(message(read_png(&path).map(|_| ())).contains("Four"));
        std::fs::write(&path, b"not a png").unwrap();
        assert!(message(read_png(&path).map(|_| ())).contains("is not a PNG"));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn studio_crops_of_the_sample_rows_equal_a_direct_construction() {
        let (store, doc) = (sample_store(), sample_doc());
        let prepared = samples()
            .join("release")
            .join(STUDIO_FOLDER)
            .join("prepared");
        assert_eq!(store.training_entries(), 424_425);
        assert_eq!(store.bytes(), (22 + 28) * 512 * 512 * 17);
        let index_of = |id: &str| store.rows().position(|row| row.id == id).unwrap();
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);

        // The training row: probes anywhere, then crops through the entry tables.
        let row = doc.rows.iter().find(|row| row.id == TRAINING).unwrap();
        assert_eq!(
            row.entries,
            168_392..170_604,
            "data.json: entry_offset 168392, samples 2212"
        );
        let slow = SlowStudio::read(&prepared.join(TRAINING));
        let mut tally = probe_studio(store, index_of(TRAINING), &slow, 814);
        train_studio(
            store,
            &prepared.join(TRAINING),
            row.entries.start,
            &slow,
            8140,
            &mut tally,
        );
        eprintln!("CROPS {TRAINING} {:?}: {tally:?}", slow.shape);
        assert!(tally.compared >= 200 && tally.across_tile_joins >= 50);
        // Ten patches of the row lie within 112 px of its top or left edge.
        assert!(tally.training_off_canvas >= 10);
        // Every entry of the row can be cut at the four extreme offsets, and names its scroll.
        for entry in row.entries.clone() {
            assert_eq!(store.entry_scroll(entry).unwrap(), "PHerc0814");
            for offset in CORNERS {
                store
                    .training_crop(entry, offset, &mut ct, &mut state)
                    .unwrap();
            }
        }
        // An entry of a row that was not opened is refused, and so is one past the tables.
        assert!(
            message(store.training_crop(0, [0, 0], &mut ct, &mut state)).contains("not opened")
        );
        assert!(
            store
                .training_crop(424_425, [0, 0], &mut ct, &mut state)
                .is_err()
        );

        // A batch on threads equals the crops one by one.
        let items: Vec<StudioItem> = examples(row.samples, 77)[..64]
            .iter()
            .map(|(k, offset)| StudioItem {
                entry: row.entries.start + k,
                offset: *offset,
            })
            .collect();
        let (mut batch_ct, mut batch_state) =
            (vec![0u8; 64 * CONTEXT_CT], vec![0u8; 64 * CONTEXT_STATE]);
        let clock = std::time::Instant::now();
        store
            .fill(&items, &mut batch_ct, &mut batch_state, 4)
            .unwrap();
        eprintln!(
            "TIME Studio fill, 64 crops on 4 threads: {:?}",
            clock.elapsed()
        );
        for (k, item) in items.iter().enumerate() {
            store
                .training_crop(item.entry, item.offset, &mut ct, &mut state)
                .unwrap();
            assert!(ct == batch_ct[k * CONTEXT_CT..(k + 1) * CONTEXT_CT]);
            assert!(state == batch_state[k * CONTEXT_STATE..(k + 1) * CONTEXT_STATE]);
        }

        // The validation row: probes anywhere, then its own 128 px crops in batches of 16.
        let slow = SlowStudio::read(&prepared.join(VALIDATION));
        let mut tally = probe_studio(store, index_of(VALIDATION), &slow, 841);
        let coordinates = store.validation_coords().unwrap();
        assert_eq!(coordinates.len(), 1334);
        for (k, &[y, x]) in coordinates.iter().enumerate() {
            let read = [
                i64::from(slow.coordinates[[k, 0]]),
                i64::from(slow.coordinates[[k, 1]]),
            ];
            assert_eq!([y, x], read);
        }
        let (window_ct, window_state) = (WINDOW * WINDOW * PLANES, WINDOW * WINDOW);
        let (mut ct, mut state) = (vec![0u8; 16 * window_ct], vec![0u8; 16 * window_state]);
        let mut rng = StdRng::seed_from_u64(8410);
        let mut starts: Vec<usize> = (0..12)
            .map(|_| rng.gen_range(0..=1318u64) as usize)
            .collect();
        starts.extend([0, 1318]);
        for start in starts {
            ct.fill(0xAA);
            state.fill(0xAA);
            store
                .validation_batch(start, &mut ct, &mut state, 4)
                .unwrap();
            for k in 0..16 {
                let [y, x] = coordinates[start + k];
                let (slow_ct, slow_state) = slow.crop(y, x, 128).unwrap();
                assert!(
                    ct[k * window_ct..(k + 1) * window_ct] == slow_ct,
                    "validation patch {}",
                    start + k
                );
                assert!(state[k * window_state..(k + 1) * window_state] == slow_state);
                tally.note(y, x, 128, slow.shape, 512);
            }
        }
        eprintln!("CROPS {VALIDATION} {:?}: {tally:?}", slow.shape);
        assert!(tally.compared >= 200 && tally.across_tile_joins >= 50);
        // Every validation patch can be cut; a batch past the last one is refused.
        for start in (0..1334).step_by(16) {
            let count = 16.min(1334 - start);
            let (ct, state) = (
                &mut ct[..count * window_ct],
                &mut state[..count * window_state],
            );
            store.validation_batch(start, ct, state, 4).unwrap();
        }
        assert!(
            store
                .validation_batch(1319, &mut ct, &mut state, 4)
                .is_err()
        );

        // Neither row prepared a tile on its right edge, so no crop of theirs crosses it. A
        // window of each (a fully prepared block of its tiles, as a canvas of its own) has
        // real CT and labels at all four edges and corners.
        let root = scratch("studio-windows");
        let segments = [
            studio_window(&prepared.join(TRAINING), &root, "window-814", 0..4, 0..5, 0),
            studio_window(
                &prepared.join(VALIDATION),
                &root,
                "window-841",
                0..5,
                0..5,
                1,
            ),
        ];
        let text = json!({
            "status": "complete", "validation_id": "none", "training_entries": 2,
            "entry_counts": {"PHerc0814": 2}, "segments": segments,
        })
        .to_string();
        let windows = StudioStore::open(&root, &StudioDoc::parse(&text).unwrap(), None, 2).unwrap();
        for (row, id) in ["window-814", "window-841"].into_iter().enumerate() {
            let slow = SlowStudio::read(&root.join(STUDIO_FOLDER).join("prepared").join(id));
            let tally = probe_studio(&windows, row, &slow, 300 + row as u64);
            eprintln!("CROPS {id} {:?}: {tally:?}", slow.shape);
            assert!(tally.every_edge_and_corner() && tally.refused_by_both == 0);
            assert!(tally.compared >= 200 && tally.across_tile_joins >= 50);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn studio_crops_reach_every_edge_and_corner_of_a_fully_prepared_canvas() {
        let root = scratch("studio");
        let full = Fixture {
            id: "full",
            scroll: "PHerc0814",
            role: Some("train"),
            shape: [700, 1100],
            tiles: every_tile([700, 1100], 512),
            // Patches in the four canvas corners: their extreme offsets start 112 px off it.
            coordinates: vec![[0, 0], [572, 972], [0, 972], [572, 0], [300, 500]],
            seed: 1,
        };
        let holes = Fixture {
            id: "holes",
            scroll: "PHerc0841",
            role: Some("train"),
            shape: [1100, 1100],
            tiles: every_tile([1100, 1100], 512)
                .into_iter()
                .filter(|tile| *tile != [512, 512] && *tile != [1024, 1024])
                .collect(),
            coordinates: vec![[150, 150]],
            seed: 2,
        };
        let tiny = Fixture {
            id: "tiny",
            scroll: "PHerc0841",
            role: Some("validation"),
            shape: [150, 180],
            tiles: every_tile([150, 180], 512),
            coordinates: vec![[0, 0], [22, 52], [11, 7]],
            seed: 3,
        };
        let mut segments = vec![full.write_studio(&root, 0), holes.write_studio(&root, 10)];
        segments.push(tiny.write_studio(&root, 0));
        segments.push(json!({"id": "empty", "scroll": "PHerc0841", "role": "train", "samples": 0, "shape": null}));
        let text = json!({
            "status": "complete", "validation_id": "tiny", "training_entries": 12,
            "entry_counts": {"PHerc0814": 10, "PHerc0841": 2}, "segments": segments,
        })
        .to_string();
        let doc = StudioDoc::parse(&text).unwrap();
        assert_eq!(doc.rows.len(), 3, "a row without samples is left out");
        let store = StudioStore::open(&root, &doc, None, 3).unwrap();
        assert_eq!(store.bytes(), (6 + 7 + 1) * 512 * 512 * 17);
        let prepared = root.join(STUDIO_FOLDER).join("prepared");
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);

        // Every tile prepared: all four edges and all four corners are cut and compared.
        let slow = SlowStudio::read(&prepared.join("full"));
        let mut tally = probe_studio(&store, 0, &slow, 11);
        train_studio(&store, &prepared.join("full"), 0, &slow, 12, &mut tally);
        eprintln!("CROPS synthetic Studio full {:?}: {tally:?}", slow.shape);
        assert!(tally.every_edge_and_corner() && tally.refused_by_both == 0);
        assert!(tally.compared >= 200 && tally.across_tile_joins >= 50);
        // A patch in the canvas corner at offset 0: the crop starts 112 px off the canvas on
        // both axes, and its first row and column are the canvas mirror, row and column 112.
        store.training_crop(1, [0, 0], &mut ct, &mut state).unwrap();
        assert_eq!(store.entry_patch(1).unwrap(), (0, [0, 0]));
        let (slow_ct, _) = slow.crop(112, 112, 1).unwrap();
        assert!(
            ct[..PLANES] == slow_ct,
            "GpuData mirrors at the canvas edge"
        );
        assert!(state[..224].iter().all(|value| *value == 0));

        // Missing tiles: every crop over one is refused by both, the rest agree.
        let slow = SlowStudio::read(&prepared.join("holes"));
        let tally = probe_studio(&store, 1, &slow, 21);
        eprintln!("CROPS synthetic Studio holes {:?}: {tally:?}", slow.shape);
        assert!(tally.compared > 50 && tally.refused_by_both > 50);
        let refused = message(store.crop(1, 400, 400, CONTEXT, &mut ct, &mut state));
        assert_eq!(
            refused,
            "Unprepared input context tile: row holes, tile at (512, 512)"
        );

        // A canvas smaller than a crop: the mirror folds on both sides, and more than once
        // far from the canvas.
        let slow = SlowStudio::read(&prepared.join("tiny"));
        let tally = probe_studio(&store, 2, &slow, 31);
        assert!(tally.every_edge_and_corner() && tally.refused_by_both == 0);
        for (y, x) in [(-300, -500), (400, 700), (-1000, 900), (149, -179)] {
            store.crop(2, y, x, CONTEXT, &mut ct, &mut state).unwrap();
            let what = format!("tiny at ({y}, {x})");
            assert!(agree(
                Ok(()),
                &ct,
                &state,
                slow.crop(y, x, 224),
                "tiny",
                &what
            ));
        }
        let (mut ct, mut state) = (vec![0u8; 3 * 128 * 128 * 16], vec![0u8; 3 * 128 * 128]);
        store.validation_batch(0, &mut ct, &mut state, 2).unwrap();
        for (k, [y, x]) in [[0, 0], [22, 52], [11, 7]].into_iter().enumerate() {
            let (slow_ct, slow_state) = slow.crop(y, x, 128).unwrap();
            assert!(ct[k * 128 * 128 * 16..(k + 1) * 128 * 128 * 16] == slow_ct);
            assert!(state[k * 128 * 128..(k + 1) * 128 * 128] == slow_state);
        }

        // Wrong requests and broken rows are refused.
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);
        assert!(message(store.training_crop(0, [0, 129], &mut ct, &mut state)).contains("0..=128"));
        assert!(message(store.training_crop(0, [-1, 0], &mut ct, &mut state)).contains("0..=128"));
        assert!(store.crop(3, 0, 0, CONTEXT, &mut ct, &mut state).is_err());
        assert!(store.crop(0, 0, 0, 128, &mut ct, &mut state).is_err());
        let items = [StudioItem {
            entry: 0,
            offset: [5, 5],
        }; 3];
        assert!(store.fill(&items, &mut ct, &mut state, 2).is_err());
        assert!(message(store.fill(&items[..1], &mut ct, &mut state, 0)).contains("zero"));
        let one = StudioStore::open(&root, &doc, Some(&["full"]), 1).unwrap();
        assert_eq!(one.rows().count(), 1);
        assert!(one.validation_coords().is_err());
        assert!(message(one.training_crop(10, [0, 0], &mut ct, &mut state)).contains("not opened"));
        let unknown = StudioStore::open(&root, &doc, Some(&["absent"]), 1).map(|_| ());
        assert!(message(unknown).contains("absent"));
        let labels = prepared.join("holes/labels.npy");
        write_npy(&labels, &Array2::<u8>::from_elem((1100, 1100), 3)).unwrap();
        let broken = message(StudioStore::open(&root, &doc, None, 3).map(|_| ()));
        assert!(
            broken.contains("holes") && broken.contains("above 2"),
            "{broken}"
        );
        std::fs::remove_file(&labels).unwrap();
        let broken = message(StudioStore::open(&root, &doc, None, 3).map(|_| ()));
        assert!(
            broken.contains("holes") && broken.contains("labels.npy"),
            "{broken}"
        );

        // A document that leaves an entry to no row, or is not complete, is refused.
        let gap = text.replace("\"entry_offset\":10", "\"entry_offset\":11");
        assert!(message(StudioDoc::parse(&gap).map(|_| ())).contains("leave or share entries"));
        let partial = text.replace("\"status\":\"complete\"", "\"status\":\"partial\"");
        assert!(message(StudioDoc::parse(&partial).map(|_| ())).contains("not complete"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn atlas_crops_of_the_sample_rows_equal_a_direct_construction() {
        let (atlas, folders) = (sample_atlas(), sample_folders());
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);
        for (row, folder) in folders.iter().enumerate() {
            let slow = SlowAtlas::read(folder);
            let tally = probe_atlas(atlas, row, &slow, 9000 + row as u64, true);
            eprintln!("CROPS {} {:?}: {tally:?}", slow.id, slow.shape);
            assert!(tally.compared >= 200 && tally.across_tile_joins >= 200);
            // 18 and 32 patches of the two rows lie within reach of a canvas edge.
            assert!(tally.training_off_canvas >= 18);
            // Every patch of the row can be cut at the four extreme offsets.
            for index in 0..slow.coordinates.len() {
                for offset in CORNERS {
                    let item = AtlasItem {
                        patch: Patch { row, index },
                        offset,
                    };
                    atlas.training_crop(item, &mut ct, &mut state).unwrap();
                }
            }
        }
        // A batch over both rows on threads equals the crops one by one.
        let items: Vec<AtlasItem> = examples(624, 5)[..64]
            .iter()
            .enumerate()
            .map(|(k, (index, offset))| AtlasItem {
                patch: Patch {
                    row: k % 2,
                    index: *index,
                },
                offset: *offset,
            })
            .collect();
        let (mut batch_ct, mut batch_state) =
            (vec![0u8; 64 * CONTEXT_CT], vec![0u8; 64 * CONTEXT_STATE]);
        let clock = std::time::Instant::now();
        atlas
            .fill(&items, &mut batch_ct, &mut batch_state, 6)
            .unwrap();
        eprintln!(
            "TIME atlas fill, 64 crops on 6 threads: {:?}",
            clock.elapsed()
        );
        for (k, item) in items.iter().enumerate() {
            atlas.training_crop(*item, &mut ct, &mut state).unwrap();
            assert!(ct == batch_ct[k * CONTEXT_CT..(k + 1) * CONTEXT_CT]);
            assert!(state == batch_state[k * CONTEXT_STATE..(k + 1) * CONTEXT_STATE]);
        }

        // Neither row prepared a tile on its right edge or in a corner. A window of each (a
        // fully prepared block of its tiles, as a canvas of its own) has real CT, label and
        // mask at all four edges and corners.
        let parent = scratch("atlas-windows");
        let windows = [
            atlas_window(&folders[0], &parent, "window-repo", 2..8, 1..10),
            atlas_window(&folders[1], &parent, "window-fragment5", 8..20, 0..11),
        ];
        let opened = Atlas::open(&windows, 4).unwrap();
        for (row, folder) in windows.iter().enumerate() {
            let slow = SlowAtlas::read(folder);
            let tally = probe_atlas(&opened, row, &slow, 9100 + row as u64, true);
            eprintln!("CROPS {} {:?}: {tally:?}", slow.id, slow.shape);
            assert!(tally.every_edge_and_corner() && tally.refused_by_both == 0);
            assert!(tally.compared >= 200 && tally.across_tile_joins >= 200);
        }
        std::fs::remove_dir_all(parent).unwrap();
    }

    /// Four synthetic atlas rows: every tile prepared (Blosc), every tile prepared
    /// (`ct-tiles.npy`, no role), a canvas smaller than a crop (role `validation`), and one
    /// with two tiles left out.
    fn atlas_fixtures(parent: &Path) -> Vec<PathBuf> {
        let full = Fixture {
            id: "full",
            scroll: "S1",
            role: Some("train"),
            shape: [300, 420],
            tiles: every_tile([300, 420], 128),
            coordinates: vec![[0, 0], [172, 292], [0, 292], [172, 0], [80, 150]],
            seed: 41,
        };
        let plain = Fixture {
            id: "plain",
            scroll: "S2",
            role: None,
            shape: [260, 250],
            tiles: every_tile([260, 250], 128),
            coordinates: vec![[0, 0], [132, 122], [60, 61]],
            seed: 42,
        };
        let tiny = Fixture {
            id: "tiny",
            scroll: "S4",
            role: Some("validation"),
            shape: [40, 130],
            tiles: every_tile([40, 130], 128),
            coordinates: vec![[0, 0]],
            seed: 43,
        };
        let holes = Fixture {
            id: "holes",
            scroll: "S3",
            role: Some("train"),
            shape: [400, 400],
            tiles: every_tile([400, 400], 128)
                .into_iter()
                .filter(|tile| *tile != [128, 128] && *tile != [384, 384])
                .collect(),
            coordinates: vec![[250, 10], [10, 250]],
            seed: 44,
        };
        vec![
            full.write_atlas(parent, false),
            plain.write_atlas(parent, true),
            tiny.write_atlas(parent, false),
            holes.write_atlas(parent, false),
        ]
    }

    #[test]
    fn atlas_crops_reach_every_edge_and_corner_of_a_fully_prepared_canvas() {
        let parent = scratch("atlas");
        let folders = atlas_fixtures(&parent);
        let atlas = Atlas::open(&folders, 3).unwrap();
        assert_eq!(atlas.bytes(), (12 + 6 + 2 + 14) * 128 * 128 * 17);
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);
        for (row, folder) in folders.iter().enumerate() {
            let slow = SlowAtlas::read(folder);
            let tally = probe_atlas(&atlas, row, &slow, 50 + row as u64, slow.id != "holes");
            eprintln!(
                "CROPS synthetic atlas {} {:?}: {tally:?}",
                slow.id, slow.shape
            );
            let found = &atlas.rows()[row];
            assert_eq!(
                (found.id.as_str(), found.tiles),
                (slow.id.as_str(), slow.tiles.len())
            );
            // The state counts of the whole canvas, pixel by pixel.
            let (mut ink, mut background) = (0, 0);
            for y in 0..slow.shape[0] {
                for x in 0..slow.shape[1] {
                    ink += usize::from(slow.state_at(y, x) == 2);
                    background += usize::from(slow.state_at(y, x) == 1);
                }
            }
            assert_eq!((found.ink, found.background), (ink, background));
            assert!(ink > 0 && background > 0);
            if slow.id == "holes" {
                assert!(tally.compared > 50 && tally.refused_by_both > 50);
            } else {
                assert!(tally.every_edge_and_corner() && tally.refused_by_both == 0);
                assert!(tally.compared >= 200 && tally.across_tile_joins >= 200);
            }
        }
        assert_eq!(
            atlas.rows().iter().map(|row| row.train).collect::<Vec<_>>(),
            [true, true, false, true],
            "an absent role is a training row"
        );

        // A patch on the canvas's top edge at offset 0: 112 rows lie off the canvas and 112 on
        // it, and np.pad then mirrors a second time inside the clipped window. The crop's
        // first row is canvas row 110 (crop row 222), where the canvas mirror would give 112.
        let item = AtlasItem {
            patch: Patch { row: 0, index: 0 },
            offset: [0, 60],
        };
        atlas.training_crop(item, &mut ct, &mut state).unwrap();
        let line = 224 * PLANES;
        assert!(ct[..line] == ct[222 * line..223 * line]);
        assert!(ct[line..2 * line] == ct[223 * line..]);
        assert!(
            ct[2 * line..3 * line] == ct[222 * line..223 * line],
            "row -110 mirrors row 110"
        );
        assert!(state[..112 * 224].iter().all(|value| *value == 0));

        // Refusals: an unprepared tile, a crop off the canvas, wrong requests.
        let refused = message(atlas.crop(3, 100, 100, CONTEXT, &mut ct, &mut state));
        assert_eq!(
            refused,
            "Unprepared context tile: row holes, tile at (128, 128)"
        );
        assert!(message(atlas.crop(0, 300, 0, CONTEXT, &mut ct, &mut state)).contains("no pixel"));
        assert!(message(atlas.crop(0, 0, -224, CONTEXT, &mut ct, &mut state)).contains("no pixel"));
        assert!(atlas.crop(4, 0, 0, CONTEXT, &mut ct, &mut state).is_err());
        let beyond = AtlasItem {
            patch: Patch { row: 1, index: 3 },
            offset: [0, 0],
        };
        assert!(atlas.training_crop(beyond, &mut ct, &mut state).is_err());
        let far = AtlasItem {
            patch: Patch { row: 1, index: 0 },
            offset: [129, 0],
        };
        assert!(message(atlas.training_crop(far, &mut ct, &mut state)).contains("0..=128"));
        // A batch with one item over a missing tile fails and names the row.
        let over_hole = AtlasItem {
            patch: Patch { row: 3, index: 0 },
            offset: [0, 128],
        };
        let items = [item, over_hole, item];
        let (mut batch_ct, mut batch_state) =
            (vec![0u8; 3 * CONTEXT_CT], vec![0u8; 3 * CONTEXT_STATE]);
        let failed = message(atlas.fill(&items, &mut batch_ct, &mut batch_state, 3));
        assert!(
            failed.contains("Unprepared context tile: row holes"),
            "{failed}"
        );
        std::fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn blosc_tiles_and_png_canvases_of_the_sample_rows_have_their_declared_sizes() {
        let atlas = sample_atlas();
        let mut tiles = 0;
        for (folder, row) in sample_folders().iter().zip(atlas.rows()) {
            let meta = read_json(&folder.join("ready.json")).unwrap();
            let shape = [
                meta["shape"][0].as_u64().unwrap() as usize,
                meta["shape"][1].as_u64().unwrap() as usize,
            ];
            let blob = std::fs::read(folder.join("ct-tiles.blosc")).unwrap();
            let offsets: Array1<u64> = read_npy(folder.join("ct-tile-offsets.npy")).unwrap();
            assert_eq!(offsets.len(), meta["tiles"].as_u64().unwrap() as usize + 1);
            for pair in offsets.to_vec().windows(2) {
                let chunk = &blob[pair[0] as usize..pair[1] as usize];
                // The header: version 2, type size 1, 262,144 bytes, and the codec's name.
                assert_eq!((chunk[0], chunk[3]), (2, 1));
                let declared = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                assert_eq!(declared as usize, 128 * 128 * 16);
                assert_eq!(blosc_codec(chunk).unwrap(), "zstd");
                assert_eq!(decode_tile(chunk).len(), 128 * 128 * 16);
                let mut out = vec![0u8; 128 * 128 * 16];
                unblosc(chunk, &mut out).unwrap();
                assert!(message(unblosc(chunk, &mut out[1..])).contains("declares 262144 bytes"));
                tiles += 1;
            }
            let (label, label_shape) = read_png(&folder.join("label.png")).unwrap();
            let (mask, mask_shape) = read_png(&folder.join("mask.png")).unwrap();
            assert_eq!((label_shape, mask_shape), (shape, shape));
            assert_eq!(
                (label.len(), mask.len()),
                (shape[0] * shape[1], shape[0] * shape[1])
            );
            assert_eq!(label, grey_png(&folder.join("label.png")).0);
            assert_eq!(mask, grey_png(&folder.join("mask.png")).0);
            assert_eq!((row.shape, row.tiles), (shape, offsets.len() - 1));
            assert_eq!(row.id, meta["id"].as_str().unwrap());
            assert_eq!(
                row.coordinates().len(),
                meta["samples"].as_u64().unwrap() as usize
            );
            // The state counts of the whole canvas, in the reference's two statements.
            let ink = label
                .iter()
                .zip(&mask)
                .filter(|(l, m)| **m > 0 && **l >= 128)
                .count();
            let background = label
                .iter()
                .zip(&mask)
                .filter(|(l, m)| **m > 0 && **l <= 64)
                .count();
            assert_eq!((row.ink, row.background), (ink, background));
            eprintln!(
                "ROW {} {shape:?}: {} tiles of 262144 bytes (zstd), {} patches, ink {ink}, background {background}",
                row.id,
                row.tiles,
                row.coordinates().len()
            );
        }
        assert_eq!(tiles, 178 + 218);
        assert_eq!(atlas.bytes(), tiles * 128 * 128 * 17);
    }

    #[test]
    fn incomplete_rows_and_unprepared_tiles_are_refused_by_name() {
        let parent = scratch("refused");
        let folders = atlas_fixtures(&parent.join("good"));
        let full = &folders[0];
        let open = |folder: PathBuf| message(Atlas::open(&[folder], 2).map(|_| ()));
        let variant = |name: &str| copy_row(full, &parent.join(name));

        // validate_rows: a missing file, a status that is not complete, missing chunks.
        let row = variant("no-mask");
        std::fs::remove_file(row.join("mask.png")).unwrap();
        let refused = message(validate_rows(&[full.clone(), row.clone()]));
        assert!(refused.starts_with("Incomplete training row") && refused.contains("no-mask"));
        assert!(refused.ends_with("missing [\"mask.png\"]"), "{refused}");
        assert_eq!(open(row), refused);

        let row = variant("no-ct");
        std::fs::remove_file(row.join("ct-tiles.blosc")).unwrap();
        std::fs::remove_file(row.join("ct-tile-offsets.npy")).unwrap();
        let refused = open(row);
        assert!(
            refused.contains("no-ct")
                && refused.contains("[\"ct-tiles.blosc\", \"ct-tile-offsets.npy\"]")
        );

        let meta = std::fs::read_to_string(full.join("ready.json")).unwrap();
        let row = variant("partial");
        let text = meta.replace("\"status\":\"complete\"", "\"status\":\"partial\"");
        assert_ne!(text, meta);
        std::fs::write(row.join("ready.json"), text).unwrap();
        let refused = open(row);
        assert!(refused.starts_with("Incomplete CT data in") && refused.contains("partial"));

        let row = variant("chunks");
        let text = meta.replace("\"status\"", "\"missing_chunks\":3,\"status\"");
        std::fs::write(row.join("ready.json"), text).unwrap();
        let refused = open(row);
        assert!(
            refused.starts_with("Incomplete CT data in") && refused.contains("missing_chunks 3")
        );
        let row = variant("no-chunks-missing");
        let text = meta.replace("\"status\"", "\"missing_chunks\":0,\"status\"");
        std::fs::write(row.join("ready.json"), text).unwrap();
        Atlas::open(&[row], 2).unwrap();

        // Blosc: a blob cut short, a chunk of another size, bytes that are no chunk.
        let blob = std::fs::read(full.join("ct-tiles.blosc")).unwrap();
        let offsets: Array1<u64> = read_npy(full.join("ct-tile-offsets.npy")).unwrap();
        let row = variant("cut-short");
        std::fs::write(row.join("ct-tiles.blosc"), &blob[..blob.len() - 1]).unwrap();
        let refused = open(row);
        assert!(
            refused.contains("Row full") && refused.contains("does not divide"),
            "{refused}"
        );

        let row = variant("small-tile");
        let small = blosc(&[7u8; 1000]);
        let rest = &blob[offsets[1] as usize..];
        let moved: Vec<u64> = offsets
            .iter()
            .enumerate()
            .map(|(k, offset)| match k {
                0 => 0,
                _ => offset - offsets[1] + small.len() as u64,
            })
            .collect();
        std::fs::write(row.join("ct-tiles.blosc"), [&small[..], rest].concat()).unwrap();
        write_npy(row.join("ct-tile-offsets.npy"), &Array1::from(moved)).unwrap();
        let refused = open(row);
        assert!(
            refused.contains("Row full: CT tile 0") && refused.contains("declares 1000 bytes"),
            "{refused}"
        );

        let row = variant("garbage");
        let mut garbage = blob.clone();
        garbage[offsets[4] as usize..offsets[5] as usize].fill(0xFF);
        std::fs::write(row.join("ct-tiles.blosc"), garbage).unwrap();
        let refused = open(row);
        assert!(refused.contains("Row full: CT tile 4"), "{refused}");

        // A canvas that is not the shape ready.json declares; tiles off the grid or doubled.
        let row = variant("other-shape");
        let (grey, eight) = (png::ColorType::Grayscale, png::BitDepth::Eight);
        write_png(
            &row.join("mask.png"),
            [420, 300],
            grey,
            eight,
            &vec![255; 420 * 300],
        );
        let refused = open(row);
        assert!(
            refused.contains("Row full") && refused.contains("mask.png [420, 300]"),
            "{refused}"
        );

        let row = variant("off-grid");
        let mut tiles = every_tile([300, 420], 128);
        tiles[3] = [0, 300];
        write_npy(row.join("tiles.npy"), &pairs(&tiles)).unwrap();
        assert!(open(row).contains("Row full: tile 3 at (0, 300)"));
        let row = variant("doubled");
        tiles[3] = [0, 0];
        write_npy(row.join("tiles.npy"), &pairs(&tiles)).unwrap();
        assert!(open(row).contains("Row full: two tiles at (0, 0)"));

        // An unprepared context tile names its row, in the real rows too.
        let atlas = Atlas::open(&folders, 2).unwrap();
        let (mut ct, mut state) = (vec![0u8; CONTEXT_CT], vec![0u8; CONTEXT_STATE]);
        let refused = message(atlas.crop(3, 300, 300, CONTEXT, &mut ct, &mut state));
        assert_eq!(
            refused,
            "Unprepared context tile: row holes, tile at (384, 384)"
        );
        // fragment5-exposed prepared no tile in its top-left corner; 814-native none on its
        // right edge.
        let refused = message(sample_atlas().crop(1, 0, 0, CONTEXT, &mut ct, &mut state));
        assert_eq!(
            refused,
            "Unprepared context tile: row fragment5-exposed, tile at (0, 0)"
        );
        let store = sample_store();
        let row = store.rows().position(|row| row.id == TRAINING).unwrap();
        let refused = message(store.crop(row, 0, 3400, CONTEXT, &mut ct, &mut state));
        assert_eq!(
            refused,
            "Unprepared input context tile: row 814-native, tile at (0, 3072)"
        );
        std::fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn studio_epochs_are_balanced_and_the_stream_resumes() {
        let doc = sample_doc();
        let order = studio_epoch(&doc, 0).unwrap();
        // ceil(175956 / 64) * 64 = 176000 draws for each of the three scrolls.
        assert_eq!(order.len(), 528_000);
        let mut scroll_of = vec![usize::MAX; doc.training_entries];
        for row in doc.rows.iter().filter(|row| row.role == Role::Train) {
            let scroll = STUDIO_SCROLLS
                .iter()
                .position(|scroll| *scroll == row.scroll);
            scroll_of[row.entries.clone()].fill(scroll.unwrap());
        }
        let (mut draws, mut seen) = ([0usize; 3], vec![0u32; doc.training_entries]);
        for &entry in &order {
            draws[scroll_of[entry]] += 1;
            seen[entry] += 1;
        }
        assert_eq!(draws, [176_000; 3], "the three scrolls in equal counts");
        assert!(
            seen.iter().all(|count| *count >= 1),
            "every entry at least once"
        );
        // 0814 fills its share with 44 extra draws, 0009B draws most entries about twice.
        assert!(seen.iter().filter(|count| **count > 1).count() > 40_000);
        // Shuffled: the three scrolls are mixed from the first draws on (about 200 each of the
        // first 600), where the unshuffled order would begin with 175,956 entries of one.
        let mut early = [0usize; 3];
        for &entry in &order[..600] {
            early[scroll_of[entry]] += 1;
        }
        assert!(
            early.iter().all(|count| (150..=250).contains(count)),
            "{early:?}"
        );
        assert_eq!(
            studio_epoch(&doc, 0).unwrap(),
            order,
            "an epoch is a function of its number"
        );
        let next = studio_epoch(&doc, 1).unwrap();
        assert_ne!(next, order);

        let mut stream = StudioStream::new(&doc).unwrap();
        assert_eq!(stream.take(64), order[..64]);
        assert_eq!(stream.take(order.len() - 74), order[64..order.len() - 10]);
        let saved = stream.state();
        assert_eq!(
            saved,
            StudioStreamState {
                epoch: 0,
                position: 527_990
            }
        );
        // The next draws run into epoch 1.
        let ahead = stream.take(84);
        assert_eq!(ahead[..10], order[527_990..]);
        assert_eq!(ahead[10..], next[..74]);
        assert_eq!(
            stream.state(),
            StudioStreamState {
                epoch: 1,
                position: 74
            }
        );
        // state then load: the same stream and a fresh one continue identically.
        stream.load(saved).unwrap();
        assert_eq!(stream.take(84), ahead);
        let mut fresh = StudioStream::new(&doc).unwrap();
        fresh.load(saved).unwrap();
        assert_eq!(fresh.take(84), ahead);
        let saved = stream.state();
        let ahead = stream.take(1000);
        let mut fresh = StudioStream::new(&doc).unwrap();
        fresh.load(saved).unwrap();
        assert_eq!(fresh.take(1000), ahead);
        assert_eq!(fresh.state(), stream.state());
        let beyond = StudioStreamState {
            epoch: 0,
            position: 528_001,
        };
        assert!(stream.load(beyond).is_err());

        // A small document: pools of 100, 70 and 10 entries give 128 draws each.
        let row = |id: &str, scroll: &str, samples: usize, first: usize| {
            json!({"id": id, "scroll": scroll, "role": "train", "samples": samples, "shape": [600, 600],
                   "tiles": 1, "folder": "/x", "entry_offset": first})
        };
        let small = json!({
            "status": "complete", "validation_id": "none", "training_entries": 180,
            "entry_counts": {"PHerc0814": 100, "PHerc0841": 70, "PHerc0009B": 10},
            "segments": [row("a", "PHerc0814", 60, 0), row("b", "PHerc0009B", 10, 60),
                         row("c", "PHerc0841", 70, 70), row("d", "PHerc0814", 40, 140)],
        });
        let small = StudioDoc::parse(&small.to_string()).unwrap();
        let order = studio_epoch(&small, 3).unwrap();
        assert_eq!(order.len(), 3 * 128);
        let scroll = |entry: usize| match entry {
            0..60 | 140..180 => 0,
            70..140 => 1,
            _ => 2,
        };
        let mut draws = [0; 3];
        for &entry in &order {
            draws[scroll(entry)] += 1;
        }
        assert_eq!(draws, [128; 3]);
        assert_eq!(order.iter().collect::<HashSet<_>>().len(), 180);
        // A replay scroll without entries cannot be balanced.
        let mut lacking = small.clone();
        lacking.rows.retain(|row| row.scroll != "PHerc0009B");
        assert!(studio_epoch(&lacking, 0).is_err());
    }

    #[test]
    fn group_streams_cycle_without_replacement_and_resume() {
        let patches: Vec<Patch> = (0..1000)
            .map(|k| Patch {
                row: k % 7,
                index: k,
            })
            .collect();
        let all: HashSet<Patch> = patches.iter().copied().collect();
        let seed = hash_seed("PHerc0139");
        let mut stream = GroupStream::new(patches.clone(), seed).unwrap();
        assert_eq!(stream.patches(), patches);
        let mut cycles = Vec::new();
        for cycle in 0..3 {
            let taken = stream.take(1000);
            assert_eq!(taken.len(), 1000);
            let once: HashSet<Patch> = taken.iter().copied().collect();
            assert_eq!(once, all, "cycle {cycle}: every patch exactly once");
            assert_eq!(
                stream.state(),
                GroupStreamState {
                    cycle,
                    position: 1000
                }
            );
            cycles.push(taken);
        }
        assert_ne!(cycles[0], patches, "permuted");
        assert!(cycles[0] != cycles[1] && cycles[1] != cycles[2] && cycles[0] != cycles[2]);
        // Takes of any size run through the same cycles.
        let mut again = GroupStream::new(patches.clone(), seed).unwrap();
        let mut flat = Vec::new();
        for n in [1, 333, 700, 1, 965, 1000] {
            flat.extend(again.take(n));
        }
        assert_eq!(flat, cycles.concat());
        // state then load, mid-cycle and at a cycle's end, on the same stream and a fresh one.
        for skip in [123, 877] {
            stream.take(skip);
            let saved = stream.state();
            let ahead = stream.take(2500);
            stream.load(saved).unwrap();
            assert_eq!(stream.take(2500), ahead);
            let mut fresh = GroupStream::new(patches.clone(), seed).unwrap();
            fresh.load(saved).unwrap();
            assert_eq!(fresh.take(2500), ahead);
            assert_eq!(fresh.state(), stream.state());
        }
        // The seed decides the order.
        let mut other = GroupStream::new(patches.clone(), hash_seed("fragments")).unwrap();
        assert_ne!(other.take(1000), cycles[0]);
        let beyond = GroupStreamState {
            cycle: 0,
            position: 1001,
        };
        assert!(stream.load(beyond).is_err());
        assert!(GroupStream::new(Vec::new(), seed).is_err());
        // A group of one patch yields it every time.
        let lone = Patch { row: 4, index: 2 };
        assert_eq!(GroupStream::new(vec![lone], 9).unwrap().take(3), [lone; 3]);
    }

    #[test]
    fn mixture_weights_renormalise_over_the_groups_present() {
        // The release's mixture, and the two sample rows as the only data.
        let root = samples();
        let path = root.join("release/studio-multiscroll-cpt-20261023/mixture.json");
        let mixture = Mixture::read(&path).unwrap();
        let names: Vec<&str> = mixture
            .groups
            .iter()
            .map(|group| group.name.as_str())
            .collect();
        let expected = [
            "PHerc0139",
            "PHerc0500P2",
            "PHerc0343P",
            "PHercParis4",
            "PHerc0172",
            "PHerc1667",
            "fragments",
            "PHercMAN5",
        ];
        assert_eq!(names, expected);
        let weights: Vec<f64> = mixture.groups.iter().map(|group| group.weight).collect();
        assert_eq!(weights, [0.2, 0.1, 0.06, 0.16, 0.12, 0.12, 0.06, 0.02]);
        assert_eq!(
            mixture.groups[6].scrolls,
            ["PHercParis1", "PHercParis2", "PHerc0051"]
        );
        assert_eq!(mixture.rows.len(), 116);
        assert_eq!(
            mixture.rows[0],
            normalize(&root.join("expanded9/prepared/fragment1-exposed"))
        );
        let last = "reader-rows/reader-0500P2-20250716055228-z_dbg_gen_00333_inp_hr";
        assert_eq!(mixture.rows[115], normalize(&root.join(last)));
        for folder in sample_folders() {
            assert!(mixture.rows.contains(&normalize(&folder)));
        }
        // The whole mixture is not on disk: opening it is refused by the first absent row.
        let absent = message(Atlas::open(&mixture.rows, 1).map(|_| ()));
        assert!(
            absent.starts_with("Incomplete training row") && absent.contains("fragment1-exposed")
        );

        let members = mixture.members(sample_atlas()).unwrap();
        let found: Vec<(&str, f64, usize, &[String])> = members
            .iter()
            .map(|member| {
                (
                    member.name.as_str(),
                    member.weight,
                    member.patches.len(),
                    &member.rows[..],
                )
            })
            .collect();
        assert_eq!(found.len(), 2);
        assert_eq!(
            found[0],
            (
                "PHerc0172",
                0.5,
                624,
                &["repo-20241102160330".to_string()][..]
            )
        );
        assert_eq!(
            found[1],
            (
                "PHerc1667",
                0.5,
                1392,
                &["fragment5-exposed".to_string()][..]
            )
        );
        assert_eq!(members[1].patches[0], Patch { row: 1, index: 0 });
        assert_eq!(
            members[1].patches[1391],
            Patch {
                row: 1,
                index: 1391
            }
        );
        let mut stream = members[0].stream().unwrap();
        let cycle: HashSet<Patch> = stream.take(624).into_iter().collect();
        assert_eq!(cycle, members[0].patches.iter().copied().collect());

        // Synthetic rows: two rows share a group, one group has only a validation row.
        let parent = scratch("mixture");
        let folders = atlas_fixtures(&parent);
        let atlas = Atlas::open(&folders, 2).unwrap();
        let text = json!({"groups": {
            "first": {"scrolls": ["S2", "S1"], "weight": 0.2},
            "absent": {"scrolls": ["S9"], "weight": 0.3},
            "validation-only": {"scrolls": ["S4"], "weight": 0.5},
            "last": {"scrolls": ["S3"], "weight": 0.06},
        }, "rows": ["../a/./b", "c"]})
        .to_string();
        let mixture = Mixture::parse(&text, Path::new("/data/release/run")).unwrap();
        assert_eq!(
            mixture.rows,
            [
                PathBuf::from("/data/release/a/b"),
                PathBuf::from("/data/release/run/c")
            ]
        );
        let members = mixture.members(&atlas).unwrap();
        let names: Vec<&str> = members.iter().map(|member| member.name.as_str()).collect();
        assert_eq!(names, ["first", "last"]);
        assert!((members[0].weight - 0.2 / 0.26).abs() < 1e-15);
        assert!((members[1].weight - 0.06 / 0.26).abs() < 1e-15);
        assert!((members.iter().map(|member| member.weight).sum::<f64>() - 1.).abs() < 1e-15);
        assert_eq!(members[0].rows, ["full", "plain"]);
        // Row after row: the five patches of `full`, then the three of `plain`.
        let patch = |row, index| Patch { row, index };
        let first = [
            patch(0, 0),
            patch(0, 1),
            patch(0, 2),
            patch(0, 3),
            patch(0, 4),
            patch(1, 0),
            patch(1, 1),
            patch(1, 2),
        ];
        assert_eq!(members[0].patches, first);
        assert_eq!(members[1].patches, [patch(3, 0), patch(3, 1)]);

        // A training row whose scroll is in no group, and a scroll in two groups.
        let text =
            json!({"groups": {"first": {"scrolls": ["S1", "S2"], "weight": 1.0}}, "rows": []});
        let orphan = Mixture::parse(&text.to_string(), Path::new("/"))
            .unwrap()
            .members(&atlas);
        let orphan = message(orphan.map(|_| ()));
        assert_eq!(orphan, "Row scroll is in no group: row holes, scroll S3");
        let text = json!({"groups": {"a": {"scrolls": ["S1"], "weight": 1.0}, "b": {"scrolls": ["S1"], "weight": 1.0}}, "rows": []});
        let twice = Mixture::parse(&text.to_string(), Path::new("/")).map(|_| ());
        assert!(message(twice).contains("Scroll S1 is in two groups"));
        std::fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn localize_and_hash_seed_follow_the_reference() {
        let root = Path::new("/data/release");
        let recorded = "/home/ubuntu/donor-studio-resunet-scratch-20260926/prepared/814-native";
        let expected = "/data/release/donor-studio-resunet-scratch-20260926/prepared/814-native";
        assert_eq!(localize(root, recorded), Path::new(expected));
        // The first component that names a release folder decides.
        let nested = "/a/donor-labels-20260906/x/donor-spirals-20260921/y";
        assert_eq!(
            localize(root, nested),
            Path::new("/data/release/donor-labels-20260906/x/donor-spirals-20260921/y")
        );
        assert_eq!(
            localize(root, "/elsewhere/prepared/row"),
            Path::new("/elsewhere/prepared/row")
        );
        assert_eq!(
            localize(root, "donor-studio-resunet-scratch-20260926-copy/x"),
            Path::new("donor-studio-resunet-scratch-20260926-copy/x")
        );

        // `printf '2026102301:PHerc0139' | shasum -a 256` starts c5 03 22 00, and for
        // `fragments` 75 11 f9 cc: the first four bytes, little endian.
        assert_eq!(hash_seed("PHerc0139"), 0x0022_03c5);
        assert_eq!(hash_seed("PHerc0139"), 2_229_189);
        assert_eq!(hash_seed("fragments"), 0xccf9_1175);
        assert_eq!(hash_seed("fragments"), 3_438_874_997);

        assert_eq!(
            normalize(Path::new("../../x/./y/../z")),
            Path::new("../../x/z")
        );
        assert_eq!(normalize(Path::new("/../a")), Path::new("/a"));
        assert!(
            truthy(&json!(3)) && truthy(&json!([0])) && truthy(&json!("0")) && truthy(&json!(true))
        );
        assert!(
            !truthy(&json!(0))
                && !truthy(&json!(null))
                && !truthy(&json!([]))
                && !truthy(&json!(""))
        );
    }
}
