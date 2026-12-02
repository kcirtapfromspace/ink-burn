//! `ink-burn read`: one stack of a whole winding, of any size, read in one run at several
//! depths, in both plane orders and on a moved window grid.
//!
//! Every read is `infer`'s reading of a stack by `infer`'s own steps (`axis_starts`, `crop`,
//! `normalise`, `forward_windows`, `add_window`, `finish_blend` of the crate root), so a
//! read's map is `infer`'s map of the corresponding stack. What differs is where the pixels
//! come from: the stack stays on disk, and the rows one row of windows reads are in memory.
//!
//! The read (first plane `f`, order, grid offset `R:C`) of a stack `[P, H, W]` is `infer`'s
//! map, cut back to `H x W`, of this frame:
//! - planes: the sixteen layers `f ..= f+15`, in the stack's order for `reading` and in the
//!   opposite order for `reverse`: what `infer` and `infer --reverse` give the model from a
//!   stack cut from layer `f` (`plane_indices`). The seventeenth layer of such a cut,
//!   `f+16`, is read by neither tool.
//! - rows, and columns likewise: offset 0 leaves the axis as it is. Offset `k` puts
//!   `stride - k` rows of zeros (no surface) in front and zeros behind up to the next
//!   multiple of `stride`. Windows then start at rows `k - stride, k, k + stride, ...` of the
//!   stack: the grid of a crop of the stack whose first row is `k` modulo `stride`, with zeros
//!   (no surface) around it.
//!
//! The map's pixel (0, 0) is the stack's pixel (0, 0) whatever the offset.
use crate::{
    MARGIN, OUTPUT, Options, add_window, axis_starts, backend, bench_input, checked,
    conv::{ConvBackend, ConvChoice, HALF_DESCRIPTION, Precision, SPLIT_DESCRIPTION},
    crop, file_hash, finish_blend, forward_windows, hann96,
    layers::{NormKind, UpsampleKind},
    load_network, median, model, normalise, peak_memory, plane_indices, round_probability,
    validate_options,
};
use anyhow::{Context, Result, bail, ensure};
use burn_tensor::{Tensor, TensorData};
use ndarray::{Array2, Array3, ArrayD, aview1, s};
use ndarray_npy::{read_npy, write_npy};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{Read as _, Write as _},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    time::Instant,
};

pub const USAGE: &str = "       ink-burn read CHECKPOINT STACK.npy OUT_DIR --first-planes F[,F]... [--orders reading[,reverse]] [--grid-offsets 0:0[,ROWS:COLS]...] [--write u8|float32|both] [--max-reads N] [--stride 64] [--batch-size B] [--backend cpu|metal|cuda] [--checkpoint-sha256 HASH] [--tune-cache DIR] [--conv auto|direct|implicit-gemm|matmul] [--precision float32|half|split] [--plan b3|r4|r4-t4|@FILE] [--norm ops|fused] [--upsample ops|fused|up-first] [--kernel LAYER=KERNEL]...
       ink-burn compare-part A.npy B.npy --size ROWS:COLS [--a-origin ROW:COL] [--b-origin ROW:COL]
read draws one map for each (first plane, order, grid offset) from one uint8 [P,H,W] stack of any height and width, which stays on disk. A read uses layers F to F+15 as infer uses a stack cut from layer F: in the stack's order (reading), or those sixteen planes in the opposite order (reverse). A grid offset R:C moves the 64-pixel window grid by R rows and C columns: on an axis with an offset K the stack gets 64-K zeros in front and zeros behind up to the next multiple of 64, and the map is cut back, so every map has the stack's height, width and origin. Each read goes to OUT_DIR/p<F>-<order>-g<R>x<C>/ with its complete.json; OUT_DIR/read.json lists them. Run again, the command skips the reads that are complete and refuses if one was made from other inputs. --max-reads N makes at most N reads in one run and leaves the rest pending.
compare-part compares a rectangle of one float32 map with a rectangle of another: how many values differ in any bit, where, and by how much.";

/// The order in which a read's sixteen planes go to the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The stack's own order: `infer` without `--reverse`.
    Reading,
    /// The same sixteen planes in the opposite order: `infer --reverse`.
    Reverse,
}
impl Order {
    pub fn name(self) -> &'static str {
        match self {
            Self::Reading => "reading",
            Self::Reverse => "reverse",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "reading" => Self::Reading,
            "reverse" => Self::Reverse,
            _ => bail!("an order is reading or reverse"),
        })
    }
}

/// Which maps a read writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Maps {
    U8,
    Float32,
    Both,
}
impl Maps {
    pub fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::Float32 => "float32",
            Self::Both => "both",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "u8" => Self::U8,
            "float32" => Self::Float32,
            "both" => Self::Both,
            _ => bail!("write must be u8, float32 or both"),
        })
    }
}

#[derive(Clone, Debug)]
pub struct ReadOptions {
    /// Backend, kernels, precision, stride and batch size, as `infer` takes them. Its
    /// `first_plane` and `reverse` are not used.
    pub base: Options,
    pub first_planes: Vec<usize>,
    pub orders: Vec<Order>,
    /// Rows and columns the window grid is moved by, each below the stride.
    pub grid_offsets: Vec<(usize, usize)>,
    pub write: Maps,
    /// At most this many reads are made in one run; the rest stay pending.
    pub max_reads: Option<usize>,
}
impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            base: Options::default(),
            first_planes: Vec::new(),
            orders: vec![Order::Reading],
            grid_offsets: vec![(0, 0)],
            write: Maps::U8,
            max_reads: None,
        }
    }
}

/// One read of the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    pub first: usize,
    pub order: Order,
    pub offset: (usize, usize),
}
impl Reading {
    /// The read's folder in OUT_DIR.
    pub fn name(&self) -> String {
        format!(
            "p{}-{}-g{}x{}",
            self.first,
            self.order.name(),
            self.offset.0,
            self.offset.1
        )
    }
}
/// The reads in the order they are made: first planes, then orders, then grid offsets.
pub fn readings(o: &ReadOptions) -> Result<Vec<Reading>> {
    ensure!(
        !o.first_planes.is_empty() && !o.orders.is_empty() && !o.grid_offsets.is_empty(),
        "read needs --first-planes, and at least one order and one grid offset"
    );
    let mut list = Vec::new();
    for &first in &o.first_planes {
        for &order in &o.orders {
            for &offset in &o.grid_offsets {
                ensure!(
                    offset.0 < o.base.stride && offset.1 < o.base.stride,
                    "Grid offset {}:{} is not below the stride of {}",
                    offset.0,
                    offset.1,
                    o.base.stride
                );
                let reading = Reading {
                    first,
                    order,
                    offset,
                };
                ensure!(
                    !list.contains(&reading),
                    "The read {} is named twice",
                    reading.name()
                );
                list.push(reading);
            }
        }
    }
    Ok(list)
}

/// A uint8 `[P, H, W]` .npy in C order, read where it lies on disk and never whole.
pub struct Stack {
    file: File,
    data_start: u64,
    pub planes: usize,
    pub height: usize,
    pub width: usize,
}
/// What follows `'key':` in a .npy header: a parenthesised tuple, or the text up to the
/// next comma.
fn header_value<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let quoted = format!("'{key}':");
    let start = header
        .find(&quoted)
        .with_context(|| format!("The .npy header has no {key}"))?
        + quoted.len();
    let rest = header[start..].trim_start();
    let end = if rest.starts_with('(') {
        rest.find(')').context("Unterminated .npy shape")? + 1
    } else {
        rest.find([',', '}']).context("Unterminated .npy header")?
    };
    Ok(rest[..end].trim())
}
impl Stack {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("Opening the stack {}", path.display()))?;
        let mut prefix = [0u8; 12];
        file.read_exact(&mut prefix[..10])
            .context("Expected a .npy file")?;
        ensure!(&prefix[..6] == b"\x93NUMPY", "Expected a .npy file");
        let (header_start, header_size) = match prefix[6] {
            1 => (10, usize::from(u16::from_le_bytes([prefix[8], prefix[9]]))),
            2 | 3 => {
                file.read_exact(&mut prefix[10..])?;
                let size = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]);
                (12, size as usize)
            }
            version => bail!("Unknown .npy version {version}"),
        };
        ensure!(header_size <= 1 << 20, "Invalid .npy header size");
        let mut header = vec![0; header_size];
        file.read_exact(&mut header)
            .context("Truncated .npy header")?;
        let header = String::from_utf8(header).context("Invalid .npy header")?;
        let descr = header_value(&header, "descr")?.trim_matches(['\'', '"']);
        ensure!(
            descr.trim_start_matches(['|', '<', '>', '=']) == "u1",
            "Expected uint8 [P,H,W] .npy; this one holds {descr}"
        );
        ensure!(
            header_value(&header, "fortran_order")? == "False",
            "Expected a .npy in C order"
        );
        let shape: Vec<usize> = header_value(&header, "shape")?
            .trim_matches(['(', ')'])
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(|part| part.parse().context("Invalid .npy shape"))
            .collect::<Result<_>>()?;
        ensure!(
            shape.len() == 3 && shape.iter().all(|&n| n > 0),
            "Expected uint8 [P,H,W] .npy; this one has shape {shape:?}"
        );
        let data_start = (header_start + header_size) as u64;
        let bytes = shape
            .iter()
            .try_fold(1u64, |n, &m| n.checked_mul(m as u64))
            .context("The stack's size overflows")?;
        ensure!(
            file.metadata()?.len() == data_start + bytes,
            "The .npy file's length is not its header's {shape:?}"
        );
        Ok(Self {
            file,
            data_start,
            planes: shape[0],
            height: shape[1],
            width: shape[2],
        })
    }
    /// Whole rows of one plane from `row`, row-major, as many as fill `out`.
    fn read_rows(&self, plane: usize, row: usize, out: &mut [u8]) -> Result<()> {
        debug_assert!(out.len().is_multiple_of(self.width));
        let offset = self.data_start + ((plane * self.height + row) * self.width) as u64;
        self.file
            .read_exact_at(out, offset)
            .context("Reading the stack")
    }
}

/// One axis of a read's frame: the stack's `length` pixels with zeros added (see the
/// module's first lines).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Axis {
    /// Zeros in front of the stack's first pixel.
    pub front: usize,
    /// The stack's own length.
    pub length: usize,
    /// The frame's length: front, stack, and the zeros behind.
    pub frame: usize,
}
impl Axis {
    pub fn new(length: usize, offset: usize, stride: usize) -> Self {
        assert!(length > 0 && offset < stride);
        if offset == 0 {
            return Self {
                front: 0,
                length,
                frame: length,
            };
        }
        let front = stride - offset;
        Self {
            front,
            length,
            frame: (front + length).div_ceil(stride) * stride,
        }
    }
}

/// Bytes of memory a read's blend holds at its peak for each pixel of its frame: two float32
/// sums, the float32 map and the mask.
const BLEND_BYTES_A_PIXEL: u64 = 13;
/// The machine's memory, where the system says it.
fn physical_memory() -> Option<u64> {
    // SAFETY: sysconf takes a name and returns a number or -1; it touches no memory of ours.
    let (pages, size) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    (pages > 0 && size > 0).then(|| pages as u64 * size as u64)
}
/// Refuses a frame whose blend this machine's memory cannot hold: the one limit on a map's
/// size that is left.
fn check_frame(reading: &Reading, rows: &Axis, columns: &Axis, memory: Option<u64>) -> Result<()> {
    let needed = (rows.frame as u64)
        .checked_mul(columns.frame as u64)
        .and_then(|pixels| pixels.checked_mul(BLEND_BYTES_A_PIXEL))
        .context("The map's size overflows")?;
    if let Some(memory) = memory {
        ensure!(
            needed <= memory,
            "The read {} blends a frame of {} x {} pixels in memory, about {:.1} GiB at {BLEND_BYTES_A_PIXEL} \
             bytes a pixel; this machine has {:.1} GiB",
            reading.name(),
            rows.frame,
            columns.frame,
            needed as f64 / (1u64 << 30) as f64,
            memory as f64 / (1u64 << 30) as f64
        );
    }
    Ok(())
}

/// The rows of the frame that one row of windows reads: sixteen planes from the read's first,
/// in the stack's order, at most 128 rows by the frame's width.
struct Band {
    /// The window row it holds (the windows' origin row in the frame).
    origin: Option<usize>,
    /// Its first row in the frame.
    top: usize,
    pixels: Array3<u8>,
}
impl Band {
    fn new() -> Self {
        Self {
            origin: None,
            top: 0,
            pixels: Array3::zeros((0, 0, 0)),
        }
    }
    /// Holds the rows that a window with origin row `y` reads before its reflection:
    /// `y - 16 .. y + 112`, cut at the frame's edges as `crop` cuts them.
    fn load(
        &mut self,
        stack: &Stack,
        first: usize,
        rows: &Axis,
        columns: &Axis,
        y: usize,
    ) -> Result<()> {
        if self.origin == Some(y) {
            return Ok(());
        }
        let top = y.saturating_sub(MARGIN);
        let bottom = (y + model::WINDOW - MARGIN).min(rows.frame);
        let mut pixels = Array3::<u8>::zeros((model::DEPTH, bottom - top, columns.frame));
        // The band's rows that lie in the stack; the others are the frame's zeros.
        let from = top.max(rows.front);
        let to = bottom.min(rows.front + rows.length);
        if from < to {
            let mut scratch = vec![0u8; (to - from) * stack.width];
            for plane in 0..model::DEPTH {
                stack.read_rows(first + plane, from - rows.front, &mut scratch)?;
                for (i, row) in scratch.chunks_exact(stack.width).enumerate() {
                    pixels
                        .slice_mut(s![
                            plane,
                            from - top + i,
                            columns.front..columns.front + stack.width
                        ])
                        .assign(&aview1(row));
                }
            }
        }
        *self = Self {
            origin: Some(y),
            top,
            pixels,
        };
        Ok(())
    }
}

/// Which pixels of the stack have surface in any of the sixteen planes from `first`: what
/// `support_mask` says of a stack in memory. The order of the planes does not matter.
fn support(stack: &Stack, first: usize) -> Result<Vec<bool>> {
    let mut mask = vec![false; stack.height * stack.width];
    let rows_a_step = ((1 << 22) / stack.width).max(1);
    let mut scratch = vec![0u8; rows_a_step * stack.width];
    for plane in first..first + model::DEPTH {
        let mut row = 0;
        while row < stack.height {
            let rows = rows_a_step.min(stack.height - row);
            let part = &mut scratch[..rows * stack.width];
            stack.read_rows(plane, row, part)?;
            for (seen, &v) in mask[row * stack.width..].iter_mut().zip(part.iter()) {
                *seen |= v != 0;
            }
            row += rows;
        }
    }
    Ok(mask)
}

/// Cuts a frame's values back to the stack's pixels, in place.
fn cut(mut values: Vec<f32>, rows: &Axis, columns: &Axis) -> Vec<f32> {
    if rows.frame == rows.length && columns.frame == columns.length {
        return values;
    }
    for y in 0..rows.length {
        let from = (y + rows.front) * columns.frame + columns.front;
        values.copy_within(from..from + columns.length, y * columns.length);
    }
    values.truncate(rows.length * columns.length);
    values
}

/// One read's map and counts; the fields are `Prediction`'s.
pub struct Pass {
    /// `H x W`, the stack's own pixels.
    pub probabilities: Vec<f32>,
    pub frame: (usize, usize),
    pub total: usize,
    pub run: usize,
    pub skipped: usize,
    pub seconds: f64,
    pub forward_seconds: f64,
}
/// One read: `predict`'s loop over the read's frame. `forward` is the network: the
/// normalised values of `count` windows in, `count * 96 * 96` probabilities out.
pub fn pass(
    stack: &Stack,
    reading: &Reading,
    stride: usize,
    batch_size: usize,
    mut forward: impl FnMut(Vec<f32>, usize) -> Result<Vec<f32>>,
) -> Result<Pass> {
    let rows = Axis::new(stack.height, reading.offset.0, stride);
    let columns = Axis::new(stack.width, reading.offset.1, stride);
    let frame = (rows.frame, columns.frame);
    // Within a band the read's sixteen planes are planes 0 to 15.
    let planes = plane_indices(model::DEPTH, 0, reading.order == Order::Reverse)?;
    plane_indices(stack.planes, reading.first, false)?;
    let ys = axis_starts(frame.0, stride);
    let xs = axis_starts(frame.1, stride);
    let origins: Vec<_> = ys
        .into_iter()
        .flat_map(|y| xs.iter().map(move |&x| (y, x)))
        .collect();
    let kernel = hann96();
    let mut n = vec![0f32; frame.0 * frame.1];
    let mut d = vec![0f32; frame.0 * frame.1];
    let mut band = Band::new();
    let (mut run, mut skipped, mut forward_seconds) = (0, 0, 0.0);
    let name = reading.name();
    let start = Instant::now();
    for positions in origins.chunks(batch_size) {
        let mut raw = Vec::new();
        let mut active = Vec::new();
        for &(y, x) in positions {
            if band.origin.is_some_and(|row| row != y) {
                eprintln!(
                    "{name}: {}/{} windows; run {run}, skipped {skipped}; {:.2}s",
                    run + skipped + active.len(),
                    origins.len(),
                    start.elapsed().as_secs_f64()
                );
            }
            band.load(stack, reading.first, &rows, &columns, y)?;
            let patch = crop(&band.pixels, &planes, y - band.top, x);
            if patch.iter().all(|&v| v == 0) {
                skipped += 1;
                add_window(&mut n, &mut d, frame, (y, x), &kernel, None);
            } else {
                raw.extend(patch);
                active.push((y, x));
            }
        }
        if !active.is_empty() {
            let values = normalise(&raw);
            let t = Instant::now();
            let p = forward(values, active.len())?;
            forward_seconds += t.elapsed().as_secs_f64();
            ensure!(
                p.len() == active.len() * OUTPUT * OUTPUT,
                "Network output has the wrong size"
            );
            for (p, &origin) in p.as_chunks::<{ OUTPUT * OUTPUT }>().0.iter().zip(&active) {
                add_window(&mut n, &mut d, frame, origin, &kernel, Some(p));
            }
            run += active.len();
        }
    }
    drop(band);
    let n = cut(n, &rows, &columns);
    let d = cut(d, &rows, &columns);
    let mask = support(stack, reading.first)?;
    let probabilities = finish_blend(&n, &d, &mask);
    ensure!(
        probabilities
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "Invalid blended probabilities"
    );
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{name}: {} windows; run {run}, skipped {skipped}; {seconds:.2}s",
        origins.len()
    );
    Ok(Pass {
        probabilities,
        frame,
        total: origins.len(),
        run,
        skipped,
        seconds,
        forward_seconds,
    })
}

/// What a loaded network adds to the records.
struct Loaded {
    used: Value,
    inventory: Value,
    convolution: &'static str,
    precision: Precision,
    half_plan: Option<Value>,
    /// The record of the self-check that ran before the checkpoint was loaded (`checked`).
    check: Value,
    load_seconds: f64,
    /// Seconds one window's values take to the device and back, median of five.
    window_round_trip_seconds: f64,
}

/// One run of the command: what it reads, and where its records go.
struct Session<'a> {
    checkpoint: &'a Path,
    checkpoint_hash: String,
    stack_path: &'a Path,
    stack: Stack,
    stack_hash: String,
    stack_hash_seconds: f64,
    out: &'a Path,
    options: &'a ReadOptions,
    list: Vec<Reading>,
    binary_hash: String,
    total_start: Instant,
}
impl Session<'_> {
    fn shape(&self) -> [usize; 3] {
        [self.stack.planes, self.stack.height, self.stack.width]
    }
    fn half_plan(&self) -> Value {
        match self.options.base.precision {
            Precision::Half | Precision::Split => self.options.base.plan.record(),
            Precision::Float32 => Value::Null,
        }
    }
    /// Everything a read's map depends on. A complete read is skipped when its record
    /// carries exactly this, and is an error otherwise.
    fn inputs(&self, reading: &Reading) -> Value {
        let o = &self.options.base;
        json!({
            "stack_sha256": self.stack_hash,
            "input_shape_phw": self.shape(),
            "checkpoint_sha256": self.checkpoint_hash,
            "first_plane": reading.first,
            "order": reading.order.name(),
            "grid_offset": [reading.offset.0, reading.offset.1],
            "stride": o.stride,
            "batch_size": o.batch_size,
            "backend": o.backend,
            "precision": o.precision.name(),
            "convolution_asked": o.conv.name(),
            "half_plan": self.half_plan(),
            "write": self.options.write.name(),
        })
    }
    /// The record of a read that is complete in OUT_DIR, after checking that it was made
    /// from this run's inputs; `None` for a read still to be made.
    fn complete(&self, reading: &Reading) -> Result<Option<Value>> {
        let folder = self.out.join(reading.name());
        if fs::symlink_metadata(&folder).is_err() {
            return Ok(None);
        }
        let path = folder.join("complete.json");
        let record: Value = serde_json::from_slice(&fs::read(&path).with_context(|| {
            format!(
                "{} exists without a complete.json: not a read of this command",
                folder.display()
            )
        })?)
        .with_context(|| format!("Reading {}", path.display()))?;
        let (was, now) = (&record["inputs"], self.inputs(reading));
        if *was != now {
            let differing: Vec<&str> = now
                .as_object()
                .into_iter()
                .flatten()
                .filter(|&(key, value)| was.get(key) != Some(value))
                .map(|(key, _)| key.as_str())
                .collect();
            bail!(
                "The read {} in {} was made from other inputs ({}); nothing was changed",
                reading.name(),
                self.out.display(),
                differing.join(", ")
            );
        }
        Ok(Some(record))
    }
    /// Makes the reads that are not complete, at most `max_reads` of them, and writes
    /// `read.json` after each.
    fn make(
        &self,
        loaded: &Loaded,
        mut forward: impl FnMut(Vec<f32>, usize) -> Result<Vec<f32>>,
    ) -> Result<Value> {
        let o = &self.options.base;
        let mut made = Vec::new();
        for reading in &self.list {
            if self.complete(reading)?.is_some() {
                continue;
            }
            if self
                .options
                .max_reads
                .is_some_and(|most| made.len() >= most)
            {
                break;
            }
            let name = reading.name();
            let partial = self.out.join(format!("{name}.partial"));
            if fs::symlink_metadata(&partial).is_ok() {
                // What an interrupted run of this command left of this read.
                fs::remove_dir_all(&partial)?;
            }
            fs::create_dir(&partial)?;
            let read_start = Instant::now();
            let p = pass(&self.stack, reading, o.stride, o.batch_size, &mut forward)?;
            let record = self.write(reading, loaded, p, &partial, read_start)?;
            fs::rename(&partial, self.out.join(&name))?;
            eprintln!(
                "{name}: complete; {} s a window run",
                record["seconds_per_run_window"]
            );
            made.push(name);
            self.list_reads(Some(loaded), &made)?;
        }
        self.list_reads(Some(loaded), &made)
    }
    /// Writes one read's maps and its `complete.json` into `folder`.
    fn write(
        &self,
        reading: &Reading,
        loaded: &Loaded,
        p: Pass,
        folder: &Path,
        read_start: Instant,
    ) -> Result<Value> {
        let o = &self.options.base;
        let (h, w) = (self.stack.height, self.stack.width);
        let min = p
            .probabilities
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let max = p
            .probabilities
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut hashes = [Value::Null, Value::Null];
        let mut written = Vec::new();
        if self.options.write != Maps::Float32 {
            let rounded = p
                .probabilities
                .iter()
                .map(|&p| round_probability(p))
                .collect();
            let path = folder.join("probabilities-u8.npy");
            write_npy(&path, &Array2::<u8>::from_shape_vec((h, w), rounded)?)?;
            File::open(&path)?.sync_all()?;
            hashes[1] = file_hash(&path)?.into();
            written.push("probabilities-u8.npy");
        }
        if self.options.write != Maps::U8 {
            let path = folder.join("probabilities.npy");
            write_npy(&path, &Array2::from_shape_vec((h, w), p.probabilities)?)?;
            File::open(&path)?.sync_all()?;
            hashes[0] = file_hash(&path)?.into();
            written.push("probabilities.npy");
        }
        let planes = plane_indices(
            self.stack.planes,
            reading.first,
            reading.order == Order::Reverse,
        )?;
        let rows = Axis::new(h, reading.offset.0, o.stride);
        let columns = Axis::new(w, reading.offset.1, o.stride);
        let mut record = json!({
            "schema_version": 1,
            "tool": "ink-burn",
            "command": "read",
            "read": reading.name(),
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": loaded.inventory["checkpoint_sha256"],
            "expected_checkpoint_sha256": o.checkpoint_sha256,
            "stack": self.stack_path,
            "stack_sha256": self.stack_hash,
            "input_shape_phw": self.shape(),
            "output_shape_hw": [h, w],
            "first_plane": reading.first,
            "reverse": reading.order == Order::Reverse,
            "order": reading.order.name(),
            "planes_used_in_input_order": planes,
            "grid_offset": [reading.offset.0, reading.offset.1],
            "zeros_in_front_rows_columns": [rows.front, columns.front],
            "zeros_behind_rows_columns": [
                rows.frame - rows.front - rows.length,
                columns.frame - columns.front - columns.length,
            ],
            "frame_shape_hw": [p.frame.0, p.frame.1],
            "stride": o.stride,
            "batch_size": o.batch_size,
            "backend": o.backend,
            "backend_used": loaded.used,
            "convolution": loaded.convolution,
            "precision": loaded.precision.name(),
            "blend": "pixel-centred Hann96",
            "window_size": model::WINDOW,
            "output_window_size": OUTPUT,
            "context_margin": MARGIN,
            "clip": [0, 200],
            "divisor": 255,
        });
        // In two parts: one `json!` of this length passes the macro recursion limit.
        let counts = json!({
            "windows_total": p.total,
            "windows_run": p.run,
            "windows_skipped": p.skipped,
            "seconds": p.seconds,
            "forward_seconds": p.forward_seconds,
            "seconds_per_run_window":
                if p.run > 0 { Some(p.forward_seconds / p.run as f64) } else { None },
            "load_seconds": loaded.load_seconds,
            "total_seconds": read_start.elapsed().as_secs_f64(),
            "peak_memory": peak_memory(),
            "parameter_count": loaded.inventory["parameter_count"],
            "tensors_consumed_once": loaded.inventory["tensors_consumed_once"],
            "probability_range": [min, max],
            "probabilities_sha256": hashes[0],
            "probabilities_u8_sha256": hashes[1],
            "written": written,
            "binary_sha256": self.binary_hash,
            "inputs": self.inputs(reading),
        });
        if let (Value::Object(record), Value::Object(counts)) = (&mut record, counts) {
            record.extend(counts);
        }
        if loaded.precision == Precision::Half {
            record["half_precision"] = HALF_DESCRIPTION.into();
            record["half_plan"] = loaded.half_plan.clone().unwrap_or(Value::Null);
        }
        if loaded.precision == Precision::Split {
            record["split_precision"] = SPLIT_DESCRIPTION.into();
            record["half_plan"] = loaded.half_plan.clone().unwrap_or(Value::Null);
        }
        crate::record_plan_file(&mut record, o.plan_file.as_ref(), &o.plan);
        // Which arithmetic the float32 products ran in, as the self-check measured it.
        record["float32_arithmetic"] = loaded.check["float32_arithmetic"].clone();
        record["matrix_product"] = loaded.check["matrix_product"].clone();
        record["selfcheck_seconds"] = loaded.check["seconds"].clone();
        record["selfcheck"] = loaded.check.clone();
        crate::write_json(&folder.join("complete.json"), &record)?;
        Ok(record)
    }
    /// Writes `OUT_DIR/read.json`: the list's reads, complete or pending, and this run.
    fn list_reads(&self, loaded: Option<&Loaded>, made: &[String]) -> Result<Value> {
        let o = &self.options.base;
        let mut reads = Vec::new();
        let (mut complete, mut seconds, mut windows) = (0, 0.0, 0);
        for reading in &self.list {
            let name = reading.name();
            let mut row = json!({
                "read": name,
                "first_plane": reading.first,
                "order": reading.order.name(),
                "grid_offset": [reading.offset.0, reading.offset.1],
            });
            match self.complete(reading)? {
                Some(record) => {
                    complete += 1;
                    seconds += record["seconds"].as_f64().unwrap_or(0.0);
                    windows += record["windows_run"].as_u64().unwrap_or(0);
                    row["status"] = "complete".into();
                    row["made_in_this_run"] = made.contains(&name).into();
                    for key in [
                        "planes_used_in_input_order",
                        "frame_shape_hw",
                        "windows_total",
                        "windows_run",
                        "windows_skipped",
                        "seconds",
                        "forward_seconds",
                        "seconds_per_run_window",
                        "probabilities_sha256",
                        "probabilities_u8_sha256",
                        "binary_sha256",
                    ] {
                        row[key] = record[key].clone();
                    }
                }
                None => row["status"] = "pending".into(),
            }
            reads.push(row);
        }
        let mut this_run = json!({
            "reads_made": made,
            "stack_hash_seconds": self.stack_hash_seconds,
            "wall_seconds": self.total_start.elapsed().as_secs_f64(),
            "peak_memory": peak_memory(),
            "binary_sha256": self.binary_hash,
        });
        if let Some(loaded) = loaded {
            this_run["backend_used"] = loaded.used.clone();
            this_run["load_seconds"] = loaded.load_seconds.into();
            this_run["selfcheck_seconds"] = loaded.check["seconds"].clone();
            this_run["float32_arithmetic"] = loaded.check["float32_arithmetic"].clone();
            this_run["matrix_product"] = loaded.check["matrix_product"].clone();
            this_run["window_to_device_and_back_seconds"] = loaded.window_round_trip_seconds.into();
        }
        let listing = json!({
            "schema_version": 1,
            "tool": "ink-burn",
            "command": "read",
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_hash,
            "stack": self.stack_path,
            "stack_sha256": self.stack_hash,
            "input_shape_phw": self.shape(),
            "output_shape_hw": [self.stack.height, self.stack.width],
            "first_planes": self.options.first_planes,
            "orders": self.options.orders.iter().map(|order| order.name()).collect::<Vec<_>>(),
            "grid_offsets": self.options.grid_offsets.iter().map(|&(r, c)| [r, c]).collect::<Vec<_>>(),
            "write": self.options.write.name(),
            "stride": o.stride,
            "batch_size": o.batch_size,
            "backend": o.backend,
            "precision": o.precision.name(),
            "convolution_asked": o.conv.name(),
            "half_plan": self.half_plan(),
            "plan_file": o.plan_file.as_ref().map(|file| file.record(&o.plan)),
            "reads_total": self.list.len(),
            "reads_complete": complete,
            "reads_pending": self.list.len() - complete,
            "seconds_of_the_complete_reads": seconds,
            "windows_run_in_the_complete_reads": windows,
            "this_run": this_run,
            "reads": reads,
        });
        // Replaced whole: a reader of the file sees the old listing or the new one.
        let path = self.out.join("read.json");
        let fresh = self.out.join("read.json.new");
        let mut file = File::create(&fresh)?;
        file.write_all(&serde_json::to_vec_pretty(&listing)?)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        fs::rename(&fresh, &path)?;
        Ok(listing)
    }
}

/// Seconds one window's values take to the device and back, median of five: what a stack
/// kept on the device would save a window at most.
fn window_round_trip<B: ConvBackend>(device: &B::Device) -> Result<f64> {
    let values = normalise(&bench_input(1));
    let shape = [1, 1, model::DEPTH, model::WINDOW, model::WINDOW];
    let mut seconds = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        let back =
            Tensor::<B, 5>::from_data(TensorData::new(values.clone(), shape), device).into_data();
        seconds.push(t.elapsed().as_secs_f64());
        ensure!(
            back.num_elements() == values.len(),
            "A window came back from the device with another size"
        );
    }
    seconds.sort_by(f64::total_cmp);
    Ok(median(&seconds))
}

struct OnBackend<'a> {
    session: Session<'a>,
}
impl backend::Job for OnBackend<'_> {
    type Output = Value;
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<Value> {
        let session = self.session;
        let o = &session.options.base;
        let check = checked::<B>(&device, o.conv, o.precision, &o.plan, o.batch_size)?;
        let load_start = Instant::now();
        let (network, inventory) = load_network::<B>(
            session.checkpoint,
            &o.checkpoint_sha256,
            &device,
            o.conv,
            o.precision,
            &o.plan,
        )?;
        let loaded = Loaded {
            used,
            inventory,
            convolution: network.conv().name(),
            precision: network.precision(),
            half_plan: (network.precision() != Precision::Float32)
                .then(|| network.half_plan().record()),
            check,
            load_seconds: load_start.elapsed().as_secs_f64(),
            window_round_trip_seconds: window_round_trip::<B>(&device)?,
        };
        session.make(&loaded, |values, count| {
            forward_windows(&network, &device, values, count)
        })
    }
}

/// Reads `stack_path` once for every (first plane, order, grid offset) of `o`, into `out`.
pub fn read(checkpoint: &Path, stack_path: &Path, out: &Path, o: &ReadOptions) -> Result<Value> {
    let total_start = Instant::now();
    validate_options(&o.base)?;
    ensure!(
        o.max_reads != Some(0),
        "--max-reads must be positive when given"
    );
    let list = readings(o)?;
    let stack = Stack::open(stack_path)?;
    let memory = physical_memory();
    for reading in &list {
        plane_indices(stack.planes, reading.first, false).with_context(|| {
            format!(
                "First plane {} needs layers {} to {} of a stack of {}",
                reading.first,
                reading.first,
                reading.first + model::DEPTH - 1,
                stack.planes
            )
        })?;
        check_frame(
            reading,
            &Axis::new(stack.height, reading.offset.0, o.base.stride),
            &Axis::new(stack.width, reading.offset.1, o.base.stride),
            memory,
        )?;
    }
    let hash_start = Instant::now();
    let stack_hash = file_hash(stack_path)?;
    let stack_hash_seconds = hash_start.elapsed().as_secs_f64();
    let checkpoint_hash = file_hash(checkpoint)
        .with_context(|| format!("Opening the checkpoint {}", checkpoint.display()))?;
    ensure!(
        checkpoint_hash.eq_ignore_ascii_case(&o.base.checkpoint_sha256),
        "Checkpoint SHA-256 mismatch: {checkpoint_hash}; expected {}",
        o.base.checkpoint_sha256
    );
    if fs::symlink_metadata(out).is_err() {
        fs::create_dir(out)?;
    }
    let session = Session {
        checkpoint,
        checkpoint_hash,
        stack_path,
        stack,
        stack_hash,
        stack_hash_seconds,
        out,
        options: o,
        list,
        binary_hash: file_hash(&std::env::current_exe()?)?,
        total_start,
    };
    // Before anything is made: every read already there must be this run's.
    let mut pending = 0;
    for reading in &session.list {
        pending += usize::from(session.complete(reading)?.is_none());
    }
    eprintln!(
        "{} reads, {pending} to make; stack {:?}, SHA-256 {}",
        session.list.len(),
        session.shape(),
        session.stack_hash
    );
    let listing = if pending == 0 {
        session.list_reads(None, &[])?
    } else {
        backend::run(
            &o.base.backend,
            o.base.tune_cache.as_deref(),
            OnBackend { session },
        )?
    };
    println!("{}", serde_json::to_string_pretty(&listing)?);
    Ok(listing)
}

/// Compares `size` pixels of float32 map A from `a_origin` with as many of map B from
/// `b_origin`: how many values differ in any bit and where, and `compare`'s measures.
pub fn compare_part(
    a_path: &Path,
    b_path: &Path,
    a_origin: (usize, usize),
    b_origin: (usize, usize),
    size: (usize, usize),
) -> Result<Value> {
    let load = |path: &Path| -> Result<Array2<f32>> {
        let map: ArrayD<f32> = read_npy(path)
            .with_context(|| format!("Expected a float32 .npy: {}", path.display()))?;
        Ok(map.into_dimensionality()?)
    };
    let (a, b) = (load(a_path)?, load(b_path)?);
    ensure!(size.0 > 0 && size.1 > 0, "An empty part");
    for (map, origin, name) in [(&a, a_origin, "A"), (&b, b_origin, "B")] {
        ensure!(
            origin.0 + size.0 <= map.dim().0 && origin.1 + size.1 <= map.dim().1,
            "The part lies outside map {name}, which is {} x {}",
            map.dim().0,
            map.dim().1
        );
    }
    let a = a.slice(s![
        a_origin.0..a_origin.0 + size.0,
        a_origin.1..a_origin.1 + size.1
    ]);
    let b = b.slice(s![
        b_origin.0..b_origin.0 + size.0,
        b_origin.1..b_origin.1 + size.1
    ]);
    ensure!(
        a.iter().chain(b.iter()).all(|v| v.is_finite()),
        "Non-finite values"
    );
    let count = a.len() as f64;
    let mean_a = a.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
    let mean_b = b.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
    let (mut greatest, mut sum_abs) = (0f64, 0f64);
    let (mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64);
    let (mut equal, mut one_step, mut further, mut differing) = (0u64, 0u64, 0u64, 0u64);
    // The smallest rectangle of the part that holds every differing value.
    let mut bounds: Option<[usize; 4]> = None;
    for ((position, &x), &y) in a.indexed_iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() {
            differing += 1;
            let (row, column) = position;
            let [top, bottom, left, right] = bounds.unwrap_or([row, row, column, column]);
            bounds = Some([
                top.min(row),
                bottom.max(row),
                left.min(column),
                right.max(column),
            ]);
        }
        let difference = (f64::from(x) - f64::from(y)).abs();
        greatest = greatest.max(difference);
        sum_abs += difference;
        let (dx, dy) = (f64::from(x) - mean_a, f64::from(y) - mean_b);
        aa += dx * dx;
        bb += dy * dy;
        ab += dx * dy;
        match round_probability(x).abs_diff(round_probability(y)) {
            0 => equal += 1,
            1 => one_step += 1,
            _ => further += 1,
        }
    }
    let r = (aa > 0.0 && bb > 0.0).then(|| ab / (aa * bb).sqrt());
    Ok(json!({
        "a": a_path,
        "b": b_path,
        "a_origin_row_column": [a_origin.0, a_origin.1],
        "b_origin_row_column": [b_origin.0, b_origin.1],
        "size_rows_columns": [size.0, size.1],
        "pixels": a.len(),
        "values_differing_in_any_bit": differing,
        "differing_rows_of_the_part_first_last":
            bounds.map(|[top, bottom, _, _]| [top, bottom]),
        "differing_columns_of_the_part_first_last":
            bounds.map(|[_, _, left, right]| [left, right]),
        "max_absolute_difference": greatest,
        "mean_absolute_difference": sum_abs / count,
        "pearson_r": r,
        "u8_equal_share": equal as f64 / count,
        "u8_within_one_step_share": (equal + one_step) as f64 / count,
        "u8_equal": equal,
        "u8_one_step": one_step,
        "u8_further": further,
    }))
}

/// `ROWS:COLS` as two numbers.
fn pair(text: &str) -> Result<(usize, usize)> {
    let (rows, columns) = text
        .split_once(':')
        .with_context(|| format!("Expected ROWS:COLS, got {text}"))?;
    Ok((rows.parse()?, columns.parse()?))
}
/// Flags after the positional arguments, as `(name, value)`.
fn flags(arguments: &[String]) -> Result<Vec<(&str, &str)>> {
    ensure!(
        arguments.len().is_multiple_of(2),
        "A flag has no value\n{USAGE}"
    );
    Ok(arguments
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[flag, value]| (flag.as_str(), value.as_str()))
        .collect())
}
/// The two commands of this module, from the command line: `a[0]` names the command.
pub fn command(a: &[String]) -> Result<()> {
    match a.first().map(String::as_str) {
        Some("read") if a.len() >= 4 => {
            let mut o = ReadOptions::default();
            for (flag, value) in flags(&a[4..])? {
                match flag {
                    "--first-planes" => {
                        o.first_planes = value
                            .split(',')
                            .map(|n| n.parse().context("--first-planes takes numbers"))
                            .collect::<Result<_>>()?
                    }
                    "--orders" => {
                        o.orders = value.split(',').map(Order::parse).collect::<Result<_>>()?
                    }
                    "--grid-offsets" => {
                        o.grid_offsets = value.split(',').map(pair).collect::<Result<_>>()?
                    }
                    "--write" => o.write = Maps::parse(value)?,
                    "--max-reads" => o.max_reads = Some(value.parse()?),
                    "--stride" => o.base.stride = value.parse()?,
                    "--batch-size" => o.base.batch_size = value.parse()?,
                    "--backend" => o.base.backend = value.into(),
                    "--checkpoint-sha256" => o.base.checkpoint_sha256 = value.into(),
                    "--tune-cache" => o.base.tune_cache = Some(PathBuf::from(value)),
                    "--conv" => o.base.conv = ConvChoice::parse(value)?,
                    "--precision" => o.base.precision = Precision::parse(value)?,
                    "--plan" => (o.base.plan, o.base.plan_file) = crate::layers::chosen(value)?,
                    "--norm" => o.base.plan.norm = NormKind::parse(value)?,
                    "--upsample" => o.base.plan.upsample = UpsampleKind::parse(value)?,
                    "--kernel" => o.base.plan.set_kernel(value)?,
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            read(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]), &o)?;
        }
        Some("compare-part") if a.len() >= 3 => {
            let (mut a_origin, mut b_origin, mut size) = ((0, 0), (0, 0), None);
            for (flag, value) in flags(&a[3..])? {
                match flag {
                    "--a-origin" => a_origin = pair(value)?,
                    "--b-origin" => b_origin = pair(value)?,
                    "--size" => size = Some(pair(value)?),
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            let report = compare_part(
                Path::new(&a[1]),
                Path::new(&a[2]),
                a_origin,
                b_origin,
                size.context("compare-part needs --size ROWS:COLS")?,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        _ => bail!("{USAGE}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{support_mask, test_scratch as scratch};
    use std::cell::Cell;

    /// A stack of noise with surface missing in places: nowhere in the top right block (200
    /// rows by 220 columns of a 300 x 420 stack, room for whole windows to be empty), and in
    /// the first eight planes only in a block at the bottom left.
    fn noisy_stack(planes: usize, height: usize, width: usize) -> Array3<u8> {
        let mut state = 7;
        let mut v = Array3::from_shape_fn((planes, height, width), |_| {
            (model::split_mix(&mut state) >> 56) as u8
        });
        v.slice_mut(s![.., ..2 * height / 3, width / 2 - 10..])
            .fill(0);
        v.slice_mut(s![8.., height - 80.., ..90]).fill(0);
        v
    }
    /// In place of the model: each window's 96 x 96 values depend on the order of its planes,
    /// on its centre, on its margin's corners and on all of its pixels.
    fn network(values: Vec<f32>, count: usize) -> Result<Vec<f32>> {
        let plane = model::WINDOW * model::WINDOW;
        let window = model::DEPTH * plane;
        assert_eq!(values.len(), count * window);
        let mut out = Vec::with_capacity(count * OUTPUT * OUTPUT);
        for w in values.chunks_exact(window) {
            let mean = w.iter().sum::<f32>() / window as f32;
            let corners = w[0] + w[window - 1];
            for y in 0..OUTPUT {
                for x in 0..OUTPUT {
                    let at = (MARGIN + y) * model::WINDOW + MARGIN + x;
                    let centre: f32 = (0..model::DEPTH)
                        .map(|z| (z + 1) as f32 * w[z * plane + at])
                        .sum();
                    out.push((centre / 136.0 * 0.5 + mean * 0.3 + corners * 0.1).clamp(0.0, 1.0));
                }
            }
        }
        Ok(out)
    }
    /// `predict`'s loop on a stack in memory, with `network` in place of the model: what
    /// `infer` does with a stack, first plane 0. Returns the map, and the windows run and
    /// skipped.
    fn infer_in_memory(
        volume: &Array3<u8>,
        reverse: bool,
        stride: usize,
        batch_size: usize,
    ) -> (Vec<f32>, usize, usize) {
        let (_, h, w) = volume.dim();
        let planes = plane_indices(volume.dim().0, 0, reverse).unwrap();
        let ys = axis_starts(h, stride);
        let xs = axis_starts(w, stride);
        let origins: Vec<_> = ys
            .into_iter()
            .flat_map(|y| xs.iter().map(move |&x| (y, x)))
            .collect();
        let kernel = hann96();
        let mask = support_mask(volume, &planes);
        let (mut n, mut d) = (vec![0f32; h * w], vec![0f32; h * w]);
        let (mut run, mut skipped) = (0, 0);
        for positions in origins.chunks(batch_size) {
            let (mut raw, mut active) = (Vec::new(), Vec::new());
            for &(y, x) in positions {
                let patch = crop(volume, &planes, y, x);
                if patch.iter().all(|&v| v == 0) {
                    skipped += 1;
                    add_window(&mut n, &mut d, (h, w), (y, x), &kernel, None);
                } else {
                    raw.extend(patch);
                    active.push((y, x));
                }
            }
            if !active.is_empty() {
                let p = network(normalise(&raw), active.len()).unwrap();
                for (p, &origin) in p.as_chunks::<{ OUTPUT * OUTPUT }>().0.iter().zip(&active) {
                    add_window(&mut n, &mut d, (h, w), origin, &kernel, Some(p));
                }
                run += active.len();
            }
        }
        (finish_blend(&n, &d, &mask), run, skipped)
    }
    /// The frame of a read, built in memory by the rule of the module's first lines: 17
    /// layers cut from `first` (seventeen, or as many as there are), zeros in
    /// front and behind on an axis with an offset.
    fn frame_in_memory(
        volume: &Array3<u8>,
        first: usize,
        offset: (usize, usize),
        stride: usize,
    ) -> (Array3<u8>, (usize, usize)) {
        let (p, h, w) = volume.dim();
        let layers = (p - first).min(17);
        let axis = |length: usize, k: usize| {
            if k == 0 {
                (0, length)
            } else {
                (stride - k, (stride - k + length).div_ceil(stride) * stride)
            }
        };
        let ((top, rows), (left, columns)) = (axis(h, offset.0), axis(w, offset.1));
        let mut frame = Array3::zeros((layers, rows, columns));
        frame
            .slice_mut(s![.., top..top + h, left..left + w])
            .assign(&volume.slice(s![first..first + layers, .., ..]));
        (frame, (top, left))
    }

    #[test]
    fn a_stack_is_read_from_its_file_and_others_are_refused() -> Result<()> {
        let v = Array3::from_shape_fn((3, 5, 7), |(z, y, x)| (z * 100 + y * 10 + x) as u8);
        let path = scratch("read-stack.npy")?;
        write_npy(&path, &v)?;
        let stack = Stack::open(&path)?;
        assert_eq!((stack.planes, stack.height, stack.width), (3, 5, 7));
        // Rows 3 and 4 of plane 2: 230..236 and 240..246.
        let mut rows = vec![0u8; 14];
        stack.read_rows(2, 3, &mut rows)?;
        assert_eq!(rows[..7], [230, 231, 232, 233, 234, 235, 236]);
        assert_eq!(rows[7..], [240, 241, 242, 243, 244, 245, 246]);
        // The mask of planes 0 to 15 of a 16-plane stack is `support_mask`'s.
        let mut v = Array3::<u8>::zeros((17, 3, 40));
        v[(0, 0, 0)] = 1;
        v[(15, 2, 39)] = 9;
        v[(16, 1, 1)] = 1;
        write_npy(&path, &v)?;
        let stack = Stack::open(&path)?;
        let mask = support(&stack, 0)?;
        assert_eq!(mask, support_mask(&v, &plane_indices(17, 0, false)?));
        assert_eq!(mask.iter().filter(|&&m| m).count(), 2);
        assert_eq!(support(&stack, 1)?.iter().filter(|&&m| m).count(), 2);
        // Not uint8, not three axes, cut short, not a .npy at all.
        write_npy(&path, &Array3::<f32>::zeros((3, 5, 7)))?;
        let error = Stack::open(&path).err().context("float32")?.to_string();
        assert!(error.contains("Expected uint8"), "{error}");
        write_npy(&path, &Array2::<u8>::zeros((5, 7)))?;
        let error = Stack::open(&path).err().context("two axes")?.to_string();
        assert!(error.contains("shape [5, 7]"), "{error}");
        write_npy(&path, &Array3::<u8>::zeros((3, 5, 7)))?;
        let bytes = fs::read(&path)?;
        fs::write(&path, &bytes[..bytes.len() - 1])?;
        let error = Stack::open(&path).err().context("short")?.to_string();
        assert!(error.contains("length"), "{error}");
        fs::write(&path, b"not a stack")?;
        assert!(Stack::open(&path).is_err());
        fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn frames_hand_worked() {
        let axis = |length, offset| {
            let a = Axis::new(length, offset, 64);
            (a.front, a.frame)
        };
        // No offset: the axis as it is, whatever its length.
        assert_eq!(axis(2624, 0), (0, 2624));
        assert_eq!(axis(2600, 0), (0, 2600));
        // 23 rows: 41 zeros in front, 41 + 2624 = 2665, the next multiple of 64 is 2688.
        // Windows start at frame rows 0, 64, ...: stack rows -41, 23, 87, ...
        assert_eq!(axis(2624, 23), (41, 2688));
        assert_eq!(axis_starts(2688, 64)[..3], [0, 64, 128]);
        // 26 columns on the whole winding 071 of PHerc1203 (9140 columns, or 9152 as cut):
        // 38 zeros in front, and the frame ends at column 9216 - 38 = 9178 of the stack,
        // where region 1's padded stack ends (4570 + 4608).
        assert_eq!(axis(9140, 26), (38, 9216));
        assert_eq!(axis(9152, 26), (38, 9216));
        assert_eq!(axis(9152, 37), (27, 9216));
        // One short of the stride, and a stack shorter than a window.
        assert_eq!(axis(4608, 63), (1, 4672));
        assert_eq!(axis(100, 1), (63, 192));
        // Cutting a frame of 3 x 4 with one zero in front on each axis back to 2 x 2.
        let rows = Axis {
            front: 1,
            length: 2,
            frame: 3,
        };
        let columns = Axis {
            front: 1,
            length: 2,
            frame: 4,
        };
        let frame: Vec<f32> = (0..12).map(|i| i as f32).collect();
        assert_eq!(cut(frame, &rows, &columns), [5.0, 6.0, 9.0, 10.0]);
    }

    #[test]
    fn a_read_is_infer_on_its_frame_to_the_bit() -> Result<()> {
        let volume = noisy_stack(21, 300, 420);
        let path = scratch("read-noisy.npy")?;
        write_npy(&path, &volume)?;
        let stack = Stack::open(&path)?;
        // (first plane, reverse, grid offset, stride, batch size)
        let cases = [
            (0, false, (0, 0), 64, 1),
            (3, true, (0, 0), 64, 1),
            (4, false, (23, 37), 64, 1),
            (2, true, (63, 1), 64, 1),
            (4, true, (0, 26), 64, 3),
            (5, false, (5, 0), 64, 2),
            (1, false, (10, 47), 48, 2),
        ];
        let mut skipped_somewhere = false;
        for (first, reverse, offset, stride, batch_size) in cases {
            let reading = Reading {
                first,
                order: if reverse {
                    Order::Reverse
                } else {
                    Order::Reading
                },
                offset,
            };
            let p = pass(&stack, &reading, stride, batch_size, network)?;
            let (frame, (top, left)) = frame_in_memory(&volume, first, offset, stride);
            let (map, run, skipped) = infer_in_memory(&frame, reverse, stride, batch_size);
            let (_, rows, columns) = frame.dim();
            assert_eq!(p.frame, (rows, columns), "{reading:?}");
            assert_eq!((p.run, p.skipped), (run, skipped), "{reading:?}");
            assert_eq!(p.total, run + skipped);
            assert!(run > 0);
            skipped_somewhere |= skipped > 0;
            // The read's pixel (y, x) is the frame's pixel (top + y, left + x), bit for bit.
            assert_eq!(p.probabilities.len(), 300 * 420);
            let mut differing = 0;
            for y in 0..300 {
                for x in 0..420 {
                    let expected = map[(top + y) * columns + left + x];
                    differing +=
                        usize::from(p.probabilities[y * 420 + x].to_bits() != expected.to_bits());
                }
            }
            assert_eq!(differing, 0, "{reading:?}");
            // The frame's zeros hold no ink, and the map is not empty.
            let outside = (0..rows)
                .flat_map(|y| (0..columns).map(move |x| (y, x)))
                .filter(|&(y, x)| y < top || y >= top + 300 || x < left || x >= left + 420)
                .all(|(y, x)| map[y * columns + x] == 0.0);
            assert!(outside && p.probabilities.iter().any(|&v| v > 0.0));
        }
        assert!(skipped_somewhere);
        // A first plane whose sixteen layers the stack does not have.
        let reading = Reading {
            first: 6,
            order: Order::Reading,
            offset: (0, 0),
        };
        assert!(pass(&stack, &reading, 64, 1, network).is_err());
        fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn reads_are_listed_named_and_refused() -> Result<()> {
        let mut o = ReadOptions {
            first_planes: vec![5, 3],
            orders: vec![Order::Reading, Order::Reverse],
            grid_offsets: vec![(0, 0), (23, 37)],
            ..ReadOptions::default()
        };
        let names: Vec<String> = readings(&o)?.iter().map(Reading::name).collect();
        assert_eq!(
            names,
            [
                "p5-reading-g0x0",
                "p5-reading-g23x37",
                "p5-reverse-g0x0",
                "p5-reverse-g23x37",
                "p3-reading-g0x0",
                "p3-reading-g23x37",
                "p3-reverse-g0x0",
                "p3-reverse-g23x37"
            ]
        );
        assert_eq!(pair("23:37")?, (23, 37));
        assert!(pair("23").is_err() && pair("a:1").is_err());
        assert!(Order::parse("control").is_err() && Maps::parse("u16").is_err());
        // The defaults: reading order, the grid where it is, 8-bit maps; no first plane.
        let d = ReadOptions::default();
        assert_eq!(
            (d.orders, d.grid_offsets, d.write),
            (vec![Order::Reading], vec![(0, 0)], Maps::U8)
        );
        assert!(readings(&ReadOptions::default()).is_err());
        // A read named twice, and an offset that is not below the stride.
        o.first_planes = vec![5, 5];
        assert!(readings(&o).unwrap_err().to_string().contains("twice"));
        o.first_planes = vec![5];
        o.grid_offsets = vec![(0, 64)];
        assert!(readings(&o).unwrap_err().to_string().contains("stride"));
        // A frame this machine could not blend.
        let big = Axis::new(1 << 20, 0, 64);
        let reading = Reading {
            first: 0,
            order: Order::Reading,
            offset: (0, 0),
        };
        let error = check_frame(&reading, &big, &big, Some(1 << 30)).unwrap_err();
        assert!(error.to_string().contains("this machine has 1.0 GiB"));
        assert!(check_frame(&reading, &big, &big, Some(1 << 44)).is_ok());
        assert!(physical_memory().is_some_and(|bytes| bytes > 1 << 30));
        Ok(())
    }

    #[test]
    fn reads_are_recorded_resumed_and_refused_for_other_inputs() -> Result<()> {
        let volume = noisy_stack(20, 150, 210);
        let stack_path = scratch("read-records.npy")?;
        write_npy(&stack_path, &volume)?;
        let out = scratch("read-records")?;
        fs::create_dir(&out)?;
        let options = |max_reads, write| ReadOptions {
            first_planes: vec![2, 4],
            orders: vec![Order::Reading, Order::Reverse],
            grid_offsets: vec![(0, 0), (23, 37)],
            write,
            max_reads,
            ..ReadOptions::default()
        };
        let loaded = Loaded {
            used: json!({"backend": "none"}),
            inventory: json!({"checkpoint_sha256": "c", "parameter_count": 1, "tensors_consumed_once": true}),
            convolution: "auto",
            precision: Precision::Float32,
            half_plan: None,
            check: json!({"seconds": 0.5, "float32_arithmetic": "float32", "matrix_product": "none"}),
            load_seconds: 0.0,
            window_round_trip_seconds: 0.0,
        };
        fn open<'a>(
            o: &'a ReadOptions,
            stack_path: &'a Path,
            out: &'a Path,
            stack_hash: &str,
        ) -> Result<Session<'a>> {
            Ok(Session {
                checkpoint: Path::new("checkpoint"),
                checkpoint_hash: "c".into(),
                stack_path,
                stack: Stack::open(stack_path)?,
                stack_hash: stack_hash.into(),
                stack_hash_seconds: 0.0,
                out,
                options: o,
                list: readings(o)?,
                binary_hash: "b".into(),
                total_start: Instant::now(),
            })
        }
        let session = |o, stack_hash| open(o, &stack_path, &out, stack_hash);
        let passes = Cell::new(0);
        let counted = |values: Vec<f32>, count: usize| {
            passes.set(passes.get() + 1);
            network(values, count)
        };
        // Three reads of eight, then the rest, then nothing left to do.
        let o = options(Some(3), Maps::Both);
        let listing = session(&o, "s")?.make(&loaded, counted)?;
        assert_eq!(
            (
                listing["reads_complete"].as_u64(),
                listing["reads_pending"].as_u64()
            ),
            (Some(3), Some(5))
        );
        assert_eq!(listing["reads"][2]["status"], "complete");
        assert_eq!(listing["reads"][3]["status"], "pending");
        assert_eq!(
            listing["this_run"]["reads_made"],
            json!(["p2-reading-g0x0", "p2-reading-g23x37", "p2-reverse-g0x0"])
        );
        let after_three = passes.get();
        assert!(after_three > 0);
        // Something an interrupted run left of the next read is cleared away.
        fs::create_dir(out.join("p2-reverse-g23x37.partial"))?;
        fs::write(
            out.join("p2-reverse-g23x37.partial/probabilities.npy"),
            b"half",
        )?;
        let o = options(None, Maps::Both);
        let listing = session(&o, "s")?.make(&loaded, counted)?;
        assert_eq!(listing["reads_pending"], 0);
        assert_eq!(
            listing["this_run"]["reads_made"].as_array().map(Vec::len),
            Some(5)
        );
        assert_eq!(listing["reads"][0]["made_in_this_run"], false);
        assert_eq!(listing["reads"][7]["made_in_this_run"], true);
        assert!(fs::symlink_metadata(out.join("p2-reverse-g23x37.partial")).is_err());
        let after_eight = passes.get();
        let listing = session(&o, "s")?.make(&loaded, counted)?;
        assert_eq!(passes.get(), after_eight);
        assert_eq!(listing["reads_complete"], 8);
        assert_eq!(listing["this_run"]["reads_made"], json!([]));
        assert_eq!(
            listing,
            serde_json::from_slice::<Value>(&fs::read(out.join("read.json"))?)?
        );
        // One read's record and maps: the planes in the order they went in, the frame.
        let record: Value =
            serde_json::from_slice(&fs::read(out.join("p4-reverse-g23x37/complete.json"))?)?;
        assert_eq!(record["first_plane"], 4);
        assert_eq!(record["order"], "reverse");
        assert_eq!(record["reverse"], true);
        assert_eq!(
            record["planes_used_in_input_order"],
            json!((4..20).rev().collect::<Vec<_>>())
        );
        assert_eq!(record["grid_offset"], json!([23, 37]));
        assert_eq!(record["zeros_in_front_rows_columns"], json!([41, 27]));
        assert_eq!(record["zeros_behind_rows_columns"], json!([1, 19]));
        assert_eq!(record["frame_shape_hw"], json!([192, 256]));
        assert_eq!(record["output_shape_hw"], json!([150, 210]));
        assert_eq!(
            record["written"],
            json!(["probabilities-u8.npy", "probabilities.npy"])
        );
        // What the self-check before the first window found, under `infer`'s names. A
        // float32 read has no plan.
        assert_eq!(record["float32_arithmetic"], "float32");
        assert_eq!(record["matrix_product"], "none");
        assert_eq!(record["selfcheck_seconds"], 0.5);
        assert_eq!(record["selfcheck"], loaded.check);
        assert!(record.get("half_plan").is_none() && record.get("plan_file").is_none());
        assert!(record["inputs"]["half_plan"].is_null());
        assert_eq!(listing["this_run"]["selfcheck_seconds"], 0.5);
        let map: Array2<f32> = read_npy(out.join("p4-reverse-g23x37/probabilities.npy"))?;
        let rounded: Array2<u8> = read_npy(out.join("p4-reverse-g23x37/probabilities-u8.npy"))?;
        assert_eq!(map.dim(), (150, 210));
        assert!(
            map.iter()
                .zip(&rounded)
                .all(|(&p, &r)| round_probability(p) == r)
        );
        assert_eq!(
            record["probabilities_sha256"],
            file_hash(&out.join("p4-reverse-g23x37/probabilities.npy"))?
        );
        // The same read by `pass` alone is that map.
        let reading = Reading {
            first: 4,
            order: Order::Reverse,
            offset: (23, 37),
        };
        let again = pass(&Stack::open(&stack_path)?, &reading, 64, 1, network)?;
        assert!(
            map.iter()
                .zip(&again.probabilities)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        // Other inputs: another stack, another stride, other maps asked for. Nothing is made.
        let error = session(&o, "another")?.make(&loaded, counted).unwrap_err();
        assert!(
            error.to_string().contains("other inputs (stack_sha256)"),
            "{error}"
        );
        let mut other = options(None, Maps::Both);
        other.base.stride = 80;
        let error = session(&other, "s")?.make(&loaded, counted).unwrap_err();
        assert!(
            error.to_string().contains("other inputs (stride)"),
            "{error}"
        );
        let other = options(None, Maps::U8);
        let error = session(&other, "s")?.make(&loaded, counted).unwrap_err();
        assert!(
            error.to_string().contains("other inputs (write)"),
            "{error}"
        );
        assert_eq!(passes.get(), after_eight);
        // A folder with a read's name that this command did not finish is not touched.
        fs::remove_file(out.join("p2-reading-g0x0/complete.json"))?;
        let error = session(&o, "s")?.make(&loaded, counted).unwrap_err();
        assert!(
            error.to_string().contains("without a complete.json"),
            "{error}"
        );
        // Only the 8-bit map, in a fresh folder.
        fs::remove_dir_all(&out)?;
        fs::create_dir(&out)?;
        let mut o = options(Some(1), Maps::U8);
        o.first_planes = vec![4];
        let listing = session(&o, "s")?.make(&loaded, counted)?;
        assert!(listing["reads"][0]["probabilities_sha256"].is_null());
        assert!(listing["reads"][0]["probabilities_u8_sha256"].is_string());
        assert!(fs::symlink_metadata(out.join("p4-reading-g0x0/probabilities.npy")).is_err());
        fs::remove_dir_all(&out)?;
        fs::remove_file(stack_path)?;
        Ok(())
    }

    #[test]
    fn a_split_read_records_its_plan_and_the_file_it_came_from() -> Result<()> {
        let stack_path = scratch("read-split.npy")?;
        write_npy(&stack_path, &noisy_stack(18, 100, 130))?;
        let out = scratch("read-split")?;
        fs::create_dir(&out)?;
        // A plan file: the record of `r4`, as any run's `half_plan` gives it.
        let plan_path = scratch("read-split-plan.json")?;
        fs::write(
            &plan_path,
            serde_json::to_vec(&crate::layers::named("r4")?.record())?,
        )?;
        let mut o = ReadOptions {
            first_planes: vec![1],
            ..ReadOptions::default()
        };
        o.base.precision = Precision::Split;
        (o.base.plan, o.base.plan_file) =
            crate::layers::chosen(&format!("@{}", plan_path.display()))?;
        let plan = o.base.plan.record();
        let loaded = Loaded {
            used: json!({"backend": "none"}),
            inventory: json!({"checkpoint_sha256": "c", "parameter_count": 1, "tensors_consumed_once": true}),
            convolution: "implicit-gemm",
            precision: Precision::Split,
            half_plan: Some(plan.clone()),
            check: json!({"seconds": 0.5, "float32_arithmetic": "float32", "matrix_product": "none"}),
            load_seconds: 0.0,
            window_round_trip_seconds: 0.0,
        };
        let session = |o| -> Result<Session> {
            Ok(Session {
                checkpoint: Path::new("checkpoint"),
                checkpoint_hash: "c".into(),
                stack_path: &stack_path,
                stack: Stack::open(&stack_path)?,
                stack_hash: "s".into(),
                stack_hash_seconds: 0.0,
                out: &out,
                options: o,
                list: readings(o)?,
                binary_hash: "b".into(),
                total_start: Instant::now(),
            })
        };
        let listing = session(&o)?.make(&loaded, network)?;
        let file = json!({
            "path": plan_path,
            "sha256": file_hash(&plan_path)?,
            "changed_after_reading": false,
        });
        assert_eq!(listing["precision"], "split");
        assert_eq!(listing["half_plan"], plan);
        assert_eq!(listing["plan_file"], file);
        // The read's record says `split` as `infer`'s does: the arithmetic in words, the
        // plan under half's key, and no `half_precision`.
        let record: Value =
            serde_json::from_slice(&fs::read(out.join("p1-reading-g0x0/complete.json"))?)?;
        assert_eq!(record["precision"], "split");
        assert_eq!(record["split_precision"], SPLIT_DESCRIPTION);
        assert!(record.get("half_precision").is_none());
        assert_eq!(record["half_plan"], plan);
        assert_eq!(record["plan_file"], file);
        assert_eq!(record["inputs"]["precision"], "split");
        assert_eq!(record["inputs"]["half_plan"], plan);
        assert_eq!(record["float32_arithmetic"], "float32");
        // The plan is among a read's inputs in split as in half: asked again with one
        // kernel changed after the file was read, the complete read is another's.
        let mut changed = o.clone();
        changed.base.plan.set_kernel("level2=sync-strided/cmma")?;
        let error = session(&changed)?.make(&loaded, network).unwrap_err();
        assert!(
            error.to_string().contains("other inputs (half_plan)"),
            "{error}"
        );
        fs::remove_dir_all(&out)?;
        fs::remove_file(stack_path)?;
        fs::remove_file(plan_path)?;
        Ok(())
    }

    #[test]
    fn compare_part_hand_worked() -> Result<()> {
        // A is 3 x 4 with value row + column / 10; B is A's columns 1 to 3 moved one row
        // down in a 4 x 3 map of zeros, with one value a bit off and one value far off.
        let a = Array2::from_shape_fn((3, 4), |(y, x)| y as f32 * 0.25 + x as f32 * 0.0625);
        let mut b = Array2::<f32>::zeros((4, 3));
        b.slice_mut(s![1.., ..]).assign(&a.slice(s![.., 1..]));
        b[(2, 1)] = f32::from_bits(b[(2, 1)].to_bits() + 1);
        b[(3, 2)] += 0.5;
        let (a_path, b_path) = (scratch("part-a.npy")?, scratch("part-b.npy")?);
        write_npy(&a_path, &a)?;
        write_npy(&b_path, &b)?;
        let report = compare_part(&a_path, &b_path, (0, 1), (1, 0), (3, 3))?;
        assert_eq!(report["pixels"], 9);
        assert_eq!(report["values_differing_in_any_bit"], 2);
        assert_eq!(
            report["differing_rows_of_the_part_first_last"],
            json!([1, 2])
        );
        assert_eq!(
            report["differing_columns_of_the_part_first_last"],
            json!([1, 2])
        );
        assert_eq!(report["max_absolute_difference"], 0.5);
        assert_eq!(report["u8_further"], 1);
        // The part without those two values is equal to the bit.
        let report = compare_part(&a_path, &b_path, (0, 1), (1, 0), (1, 3))?;
        assert_eq!(report["values_differing_in_any_bit"], 0);
        assert!(report["differing_rows_of_the_part_first_last"].is_null());
        assert_eq!(report["max_absolute_difference"], 0.0);
        // A part that leaves a map.
        assert!(compare_part(&a_path, &b_path, (0, 2), (1, 0), (3, 3)).is_err());
        assert!(compare_part(&a_path, &b_path, (0, 0), (0, 0), (0, 3)).is_err());
        fs::remove_file(a_path)?;
        fs::remove_file(b_path)?;
        Ok(())
    }
}
