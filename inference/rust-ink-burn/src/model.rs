//! The Studio model (model.py:8-53, DeepResidualUNet(deeper=False)) on Burn tensors,
//! inference only. Tensor names, shapes and order follow `training/rust-ink-studio/src/model.rs`.
//!
//! The network is built from the library's operations (`burn_kernels::ops`: `Conv`, `Norm`,
//! `normed`, the upsampling) and has their two forward passes. In float32
//! (`Precision::Float32`) the tensors are `[B,C,D,H,W]` and the convolutions go by the
//! kernel `--conv` names. In half (`Precision::Half`) the tensors are kept channels last,
//! `[B,D,H,W,C]`, the layout Burn's convolution kernels read and write, so that nothing is
//! copied between layouts; the input of each 3x3x3 convolution is cast to float16 just
//! before it and its weights were cast once when the network was built; GroupNorm, SiLU,
//! the sums of the residual blocks, the upsampling, the 1x1x1 convolutions and the head
//! are float32.
//!
//! Split (`Precision::Split`) is the half pass with another 3x3x3 convolution: the float32
//! input and the float32 weights are each two float16 tensors, a head and a remainder
//! (`split`), and the convolution is three of half's, added in float32
//! (`Conv::forward_parts`). The weights are taken apart once when the network is built.
use crate::conv::{ConvBackend, ConvChoice, Precision};
use crate::file_hash;
use crate::layers::{HalfPlan, UpsampleKind};
use crate::product::{ProductKernel, TEST_HOOK};
use anyhow::{Context, Result, ensure};
use burn_tensor::{Tensor, backend::Backend};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

// The operations the network is built from, and the names this module had for them.
pub(crate) use burn_kernels::ops::{Conv, Convolution, Maker, Norm, normed, tensor};
pub use burn_kernels::ops::{
    WeightSource, group_norm_silu, group_norm_silu_last, upsample_to, upsample_to_last,
};
pub use burn_kernels::split_mix;

pub const RELEASE_HASH: &str = "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90";
pub const PARAMETER_COUNT: usize = 223_355_921;
pub const TENSOR_COUNT: usize = 214;
pub const DEPTH: usize = 16;
pub const WINDOW: usize = 128;
const WIDTHS: [usize; 5] = [48, 96, 192, 384, 640];
const ENCODER_BLOCKS: [usize; 5] = [2, 3, 4, 5, 6];
const DECODER_BLOCKS: [usize; 4] = [3, 3, 2, 2];

/// Reads the safetensors header, validates contiguous storage, then streams one
/// tensor at a time. No pickle, interpreter, or second full-checkpoint RAM copy.
pub struct Weights {
    file: File,
    data_start: u64,
    remaining: BTreeMap<String, Value>,
    pub sha256: String,
    pub inventory: Vec<Value>,
    parameters: usize,
}
impl Weights {
    pub fn open(path: &Path, expected_hash: &str) -> Result<Self> {
        ensure!(
            expected_hash.len() == 64 && expected_hash.bytes().all(|b| b.is_ascii_hexdigit()),
            "Expected SHA-256 must have 64 hexadecimal digits"
        );
        let sha256 = file_hash(path)?;
        ensure!(
            sha256.eq_ignore_ascii_case(expected_hash),
            "Checkpoint SHA-256 mismatch: {sha256}; expected {expected_hash}"
        );
        let mut file = File::open(path)?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let header_size = u64::from_le_bytes(prefix);
        ensure!(
            (2..=16_777_216).contains(&header_size),
            "Invalid safetensors header size"
        );
        let data_start = header_size + 8;
        let file_size = file.metadata()?.len();
        ensure!(data_start <= file_size, "Truncated safetensors header");
        let mut header = vec![0; header_size as usize];
        file.read_exact(&mut header)?;
        let object: Value = serde_json::from_slice(&header)?;
        let mut remaining = BTreeMap::new();
        let mut ranges = Vec::new();
        for (name, row) in object.as_object().context("Expected safetensors object")? {
            if name == "__metadata__" {
                continue;
            }
            ensure!(row["dtype"] == "F32", "Non-F32 tensor: {name}");
            let dims = row["shape"].as_array().context("Missing shape")?;
            let mut elements = 1u64;
            for d in dims {
                let d = d.as_u64().context("Invalid dimension")?;
                ensure!(d > 0 && d <= i64::MAX as u64, "Invalid dimension: {name}");
                elements = elements.checked_mul(d).context("Shape overflow")?;
            }
            let offsets = row["data_offsets"].as_array().context("Missing offsets")?;
            ensure!(offsets.len() == 2, "Invalid offsets: {name}");
            let start = offsets[0].as_u64().context("Invalid offset")?;
            let end = offsets[1].as_u64().context("Invalid offset")?;
            ensure!(
                start <= end
                    && end <= file_size - data_start
                    && end - start == elements.checked_mul(4).context("Size overflow")?,
                "Storage bounds/size: {name}"
            );
            ranges.push((start, end));
            remaining.insert(name.clone(), row.clone());
        }
        ranges.sort_unstable();
        let mut end = 0;
        for (start, next) in ranges {
            ensure!(
                start == end,
                "Overlapping or non-contiguous safetensors storage"
            );
            end = next;
        }
        ensure!(
            end == file_size - data_start,
            "Unaccounted safetensors bytes"
        );
        Ok(Self {
            file,
            data_start,
            remaining,
            sha256,
            inventory: Vec::new(),
            parameters: 0,
        })
    }
    pub fn finish(&self) -> Result<Value> {
        ensure!(
            self.remaining.is_empty(),
            "Unexpected tensors: {:?}",
            self.remaining.keys()
        );
        ensure!(
            self.parameters == PARAMETER_COUNT,
            "Parameter count {} != {PARAMETER_COUNT}",
            self.parameters
        );
        ensure!(
            self.inventory.len() == TENSOR_COUNT,
            "Tensor count {} != {TENSOR_COUNT}",
            self.inventory.len()
        );
        Ok(json!({
            "checkpoint_sha256": self.sha256,
            "tensors_total": self.inventory.len(),
            "tensors_consumed_once": self.inventory.len(),
            "unaccounted": 0,
            "parameter_count": self.parameters,
            "tensors": self.inventory,
        }))
    }
}
impl WeightSource for Weights {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let row = self
            .remaining
            .remove(name)
            .with_context(|| format!("Missing or multiply consumed tensor: {name}"))?;
        ensure!(
            row["shape"] == json!(shape),
            "Wrong shape: {name}: {} != {:?}",
            row["shape"],
            shape
        );
        let n = shape.iter().product::<usize>();
        let mut raw = vec![0; n * 4];
        let offset = row["data_offsets"][0].as_u64().context("Invalid offset")?;
        self.file.seek(SeekFrom::Start(self.data_start + offset))?;
        self.file.read_exact(&mut raw)?;
        // Safetensors is little endian; from_le_bytes is right on every target.
        let values: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Non-finite parameter: {name}"
        );
        self.parameters += n;
        self.inventory
            .push(json!({"name":name,"shape":shape,"dtype":"F32","elements":n,"consumed":1}));
        Ok(values)
    }
}

/// GroupNorm's group count in the Studio model: gcd(32, channels).
pub const fn group_count(channels: usize) -> usize {
    let (mut a, mut b) = (32, channels);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// How a network on `device` computes with `conv` and `precision` (`ops::Convolution`),
/// with this program's test hook for the float32 matrix products (`product::TEST_HOOK`).
pub(crate) fn convolution<B: ConvBackend>(
    device: &B::Device,
    conv: ConvChoice,
    precision: Precision,
) -> Result<Convolution<B>> {
    Ok(Convolution::new(device, conv, precision)?.with_product_hook(TEST_HOOK))
}

struct Block<B: Backend> {
    n1: Norm<B>,
    c1: Conv<B>,
    n2: Norm<B>,
    c2: Conv<B>,
}
impl<B: ConvBackend> Block<B> {
    fn new(s: &mut impl WeightSource, maker: &Maker<B>, name: &str, c: usize) -> Result<Self> {
        Ok(Self {
            n1: Norm::new(
                s,
                maker.device,
                &format!("{name}.branch.0"),
                c,
                group_count(c),
            )?,
            c1: Conv::new(
                s,
                maker,
                &format!("{name}.branch.2"),
                c,
                c,
                3,
                [1; 3],
                false,
            )?,
            n2: Norm::new(
                s,
                maker.device,
                &format!("{name}.branch.3"),
                c,
                group_count(c),
            )?,
            c2: Conv::new(
                s,
                maker,
                &format!("{name}.branch.6"),
                c,
                c,
                3,
                [1; 3],
                false,
            )?,
        })
    }
    fn forward(&self, x: Tensor<B, 5>, convolution: &Convolution<B>) -> Result<Tensor<B, 5>> {
        let y = self.c1.forward(self.n1.forward(x.clone()), convolution)?;
        Ok(x.add(self.c2.forward(self.n2.forward(y), convolution)?))
    }
    fn forward_last(&self, x: Tensor<B, 5>, convolution: &Convolution<B>) -> Result<Tensor<B, 5>> {
        let y = normed(&self.n1, &self.c1, x.clone(), convolution)?;
        Ok(x.add(normed(&self.n2, &self.c2, y, convolution)?))
    }
}
struct Stage<B: Backend> {
    norm: Norm<B>,
    conv: Conv<B>,
}
impl<B: ConvBackend> Stage<B> {
    fn forward(&self, x: Tensor<B, 5>, convolution: &Convolution<B>) -> Result<Tensor<B, 5>> {
        self.conv.forward(self.norm.forward(x), convolution)
    }
    fn forward_last(&self, x: Tensor<B, 5>, convolution: &Convolution<B>) -> Result<Tensor<B, 5>> {
        normed(&self.norm, &self.conv, x, convolution)
    }
}
pub struct Studio<B: Backend> {
    stem: Conv<B>,
    enc: Vec<Vec<Block<B>>>,
    down: Vec<Stage<B>>,
    up: Vec<Conv<B>>,
    fuse: Vec<Stage<B>>,
    dec: Vec<Vec<Block<B>>>,
    head: Stage<B>,
    /// softmax(depth_logits) as `[1,1,16,1,1]`.
    pub(crate) attention: Tensor<B, 5>,
    pub(crate) convolution: Convolution<B>,
}
impl<B: ConvBackend> Studio<B> {
    /// The network with its weights on `device`, computing in `precision`, its convolutions
    /// by `conv`; in half that is Burn's implicit GEMM (`conv::resolve`).
    pub fn new(
        s: &mut impl WeightSource,
        device: &B::Device,
        conv: ConvChoice,
        precision: Precision,
    ) -> Result<Self> {
        let convolution = convolution(device, conv, precision)?;
        let conv = convolution.choice;
        let maker = &Maker {
            device,
            conv,
            precision,
        };
        let stem = Conv::new(s, maker, "stem", 1, WIDTHS[0], 3, [1; 3], false)?;
        let mut enc = Vec::new();
        let mut down = Vec::new();
        for i in 0..5 {
            enc.push(
                (0..ENCODER_BLOCKS[i])
                    .map(|j| Block::new(s, maker, &format!("enc.{i}.{j}"), WIDTHS[i]))
                    .collect::<Result<_>>()?,
            );
            if i < 4 {
                down.push(Stage {
                    norm: Norm::new(
                        s,
                        device,
                        &format!("down.{i}.0"),
                        WIDTHS[i],
                        group_count(WIDTHS[i]),
                    )?,
                    conv: Conv::new(
                        s,
                        maker,
                        &format!("down.{i}.2"),
                        WIDTHS[i],
                        WIDTHS[i + 1],
                        3,
                        [if i == 0 { 1 } else { 2 }, 2, 2],
                        false,
                    )?,
                });
            }
        }
        let mut up = Vec::new();
        let mut fuse = Vec::new();
        let mut dec = Vec::new();
        for (j, i) in (0..4).rev().enumerate() {
            up.push(Conv::new(
                s,
                maker,
                &format!("up.{j}"),
                WIDTHS[i + 1],
                WIDTHS[i],
                1,
                [1; 3],
                false,
            )?);
            fuse.push(Stage {
                norm: Norm::new(
                    s,
                    device,
                    &format!("fuse.{j}.0"),
                    WIDTHS[i] * 2,
                    group_count(WIDTHS[i] * 2),
                )?,
                conv: Conv::new(
                    s,
                    maker,
                    &format!("fuse.{j}.2"),
                    WIDTHS[i] * 2,
                    WIDTHS[i],
                    1,
                    [1; 3],
                    false,
                )?,
            });
            dec.push(
                (0..DECODER_BLOCKS[j])
                    .map(|k| Block::new(s, maker, &format!("dec.{j}.{k}"), WIDTHS[i]))
                    .collect::<Result<_>>()?,
            );
        }
        let head = Stage {
            norm: Norm::new(s, device, "head.0", WIDTHS[0], group_count(WIDTHS[0]))?,
            conv: Conv::new(s, maker, "head.2", WIDTHS[0], 1, 1, [1; 3], true)?,
        };
        let attention = tensor(
            softmax(&s.take("depth_logits", &[DEPTH])?),
            [1, 1, DEPTH, 1, 1],
            device,
        );
        Ok(Self {
            stem,
            enc,
            down,
            up,
            fuse,
            dec,
            head,
            attention,
            convolution,
        })
    }
    /// The same network computing its half pass by `plan`. The float32 network has
    /// nothing to choose there and refuses any plan but the default.
    pub fn with_half_plan(mut self, plan: HalfPlan) -> Result<Self> {
        self.convolution = self.convolution.with_plan(plan)?;
        Ok(self)
    }
    /// How this network computes its half pass.
    pub fn half_plan(&self) -> &HalfPlan {
        &self.convolution.plan
    }
    /// Adds to a record what a `split` network says of itself (`"split_precision"`, and
    /// its plan as `"half_plan"`); nothing for a float32 or a half network.
    pub fn record_split(&self, record: &mut Value) {
        self.convolution.record_split(record);
    }
    /// The kernel of this network's float32 matrix products, and whether the test hook
    /// set it.
    pub fn product_kernel(&self) -> (&ProductKernel, bool) {
        (
            &self.convolution.product,
            self.convolution.product_hook.is_some(),
        )
    }
    /// The convolution kernel this network was built for.
    pub fn conv(&self) -> ConvChoice {
        self.convolution.choice
    }
    /// The precision this network was built for.
    pub fn precision(&self) -> Precision {
        self.convolution.precision
    }
    /// Logits `[B,1,128,128]` for windows `[B,1,16,128,128]`.
    pub fn forward(&self, input: Tensor<B, 5>) -> Result<Tensor<B, 4>> {
        ensure!(
            input.dims()[1..] == [1, DEPTH, WINDOW, WINDOW],
            "Expected B,1,16,128,128 input"
        );
        self.forward_sized(input)
    }
    /// The same network on any `[B,1,16,H,W]` with H and W multiples of 16.
    pub(crate) fn forward_sized(&self, input: Tensor<B, 5>) -> Result<Tensor<B, 4>> {
        self.forward_tapped(input, &mut |_, _| {})
    }
    /// The forward pass, handing `tap` the tensor after each stage under the stage's name:
    /// for finding where two backends (or this port and `ink-studio`) part ways.
    pub(crate) fn forward_tapped(
        &self,
        input: Tensor<B, 5>,
        tap: &mut dyn FnMut(&str, &Tensor<B, 5>),
    ) -> Result<Tensor<B, 4>> {
        let [_, channels, depth, height, width] = input.dims();
        ensure!(
            channels == 1 && depth == DEPTH && height % 16 == 0 && width % 16 == 0,
            "Expected B,1,16,H,W input with H and W multiples of 16"
        );
        // Half and split share the channels-last pass; they differ in its 3x3x3
        // convolution alone.
        if self.convolution.precision != Precision::Float32 {
            return self.forward_half(input, tap);
        }
        let convolution = &self.convolution;
        let mut x = self.stem.forward(input, convolution)?;
        tap("stem", &x);
        let mut skips = Vec::new();
        for (i, blocks) in self.enc.iter().enumerate() {
            for (j, block) in blocks.iter().enumerate() {
                x = block.forward(x, convolution)?;
                tap(&format!("enc.{i}.{j}"), &x);
            }
            if i < 4 {
                skips.push(x.clone());
                x = self.down[i].forward(x, convolution)?;
                tap(&format!("down.{i}"), &x);
            }
        }
        for (i, skip) in skips.into_iter().rev().enumerate() {
            let [_, _, d, h, w] = skip.dims();
            x = upsample_to(x, [d, h, w])?;
            tap(&format!("upsampled.{i}"), &x);
            x = self.up[i].forward(x, convolution)?;
            tap(&format!("up.{i}"), &x);
            x = self.fuse[i].forward(Tensor::cat(vec![x, skip], 1), convolution)?;
            tap(&format!("fuse.{i}"), &x);
            for (j, block) in self.dec[i].iter().enumerate() {
                x = block.forward(x, convolution)?;
                tap(&format!("dec.{i}.{j}"), &x);
            }
        }
        let x = self.head.forward(x, convolution)?;
        tap("head", &x);
        Ok(self.pool(x))
    }
    /// The head's sixteen planes weighed by the depth attention and added up:
    /// `[B,1,16,H,W]` to `[B,1,H,W]`.
    fn pool(&self, x: Tensor<B, 5>) -> Tensor<B, 4> {
        pool(x, self.attention.clone())
    }
    /// The same for the half pass's `[B,16,H,W,1]`.
    fn pool_last(&self, x: Tensor<B, 5>) -> Tensor<B, 4> {
        pool_last(x, self.attention.clone())
    }
    /// The forward pass in half precision, channels last. `tap` is handed each stage's
    /// tensor as `[B,C,D,H,W]`, like the float32 pass's.
    fn forward_half(
        &self,
        input: Tensor<B, 5>,
        tap: &mut dyn FnMut(&str, &Tensor<B, 5>),
    ) -> Result<Tensor<B, 4>> {
        let [batch, _, depth, height, width] = input.dims();
        let convolution = &self.convolution;
        let plan = &convolution.plan;
        let mut tap = |name: &str, x: &Tensor<B, 5>| tap(name, &x.clone().permute([0, 4, 1, 2, 3]));
        // One channel: the same values, read channels last.
        let mut x = self
            .stem
            .forward_last(input.reshape([batch, depth, height, width, 1]), convolution)?;
        tap("stem", &x);
        let mut skips = Vec::new();
        for (i, blocks) in self.enc.iter().enumerate() {
            for (j, block) in blocks.iter().enumerate() {
                x = block.forward_last(x, convolution)?;
                tap(&format!("enc.{i}.{j}"), &x);
            }
            if i < 4 {
                skips.push(x.clone());
                x = self.down[i].forward_last(x, convolution)?;
                tap(&format!("down.{i}"), &x);
            }
        }
        for (i, skip) in skips.into_iter().rev().enumerate() {
            let [_, d, h, w, _] = skip.dims();
            match plan.upsample {
                UpsampleKind::Operations | UpsampleKind::Fused => {
                    x = if plan.upsample == UpsampleKind::Fused {
                        B::upsample_fused(x, [d, h, w])?
                    } else {
                        upsample_to_last(x, [d, h, w])?
                    };
                    tap(&format!("upsampled.{i}"), &x);
                    x = self.up[i].forward_last(x, convolution)?;
                }
                // The 1x1x1 convolution on the small tensor, then the upsampling of half
                // the channels: no stage of the float32 pass matches the tensor between.
                UpsampleKind::UpFirst => {
                    x = B::upsample_fused(self.up[i].forward_last(x, convolution)?, [d, h, w])?;
                }
            }
            tap(&format!("up.{i}"), &x);
            x = self.fuse[i].forward_last(Tensor::cat(vec![x, skip], 4), convolution)?;
            tap(&format!("fuse.{i}"), &x);
            for (j, block) in self.dec[i].iter().enumerate() {
                x = block.forward_last(x, convolution)?;
                tap(&format!("dec.{i}.{j}"), &x);
            }
        }
        let x = self.head.forward_last(x, convolution)?;
        tap("head", &x);
        Ok(self.pool_last(x))
    }
}

/// The head's planes weighed by the depth attention (`[1,1,16,1,1]`) and added up:
/// `[B,1,16,H,W]` to `[B,1,H,W]`.
pub(crate) fn pool<B: Backend>(x: Tensor<B, 5>, attention: Tensor<B, 5>) -> Tensor<B, 4> {
    let [batch, _, _, height, width] = x.dims();
    x.mul(attention)
        .sum_dim(2)
        .reshape([batch, 1, height, width])
}
/// The same for the half pass's `[B,16,H,W,1]`.
pub(crate) fn pool_last<B: Backend>(x: Tensor<B, 5>, attention: Tensor<B, 5>) -> Tensor<B, 4> {
    let [batch, depth, height, width, _] = x.dims();
    x.mul(attention.reshape([1, depth, 1, 1, 1]))
        .sum_dim(1)
        .reshape([batch, 1, height, width])
}

/// Float32 softmax of the sixteen depth logits, on the host.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exponentials: Vec<f32> = logits.iter().map(|v| (v - top).exp()).collect();
    let sum: f32 = exponentials.iter().sum();
    exponentials.iter().map(|v| v / sum).collect()
}

/// Full-size architecture with small deterministic weights; no training. For structural
/// checks and for timing without the released checkpoint.
pub struct RandomWeights {
    pub parameters: usize,
    pub tensors: usize,
    state: u64,
}
impl RandomWeights {
    pub fn new(seed: u64) -> Self {
        Self {
            parameters: 0,
            tensors: 0,
            state: seed,
        }
    }
}
impl WeightSource for RandomWeights {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let n = shape.iter().product::<usize>();
        self.parameters += n;
        self.tensors += 1;
        if name == "depth_logits" {
            return Ok((0..n).map(|i| i as f32 * 0.13).collect());
        }
        if shape.len() == 1 {
            let value = if name.ends_with("weight") { 1.0 } else { 0.0 };
            return Ok(vec![value; n]);
        }
        // Uniform in +-0.003: about the spread of a normal with deviation 0.0017.
        Ok((0..n)
            .map(|_| {
                ((split_mix(&mut self.state) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.006
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_safetensors(path: &Path, header: &Value, values: &[f32]) -> Result<String> {
        let header = serde_json::to_vec(header)?;
        let mut file = File::create(path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        for v in values {
            file.write_all(&v.to_le_bytes())?;
        }
        drop(file);
        file_hash(path)
    }
    use crate::test_scratch as scratch;

    #[test]
    fn reader_refuses_wrong_hash_wrong_shape_missing_and_reuse() -> Result<()> {
        let path = scratch("tiny.safetensors")?;
        let hash = write_safetensors(
            &path,
            &json!({
                "__metadata__": {"format": "pt"},
                "tiny": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "other": {"dtype": "F32", "shape": [1, 3], "data_offsets": [8, 20]},
            }),
            &[1.25, -2.0, 3.0, 4.0, 5.0],
        )?;
        // A wrong hash, and a hash that is not a hash.
        let wrong = if hash.starts_with('0') { "1" } else { "0" }.to_string() + &hash[1..];
        let error = Weights::open(&path, &wrong).err().context("wrong hash")?;
        assert!(error.to_string().contains("SHA-256 mismatch"));
        assert!(Weights::open(&path, "abc").is_err());
        // Left-over tensors are refused.
        let mut weights = Weights::open(&path, &hash)?;
        assert!(
            weights
                .finish()
                .unwrap_err()
                .to_string()
                .contains("Unexpected tensors")
        );
        // A missing tensor, then one consumed twice.
        assert!(
            weights
                .take("missing", &[2])
                .unwrap_err()
                .to_string()
                .contains("Missing or multiply consumed")
        );
        assert_eq!(weights.take("tiny", &[2])?, [1.25, -2.0]);
        assert!(weights.take("tiny", &[2]).is_err());
        assert_eq!(weights.take("other", &[1, 3])?, [3.0, 4.0, 5.0]);
        // Everything consumed once, but this is not the Studio model.
        assert!(
            weights
                .finish()
                .unwrap_err()
                .to_string()
                .contains("Parameter count 5")
        );
        // A wrong shape.
        let mut weights = Weights::open(&path, &hash)?;
        assert!(
            weights
                .take("tiny", &[1, 2])
                .unwrap_err()
                .to_string()
                .contains("Wrong shape")
        );
        drop(weights);
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn reader_refuses_bad_storage_and_values() -> Result<()> {
        let cases = [
            (
                "gap",
                json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}),
                vec![0.0, 1.0],
                "non-contiguous",
            ),
            (
                "trailing",
                json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}),
                vec![0.0, 1.0],
                "Unaccounted",
            ),
            (
                "size",
                json!({"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}),
                vec![0.0, 1.0],
                "Storage bounds/size",
            ),
            (
                "dtype",
                json!({"a": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}),
                vec![0.0, 1.0],
                "Non-F32",
            ),
        ];
        for (name, header, values, message) in cases {
            let path = scratch(&format!("{name}.safetensors"))?;
            let hash = write_safetensors(&path, &header, &values)?;
            let error = Weights::open(&path, &hash).err().context(name)?;
            assert!(error.to_string().contains(message), "{name}: {error}");
            std::fs::remove_file(path)?;
        }
        let path = scratch("nan.safetensors")?;
        let hash = write_safetensors(
            &path,
            &json!({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}),
            &[0.0, f32::NAN],
        )?;
        let mut weights = Weights::open(&path, &hash)?;
        assert!(
            weights
                .take("a", &[2])
                .unwrap_err()
                .to_string()
                .contains("Non-finite")
        );
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn groups_are_the_gcd_with_32() {
        let expected = [
            (48, 16),
            (96, 32),
            (192, 32),
            (384, 32),
            (640, 32),
            (768, 32),
            (1280, 32),
            (6, 2),
            (3, 1),
        ];
        for (channels, groups) in expected {
            assert_eq!(group_count(channels), groups);
        }
    }

    #[test]
    fn softmax_hand_values() {
        // exp(0), exp(ln 3) -> 1/4, 3/4.
        let p = softmax(&[0.0, 3f32.ln()]);
        assert!((p[0] - 0.25).abs() < 1e-6 && (p[1] - 0.75).abs() < 1e-6);
        let p = softmax(&[1000.0, 1000.0, 1000.0, 1000.0]);
        assert!(p.iter().all(|v| (v - 0.25).abs() < 1e-7));
    }
}
