//! model.py:8-53, DeepResidualUNet(deeper=False), inference only.
use crate::file_hash;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use tch::{Device, Kind, Tensor};

pub const RELEASE_HASH: &str = "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90";
pub const PARAMETER_COUNT: usize = 223_355_921;

pub trait WeightSource {
    fn take(&mut self, name: &str, shape: &[i64]) -> Result<Tensor>;
}

/// Reads the safetensors header, validates contiguous storage, then streams one
/// tensor at a time. No pickle, interpreter, or second full-checkpoint RAM copy.
pub struct Weights {
    file: File,
    data_start: u64,
    remaining: BTreeMap<String, Value>,
    pub sha256: String,
    pub inventory: Vec<Value>,
    parameters: usize,
    device: Device,
}
impl Weights {
    pub fn open(path: &Path, expected_hash: &str, device: Device) -> Result<Self> {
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
            device,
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
        Ok(
            json!({"checkpoint_sha256":self.sha256,"tensors_total":self.inventory.len(),"tensors_consumed_once":self.inventory.len(),"unaccounted":0,"parameter_count":self.parameters,"tensors":self.inventory}),
        )
    }
}
impl WeightSource for Weights {
    fn take(&mut self, name: &str, shape: &[i64]) -> Result<Tensor> {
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
        let n = shape.iter().product::<i64>() as usize;
        let mut raw = vec![0; n * 4];
        self.file.seek(SeekFrom::Start(
            self.data_start + row["data_offsets"][0].as_u64().unwrap(),
        ))?;
        self.file.read_exact(&mut raw)?;
        // Safetensors is little endian. All supported native targets are little endian.
        ensure!(
            cfg!(target_endian = "little"),
            "Big-endian target unsupported"
        );
        let t = Tensor::f_from_data_size(&raw, shape, Kind::Float)?;
        ensure!(
            bool::try_from(t.isfinite().all())?,
            "Non-finite parameter: {name}"
        );
        self.parameters += n;
        self.inventory
            .push(json!({"name":name,"shape":shape,"dtype":"F32","elements":n,"consumed":1}));
        Ok(t.f_to_device(self.device)?)
    }
}

struct Conv {
    w: Tensor,
    b: Option<Tensor>,
    stride: [i64; 3],
    padding: i64,
}
impl Conv {
    fn new(
        s: &mut impl WeightSource,
        name: &str,
        input: i64,
        out: i64,
        k: i64,
        stride: [i64; 3],
        bias: bool,
    ) -> Result<Self> {
        Ok(Self {
            w: s.take(&format!("{name}.weight"), &[out, input, k, k, k])?,
            b: if bias {
                Some(s.take(&format!("{name}.bias"), &[out])?)
            } else {
                None
            },
            stride,
            padding: k / 2,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.f_conv3d(
            &self.w,
            self.b.as_ref(),
            self.stride,
            [self.padding; 3],
            [1; 3],
            1,
        )?)
    }
}
struct Norm {
    w: Tensor,
    b: Tensor,
    groups: i64,
}
impl Norm {
    fn new(s: &mut impl WeightSource, name: &str, channels: i64) -> Result<Self> {
        let (mut a, mut b) = (32, channels);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Ok(Self {
            w: s.take(&format!("{name}.weight"), &[channels])?,
            b: s.take(&format!("{name}.bias"), &[channels])?,
            groups: a,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(
            x.f_group_norm(self.groups, Some(&self.w), Some(&self.b), 1e-5, true)?
                .f_silu()?,
        )
    }
}
struct Block {
    n1: Norm,
    c1: Conv,
    n2: Norm,
    c2: Conv,
}
impl Block {
    fn new(s: &mut impl WeightSource, name: &str, c: i64) -> Result<Self> {
        Ok(Self {
            n1: Norm::new(s, &format!("{name}.branch.0"), c)?,
            c1: Conv::new(s, &format!("{name}.branch.2"), c, c, 3, [1; 3], false)?,
            n2: Norm::new(s, &format!("{name}.branch.3"), c)?,
            c2: Conv::new(s, &format!("{name}.branch.6"), c, c, 3, [1; 3], false)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.c1.forward(&self.n1.forward(x)?)?;
        Ok(x.f_add(&self.c2.forward(&self.n2.forward(&y)?)?)?)
    }
}
struct Stage {
    norm: Norm,
    conv: Conv,
}
impl Stage {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.conv.forward(&self.norm.forward(x)?)
    }
}
pub struct Studio {
    stem: Conv,
    enc: Vec<Vec<Block>>,
    down: Vec<Stage>,
    up: Vec<Conv>,
    fuse: Vec<Stage>,
    dec: Vec<Vec<Block>>,
    head: Stage,
    depth_logits: Tensor,
}
impl Studio {
    pub fn new(s: &mut impl WeightSource) -> Result<Self> {
        let widths = [48, 96, 192, 384, 640];
        let counts = [2, 3, 4, 5, 6];
        let stem = Conv::new(s, "stem", 1, 48, 3, [1; 3], false)?;
        let mut enc = Vec::new();
        let mut down = Vec::new();
        for i in 0..5 {
            enc.push(
                (0..counts[i])
                    .map(|j| Block::new(s, &format!("enc.{i}.{j}"), widths[i]))
                    .collect::<Result<_>>()?,
            );
            if i < 4 {
                down.push(Stage {
                    norm: Norm::new(s, &format!("down.{i}.0"), widths[i])?,
                    conv: Conv::new(
                        s,
                        &format!("down.{i}.2"),
                        widths[i],
                        widths[i + 1],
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
                &format!("up.{j}"),
                widths[i + 1],
                widths[i],
                1,
                [1; 3],
                false,
            )?);
            fuse.push(Stage {
                norm: Norm::new(s, &format!("fuse.{j}.0"), widths[i] * 2)?,
                conv: Conv::new(
                    s,
                    &format!("fuse.{j}.2"),
                    widths[i] * 2,
                    widths[i],
                    1,
                    [1; 3],
                    false,
                )?,
            });
            dec.push(
                (0..[3, 3, 2, 2][j])
                    .map(|k| Block::new(s, &format!("dec.{j}.{k}"), widths[i]))
                    .collect::<Result<_>>()?,
            );
        }
        let head = Stage {
            norm: Norm::new(s, "head.0", 48)?,
            conv: Conv::new(s, "head.2", 48, 1, 1, [1; 3], true)?,
        };
        let depth_logits = s.take("depth_logits", &[16])?;
        Ok(Self {
            stem,
            enc,
            down,
            up,
            fuse,
            dec,
            head,
            depth_logits,
        })
    }
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        ensure!(
            input.size().len() == 5 && input.size()[1..] == [1, 16, 128, 128],
            "Expected B,1,16,128,128 input"
        );
        let mut x = self.stem.forward(input)?;
        let mut skips = Vec::new();
        for (i, blocks) in self.enc.iter().enumerate() {
            for block in blocks {
                x = block.forward(&x)?;
            }
            if i < 4 {
                skips.push(x.shallow_clone());
                x = self.down[i].forward(&x)?;
            }
        }
        for (i, skip) in skips.into_iter().rev().enumerate() {
            x = self.up[i].forward(&x.f_upsample_trilinear3d(
                &skip.size()[2..],
                false,
                None,
                None,
                None,
            )?)?;
            x = self.fuse[i].forward(&Tensor::f_cat(&[x, skip], 1)?)?;
            for block in &self.dec[i] {
                x = block.forward(&x)?;
            }
        }
        let attention = self
            .depth_logits
            .f_softmax(0, Kind::Float)?
            .f_view([1, 1, 16, 1, 1])?;
        Ok(self
            .head
            .forward(&x)?
            .f_mul(&attention)?
            .f_sum_dim_intlist([2].as_slice(), false, Kind::Float)?)
    }
}

/// Full-size architecture, small deterministic random conv weights; no training.
pub struct RandomWeights {
    pub count: usize,
}
impl WeightSource for RandomWeights {
    fn take(&mut self, name: &str, shape: &[i64]) -> Result<Tensor> {
        self.count += shape.iter().product::<i64>() as usize;
        if name == "depth_logits" {
            return Ok(Tensor::arange(16, (Kind::Float, Device::Cpu)) * 0.13);
        }
        if shape.len() == 1 {
            return Ok(if name.ends_with("weight") {
                Tensor::ones(shape, (Kind::Float, Device::Cpu))
            } else {
                Tensor::zeros(shape, (Kind::Float, Device::Cpu))
            });
        }
        Ok(Tensor::randn(shape, (Kind::Float, Device::Cpu)) * 0.001)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn streamed_reader_rejects_wrong_hash_shape_missing_and_reuse() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/reader-test");
        std::fs::create_dir_all(&root)?;
        let path = root.join(format!("{}.safetensors", std::process::id()));
        let header =
            serde_json::to_vec(&json!({"tiny":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}))?;
        let mut file = File::create(&path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        file.write_all(&1.25f32.to_le_bytes())?;
        file.write_all(&(-2.0f32).to_le_bytes())?;
        drop(file);
        let hash = file_hash(&path)?;
        assert!(Weights::open(&path, &"0".repeat(64), Device::Cpu).is_err());
        let mut weights = Weights::open(&path, &hash, Device::Cpu)?;
        assert!(
            weights
                .finish()
                .unwrap_err()
                .to_string()
                .contains("Unexpected tensors")
        );
        assert!(weights.take("missing", &[2]).is_err());
        let t = weights.take("tiny", &[2])?;
        assert_eq!(Vec::<f32>::try_from(t)?, [1.25, -2.0]);
        assert!(weights.take("tiny", &[2]).is_err());
        assert!(
            weights
                .finish()
                .unwrap_err()
                .to_string()
                .contains("Parameter count")
        );
        let mut weights = Weights::open(&path, &hash, Device::Cpu)?;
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
}
