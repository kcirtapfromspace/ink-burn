//! hf/model.py:8-53, `DeepResidualUNet(deeper=False)`, with gradients and training-mode dropout.
//!
//! Tensor names, shapes and the order they are taken in are those of `ink-studio`'s inference
//! port, so a checkpoint passes unchanged between the two crates.
use anyhow::{Context, Result, ensure};
use ink_studio::{file_hash, model::WeightSource};
use std::path::Path;
use tch::{Device, Kind, Tensor};

pub const PARAMETER_COUNT: usize = 223_355_921;
pub const PLANES: i64 = 16;
const WIDTHS: [i64; 5] = [48, 96, 192, 384, 640];
const ENCODER_BLOCKS: [usize; 5] = [2, 3, 4, 5, 6];
const DECODER_BLOCKS: [usize; 4] = [3, 3, 2, 2];
/// model.py:27. `Dropout3d` rate of the residual blocks at each resolution.
const DROPOUT: [f64; 5] = [0.02, 0.05, 0.10, 0.15, 0.20];

/// Hands out each tensor as a leaf that records gradients, and keeps its name.
struct Registry<'a> {
    source: &'a mut dyn WeightSource,
    named: Vec<(String, Tensor)>,
}
impl Registry<'_> {
    fn take(&mut self, name: &str, shape: &[i64]) -> Result<Tensor> {
        let tensor = self.source.take(name, shape)?.f_set_requires_grad(true)?;
        self.named.push((name.to_string(), tensor.shallow_clone()));
        Ok(tensor)
    }
}

/// How one forward pass runs.
#[derive(Clone, Copy)]
struct Mode {
    train: bool,
    norm_by_hand: bool,
}

struct Conv {
    w: Tensor,
    b: Option<Tensor>,
    stride: [i64; 3],
    padding: i64,
}
impl Conv {
    fn new(
        r: &mut Registry,
        name: &str,
        input: i64,
        out: i64,
        k: i64,
        stride: [i64; 3],
        bias: bool,
    ) -> Result<Self> {
        Ok(Self {
            w: r.take(&format!("{name}.weight"), &[out, input, k, k, k])?,
            b: if bias {
                Some(r.take(&format!("{name}.bias"), &[out])?)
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

/// GroupNorm followed by SiLU, as every normalisation in the model is.
struct Norm {
    w: Tensor,
    b: Tensor,
    groups: i64,
}
impl Norm {
    fn new(r: &mut Registry, name: &str, channels: i64) -> Result<Self> {
        let (mut a, mut b) = (32, channels);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Ok(Self {
            w: r.take(&format!("{name}.weight"), &[channels])?,
            b: r.take(&format!("{name}.bias"), &[channels])?,
            groups: a,
        })
    }
    fn forward(&self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let normal = if mode.norm_by_hand {
            self.by_hand(x)?
        } else {
            x.f_group_norm(self.groups, Some(&self.w), Some(&self.b), 1e-5, true)?
        };
        Ok(normal.f_silu()?)
    }
    /// GroupNorm from its definition (biased variance, epsilon 1e-5), for a device whose
    /// LibTorch lacks the backward of the native operator.
    fn by_hand(&self, x: &Tensor) -> Result<Tensor> {
        let size = x.size();
        let grouped = x.f_reshape([size[0], self.groups, -1])?;
        let centred = &grouped - grouped.f_mean_dim([2].as_slice(), true, Kind::Float)?;
        let variance = centred
            .f_square()?
            .f_mean_dim([2].as_slice(), true, Kind::Float)?;
        let normal = (centred / (variance + 1e-5).f_sqrt()?).f_reshape(size.as_slice())?;
        let shape = [1, size[1], 1, 1, 1];
        Ok(normal * self.w.f_reshape(shape)? + self.b.f_reshape(shape)?)
    }
}

struct Block {
    n1: Norm,
    c1: Conv,
    n2: Norm,
    c2: Conv,
    dropout: f64,
}
impl Block {
    fn new(r: &mut Registry, name: &str, c: i64, dropout: f64) -> Result<Self> {
        Ok(Self {
            n1: Norm::new(r, &format!("{name}.branch.0"), c)?,
            c1: Conv::new(r, &format!("{name}.branch.2"), c, c, 3, [1; 3], false)?,
            n2: Norm::new(r, &format!("{name}.branch.3"), c)?,
            c2: Conv::new(r, &format!("{name}.branch.6"), c, c, 3, [1; 3], false)?,
            dropout,
        })
    }
    fn forward(&self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let y = self
            .n2
            .forward(&self.c1.forward(&self.n1.forward(x, mode)?)?, mode)?;
        // model.py:17: Dropout3d sits between the second activation and the second convolution.
        let y = if mode.train {
            y.f_feature_dropout(self.dropout, true)?
        } else {
            y
        };
        Ok(x.f_add(&self.c2.forward(&y)?)?)
    }
}

struct Stage {
    norm: Norm,
    conv: Conv,
}
impl Stage {
    fn forward(&self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        self.conv.forward(&self.norm.forward(x, mode)?)
    }
}

/// Moves every tensor of another source to a device before the model takes it.
pub struct OnDevice<'a> {
    pub source: &'a mut dyn WeightSource,
    pub device: Device,
}
impl WeightSource for OnDevice<'_> {
    fn take(&mut self, name: &str, shape: &[i64]) -> Result<Tensor> {
        Ok(self.source.take(name, shape)?.f_to_device(self.device)?)
    }
}

pub struct Model {
    stem: Conv,
    enc: Vec<Vec<Block>>,
    down: Vec<Stage>,
    up: Vec<Conv>,
    fuse: Vec<Stage>,
    dec: Vec<Vec<Block>>,
    head: Stage,
    depth_logits: Tensor,
    named: Vec<(String, Tensor)>,
    /// Computes GroupNorm from its definition instead of the native operator. LibTorch 2.11
    /// has no backward for the native one on the Apple GPU; the two agree to rounding.
    pub norm_by_hand: bool,
}
impl Model {
    pub fn new(source: &mut dyn WeightSource) -> Result<Self> {
        let r = &mut Registry {
            source,
            named: Vec::new(),
        };
        let stem = Conv::new(r, "stem", 1, WIDTHS[0], 3, [1; 3], false)?;
        let mut enc = Vec::new();
        let mut down = Vec::new();
        for i in 0..5 {
            enc.push(
                (0..ENCODER_BLOCKS[i])
                    .map(|j| Block::new(r, &format!("enc.{i}.{j}"), WIDTHS[i], DROPOUT[i]))
                    .collect::<Result<_>>()?,
            );
            if i < 4 {
                down.push(Stage {
                    norm: Norm::new(r, &format!("down.{i}.0"), WIDTHS[i])?,
                    conv: Conv::new(
                        r,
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
                r,
                &format!("up.{j}"),
                WIDTHS[i + 1],
                WIDTHS[i],
                1,
                [1; 3],
                false,
            )?);
            fuse.push(Stage {
                norm: Norm::new(r, &format!("fuse.{j}.0"), WIDTHS[i] * 2)?,
                conv: Conv::new(
                    r,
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
                    .map(|k| Block::new(r, &format!("dec.{j}.{k}"), WIDTHS[i], DROPOUT[i]))
                    .collect::<Result<_>>()?,
            );
        }
        let head = Stage {
            norm: Norm::new(r, "head.0", WIDTHS[0])?,
            conv: Conv::new(r, "head.2", WIDTHS[0], 1, 1, [1; 3], true)?,
        };
        let depth_logits = r.take("depth_logits", &[PLANES])?;
        let named = std::mem::take(&mut r.named);
        let count: i64 = named
            .iter()
            .map(|(_, t)| t.size().iter().product::<i64>())
            .sum();
        ensure!(
            count as usize == PARAMETER_COUNT,
            "Parameter count {count} != {PARAMETER_COUNT}"
        );
        Ok(Self {
            stem,
            enc,
            down,
            up,
            fuse,
            dec,
            head,
            depth_logits,
            named,
            norm_by_hand: false,
        })
    }

    /// Every trainable tensor under its checkpoint name, in checkpoint order.
    pub fn parameters(&self) -> &[(String, Tensor)] {
        &self.named
    }

    pub fn device(&self) -> Device {
        self.depth_logits.device()
    }

    /// `[B,1,16,H,W]` in `[0, 200/255]` to logits `[B,1,H,W]`. H and W are multiples of 16.
    /// `train` turns dropout on; gradients follow the caller's `no_grad` scope.
    pub fn forward(&self, input: &Tensor, train: bool) -> Result<Tensor> {
        let size = input.size();
        ensure!(
            size.len() == 5
                && size[1] == 1
                && size[2] == PLANES
                && size[3] % 16 == 0
                && size[4] % 16 == 0,
            "Expected B,1,16,H,W input with H and W multiples of 16, got {size:?}"
        );
        let mode = Mode {
            train,
            norm_by_hand: self.norm_by_hand,
        };
        let mut x = self.stem.forward(input)?;
        let mut skips = Vec::new();
        for (i, blocks) in self.enc.iter().enumerate() {
            for block in blocks {
                x = block.forward(&x, mode)?;
            }
            if i < 4 {
                skips.push(x.shallow_clone());
                x = self.down[i].forward(&x, mode)?;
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
            x = self.fuse[i].forward(&Tensor::f_cat(&[x, skip], 1)?, mode)?;
            for block in &self.dec[i] {
                x = block.forward(&x, mode)?;
            }
        }
        let attention = self
            .depth_logits
            .f_softmax(0, Kind::Float)?
            .f_view([1, 1, PLANES, 1, 1])?;
        Ok(self
            .head
            .forward(&x, mode)?
            .f_mul(&attention)?
            .f_sum_dim_intlist([2].as_slice(), false, Kind::Float)?)
    }

    /// Writes the weights as float32 safetensors, atomically, and returns the file's SHA-256.
    pub fn save(&self, path: &Path) -> Result<String> {
        save_named(&self.named, path)
    }
}

/// Writes named tensors as float32 safetensors through a temporary file beside `path`.
pub fn save_named(named: &[(String, Tensor)], path: &Path) -> Result<String> {
    let rows: Vec<(&str, Tensor)> = named
        .iter()
        .map(|(name, t)| {
            Ok((
                name.as_str(),
                t.f_detach()?
                    .f_to_device(Device::Cpu)?
                    .f_to_kind(Kind::Float)?
                    .f_contiguous()?,
            ))
        })
        .collect::<Result<_>>()?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .context("Checkpoint path has no file name")?;
    let tmp = path.with_file_name(format!("{name}.{}.tmp", std::process::id()));
    Tensor::write_safetensors(&rows, &tmp)?;
    std::fs::rename(&tmp, path)?;
    file_hash(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ink_studio::model::{RandomWeights, Studio, Weights};

    fn seeded() -> Result<(Studio, Model)> {
        tch::manual_seed(20261117);
        let reference = Studio::new(&mut RandomWeights { count: 0 })?;
        tch::manual_seed(20261117);
        let model = Model::new(&mut RandomWeights { count: 0 })?;
        Ok((reference, model))
    }

    #[test]
    fn evaluation_mode_equals_the_inference_port_and_weights_round_trip() -> Result<()> {
        let (reference, model) = seeded()?;
        assert_eq!(model.parameters().len(), 214);
        let input = Tensor::rand([1, 1, 16, 128, 128], (Kind::Float, Device::Cpu)) * (200. / 255.);
        let expected = tch::no_grad(|| reference.forward(&input))?;
        let got = tch::no_grad(|| model.forward(&input, false))?;
        assert_eq!(got.size(), [1, 1, 128, 128]);
        let difference = f64::try_from((&got - &expected).abs().max())?;
        assert_eq!(
            difference, 0.,
            "trainable model differs from the inference port"
        );

        // Dropout changes the output in training mode only.
        let trained = tch::no_grad(|| model.forward(&input, true))?;
        assert!(f64::try_from((&trained - &expected).abs().max())? > 0.);

        // Saved weights are read back by the in-service reader, name for name.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/model-test");
        std::fs::create_dir_all(&root)?;
        let path = root.join(format!("{}.safetensors", std::process::id()));
        let hash = model.save(&path)?;
        let mut weights = Weights::open(&path, &hash, Device::Cpu)?;
        let reloaded = Studio::new(&mut weights)?;
        weights.finish()?;
        let again = tch::no_grad(|| reloaded.forward(&input))?;
        assert_eq!(f64::try_from((&again - &expected).abs().max())?, 0.);
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn group_norm_by_hand_equals_the_native_operator_and_its_gradients() -> Result<()> {
        let (_, mut model) = seeded()?;
        let input = Tensor::rand([2, 1, 16, 32, 32], (Kind::Float, Device::Cpu));
        let mut outputs = Vec::new();
        let mut gradients = Vec::new();
        for by_hand in [false, true] {
            model.norm_by_hand = by_hand;
            crate::optim::zero_grad(model.parameters());
            let output = model.forward(&input, false)?;
            output.f_square()?.f_sum(Kind::Float)?.f_backward()?;
            outputs.push(output.f_detach()?);
            gradients.push(
                model
                    .parameters()
                    .iter()
                    .map(|(_, t)| t.grad().copy())
                    .collect::<Vec<_>>(),
            );
        }
        let scale = f64::try_from(outputs[0].f_abs()?.f_max()?)?;
        let difference = f64::try_from((&outputs[0] - &outputs[1]).f_abs()?.f_max()?)?;
        assert!(difference <= 1e-5 * scale, "{difference} against {scale}");
        for ((name, _), (native, hand)) in model
            .parameters()
            .iter()
            .zip(gradients[0].iter().zip(&gradients[1]))
        {
            let scale = f64::try_from(native.f_abs()?.f_max()?)?;
            let difference = f64::try_from((native - hand).f_abs()?.f_max()?)?;
            assert!(
                difference <= 1e-3 * scale + 1e-12,
                "{name}: {difference} against {scale}"
            );
        }
        Ok(())
    }

    #[test]
    fn every_parameter_receives_a_gradient() -> Result<()> {
        let (_, model) = seeded()?;
        let input = Tensor::rand([1, 1, 16, 32, 32], (Kind::Float, Device::Cpu));
        model.forward(&input, true)?.sum(Kind::Float).backward();
        for (name, tensor) in model.parameters() {
            let grad = tensor.grad();
            assert!(grad.defined(), "{name} has no gradient");
            assert!(
                bool::try_from(grad.isfinite().all())?,
                "{name} gradient not finite"
            );
        }
        Ok(())
    }
}
