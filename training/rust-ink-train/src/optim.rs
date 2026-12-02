//! AdamW, the learning-rate curve, gradient clipping and the weight average of the reference
//! (`train_softloss.py`), written out so that every piece of state can be saved and resumed.
use anyhow::{Result, ensure};
use tch::{Kind, Tensor};

/// `train_softloss.learning_rate`: linear warm-up times a cosine from 1 down to `floor`.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub peak: f64,
    pub warmup: i64,
    pub total: i64,
    pub floor: f64,
}
impl Schedule {
    /// The rate of the update that follows `step` completed updates.
    pub fn at(&self, step: i64) -> f64 {
        let warm = ((step + 1) as f64 / self.warmup as f64).min(1.);
        let phase = std::f64::consts::PI * step.min(self.total) as f64 / self.total as f64;
        self.peak * warm * (self.floor + (1. - self.floor) * (1. + phase.cos()) / 2.)
    }
}

pub fn zero_grad(parameters: &[(String, Tensor)]) {
    for (_, p) in parameters {
        p.shallow_clone().zero_grad();
    }
}

/// `torch.nn.utils.clip_grad_norm_`: scales every gradient by `max_norm / (norm + 1e-6)` when
/// the norm over all of them exceeds `max_norm`. Returns the norm before scaling, which is not
/// finite when any gradient is not; the caller then skips the update.
pub fn clip_grad_norm(parameters: &[(String, Tensor)], max_norm: f64) -> Result<f64> {
    tch::no_grad(|| {
        let mut squares = 0.;
        let mut grads = Vec::new();
        for (_, p) in parameters {
            let grad = p.grad();
            if grad.defined() {
                squares += f64::try_from(grad.f_square()?.f_sum(Kind::Float)?)?;
                grads.push(grad);
            }
        }
        let norm = squares.sqrt();
        let scale = (max_norm / (norm + 1e-6)).min(1.);
        if norm.is_finite() && scale < 1. {
            for mut grad in grads {
                let _ = grad.f_mul_scalar_(scale)?;
            }
        }
        Ok(norm)
    })
}

/// `torch.optim.AdamW` with its defaults (betas 0.9 and 0.999, epsilon 1e-8, no AMSGrad) and
/// decoupled weight decay on every parameter, as the reference builds it.
pub struct AdamW {
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    /// Updates applied so far.
    pub steps: i64,
    first: Vec<Tensor>,
    second: Vec<Tensor>,
}
impl AdamW {
    pub fn new(parameters: &[(String, Tensor)], weight_decay: f64) -> Result<Self> {
        let zeros = || -> Result<Vec<Tensor>> {
            parameters
                .iter()
                .map(|(_, p)| Ok(p.f_zeros_like()?.f_set_requires_grad(false)?))
                .collect()
        };
        Ok(Self {
            weight_decay,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            steps: 0,
            first: zeros()?,
            second: zeros()?,
        })
    }

    /// One update from the gradients now held by `parameters`. A parameter without a gradient
    /// is left as it is.
    pub fn update(&mut self, parameters: &[(String, Tensor)], lr: f64) -> Result<()> {
        ensure!(
            parameters.len() == self.first.len(),
            "Parameter list changed"
        );
        self.steps += 1;
        let correction1 = 1. - self.beta1.powi(self.steps as i32);
        let correction2 = 1. - self.beta2.powi(self.steps as i32);
        tch::no_grad(|| {
            for (i, (_, p)) in parameters.iter().enumerate() {
                let grad = p.grad();
                if !grad.defined() {
                    continue;
                }
                let mut p = p.shallow_clone();
                let _ = p.f_mul_scalar_(1. - lr * self.weight_decay)?;
                let _ = self.first[i].f_lerp_(&grad, 1. - self.beta1)?;
                let _ = self.second[i].f_mul_scalar_(self.beta2)?;
                let _ = self.second[i].f_add_(&(grad.f_square()? * (1. - self.beta2)))?;
                let denominator =
                    (self.second[i].f_sqrt()? / correction2.sqrt()).f_add_scalar(self.epsilon)?;
                let _ = p.f_sub_(&(&self.first[i] / denominator * (lr / correction1)))?;
            }
            Ok(())
        })
    }

    /// The moments under `adamw.first.<name>` and `adamw.second.<name>`, for a resume file.
    pub fn state(&self, parameters: &[(String, Tensor)]) -> Vec<(String, Tensor)> {
        let rows = |prefix: &str, list: &[Tensor]| -> Vec<(String, Tensor)> {
            parameters
                .iter()
                .zip(list)
                .map(|((name, _), t)| (format!("{prefix}.{name}"), t.shallow_clone()))
                .collect()
        };
        let mut all = rows("adamw.first", &self.first);
        all.extend(rows("adamw.second", &self.second));
        all
    }

    /// Restores the moments written by [`AdamW::state`] and the count of updates.
    pub fn load(
        &mut self,
        parameters: &[(String, Tensor)],
        saved: &[(String, Tensor)],
        steps: i64,
    ) -> Result<()> {
        for (prefix, list) in [
            ("adamw.first", &mut self.first),
            ("adamw.second", &mut self.second),
        ] {
            for ((name, p), slot) in parameters.iter().zip(list.iter_mut()) {
                let key = format!("{prefix}.{name}");
                let (_, t) = saved
                    .iter()
                    .find(|(n, _)| *n == key)
                    .ok_or_else(|| anyhow::anyhow!("Resume file lacks {key}"))?;
                ensure!(t.size() == p.size(), "Wrong shape in resume file: {key}");
                tch::no_grad(|| slot.f_copy_(&t.f_to_device(p.device())?))?;
            }
        }
        self.steps = steps;
        Ok(())
    }
}

/// The reference's average of all parameters: after its `n`-th update the average moves
/// towards the weights by `1 - min(decay, (1 + n) / (10 + n))`.
pub struct Ema {
    pub decay: f64,
    pub updates: i64,
    shadow: Vec<Tensor>,
}
impl Ema {
    pub fn new(parameters: &[(String, Tensor)], decay: f64) -> Result<Self> {
        Ok(Self {
            decay,
            updates: 0,
            shadow: tch::no_grad(|| parameters.iter().map(|(_, p)| p.copy()).collect()),
        })
    }

    pub fn update(&mut self, parameters: &[(String, Tensor)]) -> Result<()> {
        self.updates += 1;
        let n = self.updates as f64;
        let weight = 1. - self.decay.min((1. + n) / (10. + n));
        tch::no_grad(|| {
            for (shadow, (_, p)) in self.shadow.iter_mut().zip(parameters) {
                let _ = shadow.f_lerp_(p, weight)?;
            }
            Ok(())
        })
    }

    /// Exchanges the weights and their average in place; a second call restores both.
    pub fn swap(&mut self, parameters: &[(String, Tensor)]) -> Result<()> {
        tch::no_grad(|| {
            for (shadow, (_, p)) in self.shadow.iter_mut().zip(parameters) {
                let held = p.copy();
                p.shallow_clone().f_copy_(shadow)?;
                shadow.f_copy_(&held)?;
            }
            Ok(())
        })
    }

    /// The average under `ema.<name>`, for a resume file.
    pub fn state(&self, parameters: &[(String, Tensor)]) -> Vec<(String, Tensor)> {
        parameters
            .iter()
            .zip(&self.shadow)
            .map(|((name, _), t)| (format!("ema.{name}"), t.shallow_clone()))
            .collect()
    }

    pub fn load(
        &mut self,
        parameters: &[(String, Tensor)],
        saved: &[(String, Tensor)],
        updates: i64,
    ) -> Result<()> {
        for ((name, p), slot) in parameters.iter().zip(self.shadow.iter_mut()) {
            let key = format!("ema.{name}");
            let (_, t) = saved
                .iter()
                .find(|(n, _)| *n == key)
                .ok_or_else(|| anyhow::anyhow!("Resume file lacks {key}"))?;
            ensure!(t.size() == p.size(), "Wrong shape in resume file: {key}");
            tch::no_grad(|| slot.f_copy_(&t.f_to_device(p.device())?))?;
        }
        self.updates = updates;
        Ok(())
    }
}

/// `torch.amp.GradScaler` for float16 mixed precision: the loss is multiplied by `scale` before
/// the backward pass, so that small gradients do not vanish in half precision, and every
/// gradient is divided by it again before clipping. An update whose gradients are not finite
/// is skipped and halves the scale; `growth_interval` clean updates in a row double it.
/// Disabled, the scale stays 1 and only the skipping of non-finite updates remains.
pub struct GradScaler {
    pub enabled: bool,
    pub scale: f64,
    pub growth_interval: i64,
    /// Clean updates since the scale last changed.
    pub clean: i64,
}
impl GradScaler {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            scale: if enabled { 65536. } else { 1. },
            growth_interval: 2000,
            clean: 0,
        }
    }

    pub fn scale_loss(&self, loss: &Tensor) -> Result<Tensor> {
        Ok(loss.f_mul_scalar(self.scale)?)
    }

    /// Divides every gradient by the scale, once per update, before the norm is taken.
    pub fn unscale(&self, parameters: &[(String, Tensor)]) -> Result<()> {
        if self.scale == 1. {
            return Ok(());
        }
        tch::no_grad(|| {
            for (_, p) in parameters {
                let mut grad = p.grad();
                if grad.defined() {
                    let _ = grad.f_mul_scalar_(1. / self.scale)?;
                }
            }
            Ok(())
        })
    }

    /// Takes the gradient norm of an update and says whether to apply the update.
    pub fn settle(&mut self, norm: f64) -> bool {
        if !norm.is_finite() {
            if self.enabled {
                self.scale *= 0.5;
                self.clean = 0;
            }
            return false;
        }
        if self.enabled {
            self.clean += 1;
            if self.clean == self.growth_interval {
                self.scale *= 2.;
                self.clean = 0;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;

    fn parameter(values: &[f64]) -> Vec<(String, Tensor)> {
        vec![(
            "w".to_string(),
            Tensor::from_slice(values).set_requires_grad(true),
        )]
    }
    fn values(t: &Tensor) -> Vec<f64> {
        Vec::<f64>::try_from(t.to_kind(Kind::Double)).unwrap()
    }
    fn close(got: f64, expected: f64) {
        assert!((got - expected).abs() <= 1e-12, "{got} != {expected}");
    }

    #[test]
    fn schedule_follows_the_reference_formula() {
        let s = Schedule {
            peak: 6e-5,
            warmup: 200,
            total: 3000,
            floor: 0.02,
        };
        close(s.at(0), 6e-5 / 200.);
        close(
            s.at(199),
            6e-5 * (0.02 + 0.98 * (1. + (std::f64::consts::PI * 199. / 3000.).cos()) / 2.),
        );
        close(s.at(1500), 6e-5 * (0.02 + 0.98 / 2.));
        close(s.at(3000), 6e-5 * 0.02);
        close(s.at(4000), 6e-5 * 0.02);
    }

    #[test]
    fn adamw_equals_two_hand_worked_updates() -> Result<()> {
        let parameters = parameter(&[1.0, -2.0]);
        let mut optimizer = AdamW::new(&parameters, 0.01)?;
        let (lr, b1, b2, eps) = (0.1f64, 0.9f64, 0.999f64, 1e-8f64);
        let mut expected = [1.0f64, -2.0];
        let (mut m, mut v) = ([0f64; 2], [0f64; 2]);
        // Gradient of sum(w * c) is c: constant gradients, two different ones.
        for (step, c) in [[0.5f64, -3.0], [-1.5, 0.25]].into_iter().enumerate() {
            zero_grad(&parameters);
            (&parameters[0].1 * Tensor::from_slice(&c))
                .sum(Kind::Double)
                .backward();
            optimizer.update(&parameters, lr)?;
            let t = step as i32 + 1;
            for i in 0..2 {
                expected[i] *= 1. - lr * 0.01;
                m[i] = b1 * m[i] + (1. - b1) * c[i];
                v[i] = b2 * v[i] + (1. - b2) * c[i] * c[i];
                let denominator = v[i].sqrt() / (1. - b2.powi(t)).sqrt() + eps;
                expected[i] -= lr / (1. - b1.powi(t)) * m[i] / denominator;
            }
            let got = values(&parameters[0].1);
            close(got[0], expected[0]);
            close(got[1], expected[1]);
        }
        assert_eq!(optimizer.steps, 2);

        // The saved moments restore an optimizer that continues identically.
        let saved = optimizer.state(&parameters);
        let twin = parameter(&values(&parameters[0].1));
        let mut resumed = AdamW::new(&twin, 0.01)?;
        resumed.load(&twin, &saved, optimizer.steps)?;
        for (list, opt) in [(&parameters, &mut optimizer), (&twin, &mut resumed)] {
            zero_grad(list);
            (&list[0].1 * 2.).sum(Kind::Double).backward();
            opt.update(list, lr)?;
        }
        assert_eq!(values(&parameters[0].1), values(&twin[0].1));
        Ok(())
    }

    #[test]
    fn clipping_scales_only_above_the_bound_and_reports_the_norm() -> Result<()> {
        let parameters = parameter(&[0.0, 0.0]);
        (&parameters[0].1 * Tensor::from_slice(&[3.0f64, 4.0]))
            .sum(Kind::Double)
            .backward();
        close(clip_grad_norm(&parameters, 10.)?, 5.);
        assert_eq!(values(&parameters[0].1.grad()), [3., 4.]);
        close(clip_grad_norm(&parameters, 1.)?, 5.);
        let got = values(&parameters[0].1.grad());
        close(got[0], 3. / (5. + 1e-6));
        close(got[1], 4. / (5. + 1e-6));
        zero_grad(&parameters);
        assert_eq!(values(&parameters[0].1.grad()), [0., 0.]);
        Ok(())
    }

    #[test]
    fn ema_warms_up_then_holds_its_decay_and_swaps_back() -> Result<()> {
        let parameters = parameter(&[0.0]);
        let mut ema = Ema::new(&parameters, 0.998)?;
        let mut expected = 0f64;
        for n in 1..=3000 {
            let _ = tch::no_grad(|| parameters[0].1.shallow_clone().fill_(n as f64));
            ema.update(&parameters)?;
            let decay = 0.998f64.min((1. + n as f64) / (10. + n as f64));
            expected += (n as f64 - expected) * (1. - decay);
        }
        let shadow = values(&ema.state(&parameters)[0].1)[0];
        assert!(
            (shadow - expected).abs() < 1e-6 * expected,
            "{shadow} != {expected}"
        );
        ema.swap(&parameters)?;
        assert!((values(&parameters[0].1)[0] - expected).abs() < 1e-6 * expected);
        assert_eq!(values(&ema.state(&parameters)[0].1), [3000.]);
        ema.swap(&parameters)?;
        assert_eq!(values(&parameters[0].1), [3000.]);
        assert!(parameters[0].1.requires_grad());
        assert_eq!(parameters[0].1.device(), Device::Cpu);
        Ok(())
    }
    #[test]
    fn scaler_restores_gradients_backs_off_and_grows() -> Result<()> {
        let plain = parameter(&[1.5, -0.5]);
        (&plain[0].1 * Tensor::from_slice(&[3.0f64, 4.0]))
            .sum(Kind::Double)
            .backward();
        let scaled = parameter(&[1.5, -0.5]);
        let mut scaler = GradScaler::new(true);
        assert_eq!(scaler.scale, 65536.);
        let loss = (&scaled[0].1 * Tensor::from_slice(&[3.0f64, 4.0])).sum(Kind::Double);
        scaler.scale_loss(&loss)?.backward();
        assert_eq!(values(&scaled[0].1.grad()), [3. * 65536., 4. * 65536.]);
        scaler.unscale(&scaled)?;
        assert_eq!(values(&scaled[0].1.grad()), values(&plain[0].1.grad()));

        assert!(!scaler.settle(f64::NAN));
        assert_eq!(scaler.scale, 32768.);
        assert!(!scaler.settle(f64::INFINITY));
        assert_eq!(scaler.scale, 16384.);
        scaler.growth_interval = 3;
        assert!(scaler.settle(1.) && scaler.settle(1.));
        assert_eq!(scaler.scale, 16384.);
        assert!(scaler.settle(1.));
        assert_eq!((scaler.scale, scaler.clean), (32768., 0));

        let mut off = GradScaler::new(false);
        assert!(!off.settle(f64::NAN) && off.settle(2.));
        assert_eq!(off.scale, 1.);
        off.unscale(&plain)?;
        assert_eq!(values(&plain[0].1.grad()), [3., 4.]);
        Ok(())
    }
}
