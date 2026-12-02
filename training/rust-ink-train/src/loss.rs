//! The two losses of the reference, on the central 96 px of a 128 px window.
//!
//! `state` is the categorical label carried through augmentation as float32 `[B,1,128,128]`:
//! 0 unknown, 1 background, 2 ink. Unknown pixels stay out of every term.
use anyhow::{Result, ensure};
use tch::{Kind, Reduction, Tensor};

const AXES: [i64; 3] = [1, 2, 3];

/// The supervised core: rows and columns 16..112.
fn core(t: &Tensor) -> Result<Tensor> {
    let size = t.size();
    ensure!(
        size.len() == 4 && size[1] == 1 && size[2] == 128 && size[3] == 128,
        "Expected B,1,128,128, got {size:?}"
    );
    Ok(t.f_narrow(2, 16, 96)?.f_narrow(3, 16, 96)?)
}

fn sum(t: &Tensor) -> Result<Tensor> {
    Ok(t.f_sum_dim_intlist(AXES.as_slice(), false, Kind::Float)?)
}

struct Parts {
    z: Tensor,
    y: Tensor,
    m: Tensor,
    count: Tensor,
    active: Tensor,
}

fn parts(logits: &Tensor, state: &Tensor) -> Result<Parts> {
    let z = core(logits)?.f_to_kind(Kind::Float)?;
    let state = core(state)?;
    let y = state.f_eq(2)?.f_to_kind(Kind::Float)?;
    let m = state.f_gt(0)?.f_to_kind(Kind::Float)?;
    let count = sum(&m)?;
    let active = count.f_gt(0)?.f_to_kind(Kind::Float)?;
    Ok(Parts {
        z,
        y,
        m,
        count,
        active,
    })
}

fn masked_bce(p: &Parts, target: &Tensor) -> Result<Tensor> {
    let each =
        p.z.f_binary_cross_entropy_with_logits::<Tensor>(target, None, None, Reduction::None)?;
    Ok(sum(&(&p.m * each))? / p.count.f_clamp_min(1)?)
}

fn example_dice(p: &Parts) -> Result<Tensor> {
    let mp = &p.m * p.z.f_sigmoid()?;
    let my = &p.m * &p.y;
    Ok(1. - (2. * sum(&(&mp * &p.y))? + 1.) / (sum(&mp)? + sum(&my)? + 1.))
}

/// `sparse_data.masked_terms`: per example, 0.5 masked BCE + 0.5 Dice (smooth 1), zero where the
/// core holds no labelled pixel. Returns that vector and the 0/1 vector of contributing examples.
pub fn masked_terms(logits: &Tensor, state: &Tensor) -> Result<(Tensor, Tensor)> {
    let p = parts(logits, state)?;
    let vector = (masked_bce(&p, &p.y)? + example_dice(&p)?) * 0.5 * &p.active;
    Ok((vector, p.active))
}

pub struct SoftTerms {
    /// To be divided by the update's count of contributing examples, then back-propagated.
    pub loss_sum: Tensor,
    /// Per example 0.5 (soft BCE + per-example Dice), detached: for the log only.
    pub per_example: Tensor,
    /// 0/1 per example: its core holds a labelled pixel.
    pub active: Tensor,
}

/// `train_softloss.soft_terms`: masked BCE against targets `smooth` (background) and
/// `1 - smooth` (ink), plus one Dice over the whole microbatch with hard targets and no
/// smoothing term, which is zero when the microbatch holds no labelled ink.
pub fn soft_terms(logits: &Tensor, state: &Tensor, smooth: f64) -> Result<SoftTerms> {
    let p = parts(logits, state)?;
    let target = &p.y * (1. - smooth) + (1. - &p.y) * smooth;
    let bce = masked_bce(&p, &target)?;
    let mp = &p.m * p.z.f_sigmoid()?;
    let positives = (&p.m * &p.y).f_sum(Kind::Float)?;
    let has_ink = positives.f_gt(0)?.f_to_kind(Kind::Float)?;
    let overlap = (&mp * &p.y).f_sum(Kind::Float)?;
    let dice_batch =
        (1. - 2. * overlap / (mp.f_sum(Kind::Float)? + &positives).f_clamp_min(1e-7)?) * has_ink;
    let contributing = p.active.f_sum(Kind::Float)?;
    let loss_sum = (&bce * &p.active).f_sum(Kind::Float)? * 0.5 + dice_batch * contributing * 0.5;
    let per_example = ((bce + example_dice(&p)?) * 0.5 * &p.active).f_detach()?;
    Ok(SoftTerms {
        loss_sum,
        per_example,
        active: p.active,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;

    const CORE: f64 = 96. * 96.;

    fn sigmoid(z: f64) -> f64 {
        1. / (1. + (-z).exp())
    }
    /// BCE of a logit against a target in [0, 1].
    fn bce(z: f64, t: f64) -> f64 {
        -(t * sigmoid(z).ln() + (1. - t) * (1. - sigmoid(z)).ln())
    }
    fn constant(batch: i64, value: f64) -> Tensor {
        Tensor::full([batch, 1, 128, 128], value, (Kind::Float, Device::Cpu))
    }
    fn close(got: f64, expected: f64) {
        assert!(
            (got - expected).abs() <= 2e-6 * expected.abs().max(1.),
            "{got} != {expected}"
        );
    }
    fn values(t: &Tensor) -> Vec<f64> {
        Vec::<f64>::try_from(t.to_kind(Kind::Double)).unwrap()
    }

    /// Four examples at logit 1.5: all background; all ink; unlabelled core with a labelled
    /// margin; left half ink and right half unknown.
    fn cases() -> (Tensor, Tensor) {
        let state = constant(4, 0.);
        let _ = state.get(0).fill_(1.);
        let _ = state.get(1).fill_(2.);
        let _ = state.get(2).narrow(1, 0, 16).fill_(2.);
        let _ = state.get(2).narrow(2, 112, 16).fill_(1.);
        let _ = state.get(3).narrow(2, 0, 64).fill_(2.);
        (constant(4, 1.5), state)
    }

    #[test]
    fn masked_terms_equal_hand_worked_values() -> Result<()> {
        let (logits, state) = cases();
        let (vector, active) = masked_terms(&logits, &state)?;
        assert_eq!(values(&active), [1., 1., 0., 1.]);
        let p = sigmoid(1.5);
        let got = values(&vector);
        // All background: no ink, so Dice is 1 - 1 / (sum p + 1).
        close(got[0], 0.5 * (bce(1.5, 0.) + 1. - 1. / (p * CORE + 1.)));
        // All ink.
        close(
            got[1],
            0.5 * (bce(1.5, 1.) + 1. - (2. * p * CORE + 1.) / (p * CORE + CORE + 1.)),
        );
        // Labels in the 16 px margin only: outside the supervised core.
        assert_eq!(got[2], 0.);
        // Columns 16..64 of the core are ink, the rest unknown: 96 rows by 48 columns.
        let n = 96. * 48.;
        close(
            got[3],
            0.5 * (bce(1.5, 1.) + 1. - (2. * p * n + 1.) / (p * n + n + 1.)),
        );
        Ok(())
    }

    #[test]
    fn soft_terms_equal_hand_worked_values() -> Result<()> {
        let (logits, state) = cases();
        let terms = soft_terms(&logits, &state, 0.25)?;
        assert_eq!(values(&terms.active), [1., 1., 0., 1.]);
        let p = sigmoid(1.5);
        let n = 96. * 48.;
        // Labelled pixels: CORE background, CORE + n ink. Microbatch Dice has no smoothing term.
        let dice = 1. - 2. * p * (CORE + n) / (p * (2. * CORE + n) + CORE + n);
        let expected = 0.5 * (bce(1.5, 0.25) + 2. * bce(1.5, 0.75)) + 0.5 * dice * 3.;
        close(f64::try_from(&terms.loss_sum)?, expected);
        let logged = values(&terms.per_example);
        close(
            logged[0],
            0.5 * (bce(1.5, 0.25) + 1. - 1. / (p * CORE + 1.)),
        );
        assert_eq!(logged[2], 0.);
        assert!(!terms.per_example.requires_grad());
        Ok(())
    }

    #[test]
    fn a_microbatch_without_ink_has_no_dice_and_one_without_labels_no_loss() -> Result<()> {
        let logits = constant(2, -0.7);
        let state = constant(2, 0.);
        let _ = state.get(0).fill_(1.);
        let terms = soft_terms(&logits, &state, 0.25)?;
        close(f64::try_from(&terms.loss_sum)?, 0.5 * bce(-0.7, 0.25));
        let none = soft_terms(&logits, &constant(2, 0.), 0.25)?;
        assert_eq!(f64::try_from(&none.loss_sum)?, 0.);
        assert_eq!(values(&none.active), [0., 0.]);
        let (vector, active) = masked_terms(&logits, &constant(2, 0.))?;
        assert_eq!(values(&vector), [0., 0.]);
        assert_eq!(values(&active), [0., 0.]);
        Ok(())
    }

    #[test]
    fn gradients_reach_the_logits_only_through_labelled_core_pixels() -> Result<()> {
        let (_, state) = cases();
        let logits = constant(4, 0.3).set_requires_grad(true);
        soft_terms(&logits, &state, 0.25)?.loss_sum.backward();
        let grad = logits.grad();
        // Example 2 has no labelled core pixel; example 3's unknown half is columns 64..128.
        assert_eq!(f64::try_from(grad.get(2).abs().sum(Kind::Float))?, 0.);
        assert_eq!(
            f64::try_from(grad.get(3).narrow(2, 64, 64).abs().sum(Kind::Float))?,
            0.
        );
        assert!(f64::try_from(grad.get(3).narrow(2, 16, 48).abs().sum(Kind::Float))? > 0.);
        // The margin of a fully labelled example is outside the core.
        assert_eq!(
            f64::try_from(grad.get(0).narrow(1, 0, 16).abs().sum(Kind::Float))?,
            0.
        );
        Ok(())
    }
}
