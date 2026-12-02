//! The release's fixed holdout (`train_softloss.evaluate`): every validation patch of the
//! PHerc0841 holdout row through the model, scored on the labelled pixels of its central 32 px.
use crate::{
    data::{PLANES, StudioStore, WINDOW},
    model::Model,
    precision::Precision,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use tch::{Device, Kind, Tensor};

/// First row and column of the scored core of a 128 px patch, and its width.
const CORE: usize = 48;
const CORE_WIDTH: usize = 32;

/// `sklearn.metrics.average_precision_score`: the sum over distinct scores, from the highest
/// down, of precision at that score times the recall gained there. Equal scores form one step.
pub fn average_precision(scores: &[f32], targets: &[bool]) -> f64 {
    let positives = targets.iter().filter(|&&t| t).count();
    if positives == 0 {
        return f64::NAN;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let (mut hits, mut seen, mut area, mut i) = (0usize, 0usize, 0f64, 0usize);
    while i < order.len() {
        let score = scores[order[i]];
        let mut gained = 0usize;
        while i < order.len() && scores[order[i]] == score {
            gained += usize::from(targets[order[i]]);
            seen += 1;
            i += 1;
        }
        hits += gained;
        area += gained as f64 / positives as f64 * hits as f64 / seen as f64;
    }
    area
}

/// `sklearn.metrics.roc_auc_score`: the chance that an ink pixel scores above a background
/// pixel, with equal scores counted as half.
pub fn roc_auc(scores: &[f32], targets: &[bool]) -> f64 {
    let positives = targets.iter().filter(|&&t| t).count();
    let negatives = targets.len() - positives;
    if positives == 0 || negatives == 0 {
        return f64::NAN;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let (mut below, mut wins, mut i) = (0usize, 0f64, 0usize);
    while i < order.len() {
        let score = scores[order[i]];
        let (mut p, mut n) = (0usize, 0usize);
        while i < order.len() && scores[order[i]] == score {
            if targets[order[i]] {
                p += 1;
            } else {
                n += 1;
            }
            i += 1;
        }
        wins += p as f64 * (below as f64 + n as f64 / 2.);
        below += n;
    }
    wins / (positives as f64 * negatives as f64)
}

fn median(values: &mut [f32]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f32::total_cmp);
    f64::from(values[values.len() / 2])
}

/// A stack of 128 px crops `[n,128,128,16]` (y, x, plane) as the model's input: planes first,
/// clipped at 200 and divided by 255, as `evaluate` and `ink-studio` do.
pub fn model_input(ct: &[u8], count: usize, device: Device) -> Result<Tensor> {
    ensure!(
        ct.len() == count * WINDOW * WINDOW * PLANES,
        "CT bytes do not fit {count} patches"
    );
    let shape = [count as i64, WINDOW as i64, WINDOW as i64, PLANES as i64];
    Ok(Tensor::f_from_slice(ct)?
        .f_view(shape)?
        .f_to_device(device)?
        .f_permute([0, 3, 1, 2])?
        .f_unsqueeze(1)?
        .f_to_kind(Kind::Float)?
        .f_clamp_max(200.)?
        .f_div_scalar(255.)?)
}

/// Scores the holdout. `limit` cuts it to its first patches for a quick check, and the result
/// then says so. `precision` is that of the forward pass where CUDA is present.
pub fn holdout(
    model: &Model,
    store: &StudioStore,
    batch: usize,
    threads: usize,
    precision: Precision,
    limit: Option<usize>,
) -> Result<Value> {
    ensure!(batch >= 1, "The evaluation batch is at least 1");
    let all = store.validation_coords()?.len();
    let patches = limit.map_or(all, |l| l.min(all));
    let device = model.device();
    let (mut scores, mut targets) = (Vec::new(), Vec::new());
    for start in (0..patches).step_by(batch) {
        let count = batch.min(patches - start);
        let mut ct = vec![0u8; count * WINDOW * WINDOW * PLANES];
        let mut state = vec![0u8; count * WINDOW * WINDOW];
        store.validation_batch(start, &mut ct, &mut state, threads)?;
        let x = model_input(&ct, count, device)?;
        let logits = tch::no_grad(|| precision.scope(|| model.forward(&x, false)))?;
        let core = logits
            .f_narrow(2, CORE as i64, CORE_WIDTH as i64)?
            .f_narrow(3, CORE as i64, CORE_WIDTH as i64)?
            .f_to_kind(Kind::Float)?
            .f_sigmoid()?
            .f_to_device(Device::Cpu)?
            .f_contiguous()?
            .f_view(-1)?;
        let probabilities = Vec::<f32>::try_from(core)?;
        ensure!(
            probabilities.len() == count * CORE_WIDTH * CORE_WIDTH,
            "Unexpected output size"
        );
        for (i, &probability) in probabilities.iter().enumerate() {
            let (example, pixel) = (i / (CORE_WIDTH * CORE_WIDTH), i % (CORE_WIDTH * CORE_WIDTH));
            let (row, column) = (CORE + pixel / CORE_WIDTH, CORE + pixel % CORE_WIDTH);
            let label = state[example * WINDOW * WINDOW + row * WINDOW + column];
            if label > 0 {
                scores.push(probability);
                targets.push(label == 2);
            }
        }
    }
    ensure!(
        scores.iter().all(|s| s.is_finite()),
        "The model gave a probability that is not finite"
    );
    let mut ink: Vec<f32> = scores
        .iter()
        .zip(&targets)
        .filter_map(|(&s, &t)| t.then_some(s))
        .collect();
    let mut background: Vec<f32> = scores
        .iter()
        .zip(&targets)
        .filter_map(|(&s, &t)| (!t).then_some(s))
        .collect();
    Ok(json!({
        "scope": "Studio fixed 841 holdout, central 32 px of each patch, labelled pixels",
        "patches": patches,
        "patches_in_holdout": all,
        "complete": patches == all,
        "ink_pixels": ink.len(),
        "background_pixels": background.len(),
        "ap": average_precision(&scores, &targets),
        "auc": roc_auc(&scores, &targets),
        "ink_median_probability": median(&mut ink),
        "background_median_probability": median(&mut background),
        "precision": if device.is_cuda() { precision.name() } else { "float32" },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, expected: f64) {
        assert!((got - expected).abs() < 1e-12, "{got} != {expected}");
    }

    #[test]
    fn average_precision_and_auc_equal_hand_worked_values() {
        // The example of scikit-learn's own documentation: AP 0.8333, AUC 0.75.
        let (scores, targets) = ([0.1f32, 0.4, 0.35, 0.8], [false, false, true, true]);
        // From the top: 0.8 ink (precision 1, recall 0.5); 0.4 background; 0.35 ink
        // (precision 2/3, recall 1): 0.5 * 1 + 0.5 * 2/3.
        close(average_precision(&scores, &targets), 0.5 + 0.5 * 2. / 3.);
        // Pairs (ink, background): (0.35, 0.1) won, (0.35, 0.4) lost, both of 0.8 won: 3 of 4.
        close(roc_auc(&scores, &targets), 0.75);
    }

    #[test]
    fn equal_scores_form_one_step_and_count_as_half() {
        let (scores, targets) = ([0.5f32, 0.5, 0.5, 0.2], [true, false, false, true]);
        // One step at 0.5 holds one ink of two with precision 1/3, then 0.2 completes recall
        // at precision 2/4.
        close(average_precision(&scores, &targets), 0.5 / 3. + 0.5 * 0.5);
        // Ink at 0.5 ties two backgrounds (two halves); ink at 0.2 loses to both: 1 of 4.
        close(roc_auc(&scores, &targets), 0.25);
        // A perfect and a reversed ranking.
        close(average_precision(&[0.9, 0.1], &[true, false]), 1.);
        close(roc_auc(&[0.9, 0.1], &[true, false]), 1.);
        close(roc_auc(&[0.1, 0.9], &[true, false]), 0.);
        assert!(average_precision(&[0.3], &[false]).is_nan());
        assert!(roc_auc(&[0.3, 0.4], &[true, true]).is_nan());
    }

    #[test]
    fn model_input_orders_planes_first_and_clips_at_200() -> Result<()> {
        let mut ct = vec![0u8; WINDOW * WINDOW * PLANES];
        // Pixel (y 3, x 5): plane p holds 10 * p + 100, so planes 11 and above pass 200.
        for plane in 0..PLANES {
            ct[(3 * WINDOW + 5) * PLANES + plane] = (10 * plane + 100) as u8;
        }
        let x = model_input(&ct, 1, Device::Cpu)?;
        assert_eq!(x.size(), [1, 1, 16, 128, 128]);
        for plane in 0..PLANES as i64 {
            let expected = f64::from((10 * plane as u8 + 100).min(200)) / 255.;
            let got = x.double_value(&[0, 0, plane, 3, 5]);
            assert!((got - expected).abs() < 1e-7, "plane {plane}: {got}");
        }
        assert_eq!(x.double_value(&[0, 0, 0, 5, 3]), 0.);
        assert!(model_input(&ct[1..], 1, Device::Cpu).is_err());
        Ok(())
    }
}
