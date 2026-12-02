//! The self-check of the ink model: the library's check (`burn_kernels::selfcheck`) on the
//! model's own shapes (`layers::model`), and the one path that is the model's alone, the
//! head's pooling over depth.
//!
//! Before the first window, every kernel path the run will use is run once at the model's
//! own shapes on operands made by the check, and its result is compared with a result
//! computed another way. A path that disagrees stops the run and names its kernel. What
//! is compared with what, and why, is in the library's module. The paths, in this order:
//! the ten 3x3x3 convolutions; the decoder, deepest step first, as the network runs it
//! (the 1x1x1 convolution that halves the channels, the upsampling, the fusing 1x1x1
//! convolution); the head's 1x1x1 convolution; the nine GroupNorms with SiLU (in half and
//! in split the first level's twice: before a 3x3x3 convolution and before the head); the
//! head's pooling over depth, against the host's float64, every value.
use crate::{
    conv::{ConvBackend, Precision},
    layers::{UpsampleKind, model},
    model::{Convolution, pool, pool_last, softmax, tensor},
    product::noise,
};
use anyhow::{Result, ensure};
use burn_kernels::selfcheck::{greatest, judge, read, run_with};
use serde_json::{Value, json};
use std::time::Instant;

pub use burn_kernels::selfcheck::{
    FLOAT16_RESULT_TOLERANCE, FLOAT32_TOLERANCE, SPLIT_TOLERANCE, TF32_TOLERANCE,
};

/// Depth, height and width of the model's first level, where the head pools.
const HEAD: [usize; 3] = [16, 128, 128];

/// The head's pooling over depth as the network runs it, against the host.
fn pooling<B: ConvBackend>(
    settings: &Convolution<B>,
    device: &B::Device,
    batch: usize,
    seed: u64,
) -> Result<Value> {
    let start = Instant::now();
    let half = settings.precision != Precision::Float32;
    let [d, h, w] = HEAD;
    let logits: Vec<f32> = (0..d).map(|i| i as f32 * 0.13).collect();
    let weights = softmax(&logits);
    let attention = tensor::<B, 5>(weights.clone(), [1, 1, d, 1, 1], device);
    let values = noise(batch * d * h * w, seed);
    let got = read(if half {
        pool_last(
            tensor::<B, 5>(values.clone(), [batch, d, h, w, 1], device),
            attention,
        )
    } else {
        pool(
            tensor::<B, 5>(values.clone(), [batch, 1, d, h, w], device),
            attention,
        )
    })?;
    let mut expected = vec![0f64; batch * h * w];
    for b in 0..batch {
        for (z, &weight) in weights.iter().enumerate() {
            for p in 0..h * w {
                expected[b * h * w + p] +=
                    f64::from(weight) * f64::from(values[(b * d + z) * h * w + p]);
            }
        }
    }
    ensure!(
        got.len() == expected.len(),
        "self-check: the pooling's result has another size"
    );
    let path = format!("the head's pooling over depth ({d}x{h}x{w}, {batch} a batch)");
    let kernel = "Burn's tensor operations (its reduce autotuner)";
    let whole = greatest(&got, &expected);
    judge(
        &path,
        kernel,
        "the host's float64",
        whole,
        FLOAT32_TOLERANCE,
        false,
    )?;
    Ok(json!({
        "path": path, "kernel": kernel, "reference": "the host's float64", "values": got.len(),
        "greatest_difference": whole.0, "greatest_value": whole.1, "arithmetic": "float32",
        "seconds": start.elapsed().as_secs_f64(),
    }))
}

/// The whole check for a network that computes as `settings` say, `batch` windows a batch.
/// An error if any path disagrees; else the record of every path and of the arithmetic
/// the float32 products ran in.
pub(crate) fn run<B: ConvBackend>(
    settings: &Convolution<B>,
    device: &B::Device,
    batch: usize,
) -> Result<Value> {
    // With `up-first` the 1x1x1 convolution that halves the channels runs before the
    // upsampling, on the small tensor.
    let half = settings.precision != Precision::Float32;
    let up_first = half && settings.plan.upsample == UpsampleKind::UpFirst;
    run_with(settings, device, batch, &model(up_first), |next_seed| {
        Ok(vec![pooling(settings, device, batch, next_seed())?])
    })
}
