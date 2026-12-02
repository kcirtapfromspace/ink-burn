//! The ink model as the library takes a model (`burn_kernels::layers`): its ten 3x3x3
//! convolutions and its nine GroupNorms at full size, its 1x1x1 convolutions and
//! upsamplings, its plans by name, and the commands that time and search its layers
//! (`layers`, `layers-eval`, `norms`), which are the library's on these tables.
use crate::conv::KernelSpec;
use crate::model::group_count;
use anyhow::{Result, bail};
use serde_json::Value;

pub use burn_kernels::layers::{
    BURST, EvalOptions, HalfPlan, Layer, Model, Norm, NormKind, NormOptions, Other, PlanFile,
    Pointwise, SearchOptions, UpsampleKind, Upsampling, fits, layer,
};

/// The ten shapes, in the order the network meets them: the stem, then for each level its
/// residual blocks' convolution and the strided one that leads down from it.
pub const LAYERS: [Layer; 10] = [
    layer("stem", 1, 48, [1, 1, 1], [16, 128, 128], 1),
    layer("level0", 48, 48, [1, 1, 1], [16, 128, 128], 8),
    layer("down0", 48, 96, [1, 2, 2], [16, 128, 128], 1),
    layer("level1", 96, 96, [1, 1, 1], [16, 64, 64], 10),
    layer("down1", 96, 192, [2, 2, 2], [16, 64, 64], 1),
    layer("level2", 192, 192, [1, 1, 1], [8, 32, 32], 14),
    layer("down2", 192, 384, [2, 2, 2], [8, 32, 32], 1),
    layer("level3", 384, 384, [1, 1, 1], [4, 16, 16], 16),
    layer("down3", 384, 640, [2, 2, 2], [4, 16, 16], 1),
    layer("level4", 640, 640, [1, 1, 1], [2, 8, 8], 12),
];
/// The layer named, or numbered 0 to 9.
pub fn layer_index(name: &str) -> Result<usize> {
    burn_kernels::layers::layer_index(&LAYERS, name)
}

/// Depth, height and width of the model's five levels, and their channels.
const DIMS: [[usize; 3]; 5] = [
    [16, 128, 128],
    [16, 64, 64],
    [8, 32, 32],
    [4, 16, 16],
    [2, 8, 8],
];
const WIDTHS: [usize; 5] = [48, 96, 192, 384, 640];

/// The model as the library's search, plan and self-check take it: the ten layers, the
/// nine norms, and the decoder, deepest step first, as the network runs it: the 1x1x1
/// convolution that halves the channels, the upsampling, the fusing 1x1x1 convolution;
/// then the head. With `up_first` (the half pass by a plan whose upsampling is `up-first`)
/// the convolution that halves the channels runs on the small tensor and the upsampling
/// on half the channels.
pub fn model(up_first: bool) -> Model {
    let mut others = Vec::new();
    for (j, level) in (0..4).rev().enumerate() {
        others.push(Other::Pointwise(Pointwise {
            name: format!("up.{j}"),
            channels: WIDTHS[level + 1],
            out: WIDTHS[level],
            input: DIMS[if up_first { level + 1 } else { level }],
            bias: false,
        }));
        others.push(Other::Upsampling(Upsampling {
            channels: if up_first {
                WIDTHS[level]
            } else {
                WIDTHS[level + 1]
            },
            from: DIMS[level + 1],
            to: DIMS[level],
        }));
        others.push(Other::Pointwise(Pointwise {
            name: format!("fuse.{j}"),
            channels: 2 * WIDTHS[level],
            out: WIDTHS[level],
            input: DIMS[level],
            bias: false,
        }));
    }
    others.push(Other::Pointwise(Pointwise {
        name: "head".into(),
        channels: WIDTHS[0],
        out: 1,
        input: DIMS[0],
        bias: true,
    }));
    Model {
        name: "ink-burn".into(),
        layers: LAYERS.to_vec(),
        norms: NORMS.to_vec(),
        others,
    }
}

/// The fastest kernel found for each layer on a Tesla T4 (SM 7.5, CUDA 12.8) by the fourth
/// stage's search (`layers`), in `LAYERS`' order. Each gives the default kernel's result
/// to the bit on its layer there. They need cooperative-matrix fragments 16 wide, which
/// CubeCL 0.10 lists for float16 on every CUDA card from SM 7.0 and not on Metal.
pub const T4_KERNELS: [&str; LAYERS.len()] = [
    "sync-cyclic/cmma/t16x16x16/p2x3x1/s4x1",
    "sync-cyclic/cmma/t16x16x16/p2x3x2/s16x1/problem/double",
    "sync-cyclic/cmma/t32x8x16/p1x12x1/s8x1",
    "sync-cyclic/cmma/t8x32x16/p4x3x1/s4x1",
    "sync-cyclic/cmma/t16x16x16/p2x6x2/s16x1/double",
    "sync-cyclic/cmma/t32x8x16/p1x12x2/s16x1/problem",
    "sync-cyclic/cmma/t16x16x16/p1x6x2/s4x1",
    "sync-cyclic/cmma/t32x8x16/p1x8x2/s8x1",
    "sync-cyclic/cmma/t32x8x16/p1x8x2/s4x1",
    "sync-tilewise/cmma/t32x8x16/p1x2x8/s2x4",
];
/// The plans `--plan` knows by name.
pub const PLAN_NAMES: [&str; 3] = ["b3", "r4", "r4-t4"];
/// The default plan, `b3`: the third stage's network (Burn's operations, and cubek's own
/// tiling for every layer).
pub fn default_plan() -> HalfPlan {
    HalfPlan::for_layers(&LAYERS)
}
/// A plan by name. `b3` is the third stage's network, the default. `r4` is the fourth
/// stage's on any GPU backend: the fused GroupNorm, the decoder's 1x1x1 convolution
/// before the fused upsampling, cubek's own tilings. `r4-t4` is `r4` with the kernels
/// found on a Tesla T4 (`T4_KERNELS`), for CUDA.
pub fn named(name: &str) -> Result<HalfPlan> {
    let fourth = HalfPlan::fused(&LAYERS);
    Ok(match name {
        "b3" => default_plan(),
        "r4" => fourth,
        "r4-t4" => {
            let mut plan = fourth;
            for (kernel, spec) in plan.kernels.iter_mut().zip(T4_KERNELS) {
                *kernel = KernelSpec::parse(spec)?;
            }
            plan
        }
        _ => bail!("plan must be b3, r4, r4-t4 or @FILE"),
    })
}
/// The plan `--plan` asks for: one by name, or `@FILE`, a plan file
/// (`HalfPlan::from_file`), with the file it came from.
pub fn chosen(argument: &str) -> Result<(HalfPlan, Option<PlanFile>)> {
    let Some(path) = argument.strip_prefix('@') else {
        return Ok((named(argument)?, None));
    };
    let (plan, file) = HalfPlan::from_file(&LAYERS, path)?;
    Ok((plan, Some(file)))
}

/// `layers-eval`: one layer, the kernels given, a line for each on standard output.
pub fn evaluate(o: &EvalOptions) -> Result<()> {
    burn_kernels::layers::evaluate(&model(false), o)
}
/// `layers-eval` from its command line: what `layers` starts, one process for a run of
/// kernels on one layer.
pub fn evaluate_command(arguments: &[String]) -> Result<()> {
    burn_kernels::layers::evaluate_command(&model(false), arguments)
}
/// `layers`: for each layer the default kernel, the kernels asked for, and a search for
/// the fastest tiling. Progress on standard error; the whole record is returned.
pub fn search(o: &SearchOptions) -> Result<Value> {
    burn_kernels::layers::search(&model(false), o)
}

/// A norm of the model: its groups are `model::group_count`'s.
const fn norm(
    name: &'static str,
    channels: usize,
    input: [usize; 3],
    before_3x3x3: usize,
    before_1x1x1: usize,
) -> Norm {
    burn_kernels::layers::norm(
        name,
        channels,
        group_count(channels),
        input,
        before_3x3x3,
        before_1x1x1,
    )
}
/// The nine shapes: the blocks' and the downward convolutions' norms of each level (and
/// the head's, on level 0), and the norm of each fusing stage, on twice the channels.
pub const NORMS: [Norm; 9] = [
    norm("level0", 48, [16, 128, 128], 9, 1),
    norm("fuse.3", 96, [16, 128, 128], 0, 1),
    norm("level1", 96, [16, 64, 64], 11, 0),
    norm("fuse.2", 192, [16, 64, 64], 0, 1),
    norm("level2", 192, [8, 32, 32], 15, 0),
    norm("fuse.1", 384, [8, 32, 32], 0, 1),
    norm("level3", 384, [4, 16, 16], 17, 0),
    norm("fuse.0", 768, [4, 16, 16], 0, 1),
    norm("level4", 640, [2, 8, 8], 12, 0),
];
/// `norms`: GroupNorm with SiLU on each of the model's nine shapes, from Burn's operations
/// and from this port's fused kernels, timed in runs of `BURST` calls and a wait.
pub fn norms(o: &NormOptions) -> Result<Value> {
    burn_kernels::layers::norms(&model(false), o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use serde_json::json;

    #[test]
    fn the_layers_are_the_networks() {
        // 65 3x3x3 convolutions a window, about half a trillion multiply-adds.
        assert_eq!(LAYERS.iter().map(|l| l.calls).sum::<usize>(), 65);
        // 69 GroupNorms: 64 before a 3x3x3 convolution, the four fusing stages and the head.
        assert_eq!(NORMS.iter().map(|n| n.before_3x3x3).sum::<usize>(), 64);
        assert_eq!(NORMS.iter().map(|n| n.before_1x1x1).sum::<usize>(), 5);
        let work: f64 = LAYERS
            .iter()
            .map(|l| l.calls as f64 * l.multiply_adds(1))
            .sum();
        assert!((work / 1e9 - 505.0).abs() < 1.0, "{work}");
        assert_eq!(LAYERS[1].problem(1), [262_144, 48, 1296]);
        assert_eq!(LAYERS[2].output(), [16, 64, 64]);
        assert_eq!(LAYERS[9].problem(2), [256, 640, 17_280]);
        assert_eq!(layer_index("level3").unwrap(), 7);
        assert_eq!(layer_index("9").unwrap(), 9);
        assert!(layer_index("10").is_err());
    }

    #[test]
    fn named_plans() -> Result<()> {
        assert_eq!(named("b3")?, default_plan());
        let fourth = named("r4")?;
        assert_eq!(
            (fourth.norm, fourth.upsample),
            (NormKind::Fused, UpsampleKind::UpFirst)
        );
        assert_eq!(fourth.kernels, default_plan().kernels);
        let tuned = named("r4-t4")?;
        assert_eq!((tuned.norm, tuned.upsample), (fourth.norm, fourth.upsample));
        // Every kernel of the T4's table is a tiling that wastes no column of its layer
        // and fits a T4's cube and shared memory.
        for ((layer, spec), text) in LAYERS.iter().zip(&tuned.kernels).zip(T4_KERNELS) {
            assert_eq!(spec.to_string(), text);
            let [m, n, _] = layer.problem(1);
            let tiling = spec.tiling.unwrap();
            assert!(fits(&tiling, m, n, 32, 61_440), "{} {spec}", layer.name);
            assert_eq!(
                tuned.kernel(layer.channels, layer.out, layer.stride, layer.input),
                Some(spec)
            );
            // At another size (a 16 px window, say) the layer of this shape is the same one.
            assert_eq!(
                tuned.kernel(layer.channels, layer.out, layer.stride, [16, 16, 16]),
                Some(spec)
            );
        }
        assert_eq!(tuned.record()["kernels"]["level4"], T4_KERNELS[9]);
        assert_eq!(tuned.record()["norm"], "fused");
        assert_eq!(tuned.record()["upsample"], "up-first");
        for name in PLAN_NAMES {
            assert!(named(name).is_ok());
        }
        assert!(named("t4").is_err());
        // A layer's kernel by name, and what is refused.
        let mut plan = default_plan();
        plan.set_kernel("level2=sync-strided/cmma")?;
        assert_eq!(plan.kernels[5].to_string(), "sync-strided/cmma");
        assert!(plan.set_kernel("level9=sync-cyclic/cmma").is_err());
        assert!(plan.set_kernel("level2").is_err());
        assert!(plan.kernel(48, 48, [2, 2, 2], [16, 128, 128]).is_none());
        assert!(NormKind::parse("burn").is_err() && UpsampleKind::parse("first").is_err());
        Ok(())
    }

    #[test]
    fn a_plan_comes_back_from_its_record_and_from_a_file() -> Result<()> {
        // The record of a plan is that plan again, whatever stands beside its three fields.
        for name in PLAN_NAMES {
            let plan = named(name)?;
            assert_eq!(HalfPlan::from_record(&LAYERS, &plan.record())?, plan);
        }
        let mut plan = named("r4-t4")?;
        plan.set_kernel("level2=sync-strided/cmma/t32x8x16/p1x6x4/s8x2/row/problem/double")?;
        plan.set_kernel("down3=sync-tilewise/cmma")?;
        plan.norm = NormKind::Operations;
        let mut record = plan.record();
        record["card"] = "any".into();
        record["layers"] = json!([{"layer": "stem", "kernel": "not read"}]);
        assert_eq!(HalfPlan::from_record(&LAYERS, &record)?, plan);
        // What is refused, with the error naming it.
        let refused = |change: &dyn Fn(&mut Value)| -> String {
            let mut record = plan.record();
            change(&mut record);
            format!("{:#}", HalfPlan::from_record(&LAYERS, &record).unwrap_err())
        };
        let error = refused(&|r| {
            r["kernels"].as_object_mut().unwrap().remove("down2");
        });
        assert!(error.contains("kernels has no layer down2"), "{error}");
        let error = refused(&|r| r["kernels"]["level5"] = "sync-cyclic/cmma".into());
        assert!(error.contains("level5, which is no layer"), "{error}");
        let error = refused(&|r| r["kernels"]["level3"] = "sync-cyclic/wmma".into());
        assert!(
            error.contains("the kernel of layer level3") && error.contains("wmma"),
            "{error}"
        );
        let error = refused(&|r| r["kernels"]["stem"] = 3.into());
        assert!(
            error.contains("the kernel of layer stem is not text"),
            "{error}"
        );
        let error = refused(&|r| {
            r.as_object_mut().unwrap().remove("norm");
        });
        assert!(error.contains("field norm"), "{error}");
        let error = refused(&|r| r["upsample"] = "first".into());
        assert!(error.contains("upsample must be"), "{error}");
        let error = refused(&|r| r["kernels"] = json!(["sync-cyclic/cmma"]));
        assert!(error.contains("a field kernels"), "{error}");
        // `--plan`: a name gives no file; `@FILE` gives the file's plan, its path and hash.
        assert_eq!(chosen("r4")?, (named("r4")?, None));
        assert!(chosen("r5").is_err());
        let path = crate::test_scratch("plan-file.json")?;
        std::fs::write(&path, serde_json::to_vec_pretty(&record)?)?;
        let (read, file) = chosen(&format!("@{}", path.display()))?;
        let file = file.context("the file of a plan read from one")?;
        assert_eq!(read, plan);
        assert_eq!((&file.path, &file.plan), (&path, &plan));
        assert_eq!(file.sha256, crate::file_hash(&path)?);
        // The record of a run says which file, and whether a flag changed the plan since.
        assert_eq!(
            file.record(&read),
            json!({"path": path, "sha256": file.sha256, "changed_after_reading": false})
        );
        let mut changed = read.clone();
        changed.set_kernel("stem=sync-cyclic/cmma")?;
        assert_eq!(file.record(&changed)["changed_after_reading"], true);
        // A file that is not there, is not JSON, or names no such layer: the error says
        // which file and what.
        std::fs::write(&path, b"norm: fused")?;
        let error = format!("{:#}", chosen(&format!("@{}", path.display())).unwrap_err());
        assert!(error.contains("plan-file.json is not JSON"), "{error}");
        record["kernels"]["level9"] = "sync-cyclic/cmma".into();
        std::fs::write(&path, serde_json::to_vec(&record)?)?;
        let error = format!("{:#}", chosen(&format!("@{}", path.display())).unwrap_err());
        assert!(
            error.contains("plan-file.json") && error.contains("level9, which is no layer"),
            "{error}"
        );
        std::fs::remove_file(&path)?;
        let error = format!("{:#}", chosen(&format!("@{}", path.display())).unwrap_err());
        assert!(error.contains("Opening the plan file"), "{error}");
        Ok(())
    }
}
