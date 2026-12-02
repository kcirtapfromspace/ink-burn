//! `ink-burn plan`: a plan file for the device at hand, made by the library's search
//! (`burn_kernels::plan`) on the model's ten layers.
//!
//! The search starts from `r4` (the fused GroupNorm, the upsampling after the 1x1x1
//! convolution) and times on every layer, before its rounds, the default kernel, the T4's
//! kernel for the layer (`r4-t4`) and that layer's kernel of every `--seed` plan. The five
//! `level` layers are searched first, three twentieths of the budget each (a window runs
//! them 8 to 16 times), then the five a window runs once, one twentieth each.
//!
//! The file is the object `HalfPlan::record` writes (`norm`, `upsample`, `kernels`), which
//! `--plan @FILE` reads back, and beside those three fields what the plan was found on and
//! each layer's times. A plan belongs to a device and a batch size.
use crate::layers::{chosen, model, named};
use anyhow::Result;
use serde_json::Value;

pub use burn_kernels::plan::{PlanOptions, Seed, shares};

/// What `--seed` takes: what `--plan` takes.
pub fn seed(argument: &str) -> Result<Seed> {
    let (plan, file) = chosen(argument)?;
    Ok(Seed {
        name: argument.into(),
        plan,
        file,
    })
}

/// `plan`: searches the ten layers on the device and writes the plan file `o.out`.
/// Progress on standard error; the file's content is returned.
pub fn plan(o: &PlanOptions) -> Result<Value> {
    let o = PlanOptions {
        base: Some(("r4".to_string(), named("r4")?)),
        own_seeds: vec![("r4-t4".to_string(), named("r4-t4")?)],
        ..o.clone()
    };
    burn_kernels::plan::plan(&model(false), &o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file_hash;
    use crate::layers::{LAYERS, NormKind, UpsampleKind};
    use anyhow::Context;
    use std::{
        fs,
        path::{Path, PathBuf},
    };

    #[test]
    fn the_budget_is_shared_between_all_ten_layers_the_large_ones_first() {
        let shares = shares(&LAYERS);
        let order: Vec<&str> = shares
            .iter()
            .map(|&(index, _)| LAYERS[index].name)
            .collect();
        assert_eq!(
            order,
            [
                "level0", "level1", "level2", "level3", "level4", "stem", "down0", "down1",
                "down2", "down3"
            ]
        );
        assert!((shares.iter().map(|&(_, share)| share).sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((shares[..5].iter().map(|&(_, share)| share).sum::<f64>() - 0.75).abs() < 1e-12);
        // Three twentieths for each `level` layer and one twentieth for each of the others.
        assert!(shares[..5].iter().all(|&(_, share)| share == 3.0 / 20.0));
        assert!(shares[5..].iter().all(|&(_, share)| share == 0.05));
    }

    #[test]
    fn a_seed_is_a_plan_as_plan_takes_one() {
        assert!(seed("r4-t4").is_ok_and(|seed| seed.file.is_none()));
        assert!(seed("@no-such-plan.json").is_err() && seed("t4").is_err());
        // The command's own checks come first, as before the library had the search.
        let error = plan(&PlanOptions::default()).unwrap_err().to_string();
        assert!(error.contains("--backend"), "{error}");
    }

    /// The plans the sender's jobs found on rented cards (`plans/`). They are data: the
    /// code names no card, and this reads whatever files the folder holds. They cannot run
    /// on Metal, which has no fragment 16 deep.
    #[test]
    fn the_plans_found_on_the_cards_parse() -> Result<()> {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("plans");
        let mut paths: Vec<PathBuf> = fs::read_dir(&folder)?
            .map(|entry| Ok(entry?.path()))
            .collect::<Result<_>>()?;
        paths.retain(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        });
        paths.sort();
        assert!(paths.len() >= 5, "{paths:?}");
        // (the job that found it, its batch size, the plan)
        let mut found = Vec::new();
        for path in &paths {
            let name = path.display().to_string();
            let (plan, file) = chosen(&format!("@{name}"))?;
            let file = file.context("a plan file")?;
            assert_eq!(file.sha256, file_hash(path)?);
            assert_eq!(file.plan, plan);
            assert_eq!(
                (plan.norm, plan.upsample),
                (NormKind::Fused, UpsampleKind::UpFirst),
                "{name}"
            );
            // The three fields are a record's `half_plan` again.
            let record: Value = serde_json::from_slice(&fs::read(path)?)?;
            for field in ["norm", "upsample", "kernels"] {
                assert_eq!(record[field], plan.record()[field], "{name}");
            }
            let batch = record["batch_size"].as_u64().context("batch_size")? as usize;
            let job = record["found_by"]["job"].as_str().context("found_by")?;
            assert!(batch >= 1 && !job.is_empty(), "{name}");
            // Every kernel is a fixed tiling that wastes no column of its layer, and the
            // file's list of layers names the same kernels.
            let listed = record["layers"].as_array().context("layers")?;
            assert_eq!(listed.len(), LAYERS.len(), "{name}");
            for ((layer, spec), entry) in LAYERS.iter().zip(&plan.kernels).zip(listed) {
                let tiling = spec
                    .tiling
                    .with_context(|| format!("{name} {}", layer.name))?;
                let [_, columns, _] = layer.problem(batch);
                assert!(columns.is_multiple_of(tiling.stage_elements()[1] as usize));
                assert_eq!(entry["layer"], layer.name, "{name}");
                assert_eq!(entry["kernel"], spec.to_string().as_str(), "{name}");
                assert!(entry["kernel_ms"].as_f64() <= entry["default_ms"].as_f64());
            }
            found.push((job.to_string(), batch, plan));
        }
        // A batch plan is its job's one-a-batch plan with the five large layers' kernels
        // replaced.
        let mut batch_plans = 0;
        for (job, _, plan) in found.iter().filter(|(_, batch, _)| *batch > 1) {
            let (_, _, one) = found
                .iter()
                .find(|(other, batch, _)| other == job && *batch == 1)
                .with_context(|| format!("{job} has no one-a-batch plan"))?;
            for (index, layer) in LAYERS.iter().enumerate() {
                if layer.calls == 1 {
                    assert_eq!(one.kernels[index], plan.kernels[index], "{}", layer.name);
                }
            }
            assert_ne!(one.kernels, plan.kernels);
            batch_plans += 1;
        }
        assert!(batch_plans >= 2);
        Ok(())
    }
}
