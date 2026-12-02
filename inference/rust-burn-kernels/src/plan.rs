//! `plan`: a plan file for a model on the device at hand, made by the search `layers` has.
//!
//! For each of the model's 3x3x3 layers `layers::search` times the default kernel, the
//! seeds (that layer's kernel of the model's own seed plans and of every `--seed` plan)
//! and, while the budget lasts, the tilings its rounds find from there. The plan takes for
//! each layer the fastest kernel timed whose result on the layer's test operands is the
//! default kernel's in every bit (`values_differing` 0; agreeing within a thousandth is
//! not enough): such a kernel changes a forward pass's time and none of its values.
//! GroupNorm and the upsampling are the base plan's: without one, the fused GroupNorm and
//! the upsampling after the 1x1x1 convolution (`HalfPlan::fused`).
//!
//! The file is the object `HalfPlan::record` writes (`norm`, `upsample`, `kernels`), which
//! `HalfPlan::from_file` reads back, and beside those three fields what the plan was found
//! on and each layer's times. A plan belongs to a model, a device and a batch size.
use crate::{
    backend,
    conv::KernelSpec,
    file_hash,
    layers::{self, HalfPlan, Layer, Model, PlanFile, SearchOptions},
    write_json,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// A plan whose kernels the search times on every layer before its rounds.
#[derive(Clone, Debug)]
pub struct Seed {
    /// As given: a plan's name, or `@FILE`.
    pub name: String,
    pub plan: HalfPlan,
    pub file: Option<PlanFile>,
}

#[derive(Clone, Debug)]
pub struct PlanOptions {
    /// `cuda` or `metal`; there is no default.
    pub backend: String,
    pub tune_cache: Option<PathBuf>,
    pub batch_size: usize,
    /// Seconds for the rounds of the search over all the layers together (see `shares`).
    /// The default kernel and the seeds are timed on every layer whatever the budget.
    pub budget_seconds: f64,
    pub seeds: Vec<Seed>,
    /// The file to write; it must not exist.
    pub out: PathBuf,
    /// The plan the search starts from, and its name if it has one: its GroupNorm and
    /// upsampling are kept, its kernels are what the search replaces. None for
    /// `HalfPlan::fused`.
    pub base: Option<(String, HalfPlan)>,
    /// Plans of the model's own, by name, whose kernels are timed on every layer before
    /// those of `seeds`.
    pub own_seeds: Vec<(String, HalfPlan)>,
}
impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            backend: String::new(),
            tune_cache: None,
            batch_size: 1,
            budget_seconds: 300.0,
            seeds: Vec::new(),
            out: PathBuf::new(),
            base: None,
            own_seeds: Vec::new(),
        }
    }
}

/// Rounds of the search on a layer, if its time allows as many.
const ROUNDS: usize = 6;
const RULE: &str = "for each layer the fastest kernel timed whose result on the layer's test operands is the \
     default kernel's in every bit (values_differing 0)";

/// The order the layers are searched in, and each one's share of the budget: the layers a
/// forward pass runs more than once first, three quarters of the budget between them (a
/// card's own tiling gained there), then the layers it runs once, a quarter between them
/// (on the cards searched so far they gained little); with layers of one kind only, the
/// whole budget between those. A layer's rounds may start until the shares up to it are
/// spent, counted from the start of the whole search: a layer that overruns on a slow host
/// takes its time from the ones after it, and the last ones are then timed (default kernel
/// and seeds) without a search.
pub fn shares(layers: &[Layer]) -> Vec<(usize, f64)> {
    let large = |index: &usize| layers[*index].calls > 1;
    let all = 0..layers.len();
    let larges = all.clone().filter(large).count();
    let others = layers.len() - larges;
    let (to_large, to_others) = if larges > 0 && others > 0 {
        (0.75, 0.25)
    } else {
        (1.0, 1.0)
    };
    all.clone()
        .filter(large)
        .map(|index| (index, to_large / larges as f64))
        .chain(
            all.filter(|index| !large(index))
                .map(|index| (index, to_others / others as f64)),
        )
        .collect()
}

/// One layer of the plan from the records of the search (`kernels` of `layers::search`,
/// the default kernel's first): the fastest kernel whose result is the default kernel's in
/// every bit, with the default kernel's time and its own, and what became of each seed.
fn choose(layer: &str, kernels: &[Value], seeds: &[(String, KernelSpec)]) -> Result<Value> {
    let milliseconds = |record: &Value| record["median_seconds"].as_f64().map(|s| s * 1e3);
    let same = |record: &&Value| record["ok"] == true && record["values_differing"] == 0;
    let default = kernels
        .first()
        .filter(|record| record["spec"] == KernelSpec::default().to_string().as_str())
        .with_context(|| format!("{layer}: the default kernel was not timed"))?;
    if default["ok"] != true {
        bail!(
            "{layer}: the default kernel did not run, so no kernel can be held to its result: {}",
            default["error"].as_str().unwrap_or("no error recorded")
        );
    }
    let best = kernels
        .iter()
        .filter(same)
        .filter_map(|record| Some((milliseconds(record)?, record)))
        .min_by(|a, b| a.0.total_cmp(&b.0));
    let mut entry = json!({
        "layer": layer,
        "kernel": best.map_or(&default["spec"], |(_, record)| &record["spec"]),
        "default_ms": milliseconds(default),
        "kernel_ms": best.map_or(milliseconds(default), |(ms, _)| Some(ms)),
        "kernels_tried": kernels.len(),
        "kernels_that_ran": kernels.iter().filter(|record| record["ok"] == true).count(),
        "kernels_same_in_every_bit": kernels.iter().filter(same).count(),
    });
    if best.is_none() {
        entry["note"] = "no kernel gave the default kernel's result in every bit, the default kernel run again \
             included; the default kernel is kept"
            .into();
    }
    entry["seeds"] = seeds
        .iter()
        .map(|(from, spec)| {
            let name = spec.to_string();
            let record = kernels
                .iter()
                .find(|record| record["spec"] == name.as_str());
            json!({
                "from": from,
                "kernel": name,
                "ms": record.and_then(milliseconds),
                "same_in_every_bit": record.is_some_and(|record| same(&record)),
                // The first line: a kernel the device cannot compile says so at length.
                "error": record
                    .and_then(|record| record["error"].as_str())
                    .map(|error| error.lines().next().unwrap_or_default()),
            })
        })
        .collect();
    Ok(entry)
}

/// Seconds since 1970 as `YYYY-MM-DDTHH:MM:SSZ`, universal time.
fn utc(seconds: u64) -> String {
    // Days since 1970-01-01 to a date of the civil calendar, by 400-year eras that start
    // on a 1 March (Hinnant's `civil_from_days`).
    let (days, rest) = ((seconds / 86_400) as i64 + 719_468, seconds % 86_400);
    let (era, day_of_era) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = if march_month < 10 {
        march_month + 3
    } else {
        march_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// What `nvidia-smi` lists, a line a card (name, memory, driver), where the tool is
/// installed. CubeCL's CUDA backend says of its device only its index (`Cuda(0)`), so
/// this is the one place a card's name can come from; it lists every card of the machine,
/// not the one CUDA shows this process.
fn nvidia_smi() -> Option<Vec<String>> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ])
        .output()
        .ok()?;
    output.status.success().then(|| {
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .map(|line| line.trim().to_string())
            .filter(|line| !line.is_empty())
            .collect()
    })
}

/// `plan`: searches the model's layers on the device and writes the plan file `o.out`.
/// Progress on standard error; the file's content is returned. The search runs in
/// processes of this program (see `layers`).
pub fn plan(model: &Model, o: &PlanOptions) -> Result<Value> {
    ensure!(
        matches!(o.backend.as_str(), "cuda" | "metal"),
        "plan needs --backend cuda or --backend metal"
    );
    ensure!(o.batch_size > 0, "batch-size must be positive");
    ensure!(
        o.budget_seconds.is_finite() && o.budget_seconds >= 0.0,
        "budget-seconds must not be negative"
    );
    ensure!(!o.out.as_os_str().is_empty(), "plan needs --out FILE");
    ensure!(
        fs::symlink_metadata(&o.out).is_err(),
        "{} already exists",
        o.out.display()
    );
    backend::check(&o.backend, o.tune_cache.as_deref())?;
    let layers = &model.layers;
    let (base_name, mut plan) = match &o.base {
        Some((name, plan)) => (Some(name), plan.clone()),
        None => (None, HalfPlan::fused(layers)),
    };
    // Every plan named has a kernel for each of the model's layers.
    let base = "the search starts from".to_string();
    let own = o.own_seeds.iter().map(|(name, plan)| (name, plan));
    let asked = o.seeds.iter().map(|seed| (&seed.name, &seed.plan));
    for (name, seed) in own.chain(asked).chain([(&base, &plan)]) {
        ensure!(
            &seed.layers == layers && seed.kernels.len() == layers.len(),
            "the plan {name} is not a plan of this model's layers"
        );
    }
    let mut entries = vec![Value::Null; layers.len()];
    let (mut hardware, mut device) = (Value::Null, Value::Null);
    let start = Instant::now();
    let mut until = 0.0;
    for (index, share) in shares(layers) {
        let layer = &layers[index];
        until += share * o.budget_seconds;
        let budget = until - start.elapsed().as_secs_f64();
        let searched = budget >= 1.0;
        let mut seeds: Vec<(String, KernelSpec)> = o
            .own_seeds
            .iter()
            .map(|(name, plan)| (name.clone(), plan.kernels[index]))
            .collect();
        seeds.extend(
            o.seeds
                .iter()
                .map(|seed| (seed.name.clone(), seed.plan.kernels[index])),
        );
        let layer_start = Instant::now();
        let report = layers::search(
            model,
            &SearchOptions {
                backend: o.backend.clone(),
                tune_cache: o.tune_cache.clone(),
                layers: vec![index],
                batch_size: o.batch_size,
                specs: seeds.iter().map(|(_, spec)| *spec).collect(),
                generations: if searched { ROUNDS } else { 0 },
                budget_seconds: budget.max(0.0),
                ..SearchOptions::default()
            },
        )
        .with_context(|| format!("the search on layer {}", layer.name))?;
        (hardware, device) = (report["hardware"].clone(), report["backend_used"].clone());
        let kernels = report["layers"][0]["kernels"]
            .as_array()
            .context("the search's record has no kernels")?;
        let mut entry = choose(layer.name, kernels, &seeds)?;
        if let Some(note) = entry["note"].as_str() {
            eprintln!("  {}: {note}", layer.name);
        }
        entry["search_budget_seconds"] = if searched { budget } else { 0.0 }.into();
        entry["seconds"] = layer_start.elapsed().as_secs_f64().into();
        plan.kernels[index] = KernelSpec::parse(entry["kernel"].as_str().unwrap_or_default())?;
        entries[index] = entry;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("the clock is before 1970")?
        .as_secs();
    let seeds: Vec<Value> = o
        .own_seeds
        .iter()
        .map(|(name, _)| json!({"name": name}))
        .chain(o.seeds.iter().map(|seed| {
            let file = seed.file.as_ref();
            json!({
                "name": seed.name,
                "path": file.map(|file| &file.path),
                "sha256": file.map(|file| &file.sha256),
            })
        }))
        .collect();
    let rule = format!(
        "{RULE}; norm {} and upsample {}{}",
        plan.norm.name(),
        plan.upsample.name(),
        base_name.map_or(String::new(), |name| format!(", as {name}"))
    );
    let mut file = plan.record();
    for (key, value) in [
        ("tool", json!(format!("{} plan", model.name))),
        ("date", utc(now).into()),
        ("backend", json!(o.backend)),
        ("device", device),
        (
            "nvidia_smi",
            json!(if o.backend == "cuda" {
                nvidia_smi()
            } else {
                None
            }),
        ),
        ("hardware", hardware),
        ("batch_size", o.batch_size.into()),
        ("budget_seconds", o.budget_seconds.into()),
        ("search_seconds", start.elapsed().as_secs_f64().into()),
        ("rule", rule.into()),
        ("seeds", seeds.into()),
        (
            "binary_sha256",
            file_hash(&std::env::current_exe()?)?.into(),
        ),
        ("layers", entries.into()),
    ] {
        file[key] = value;
    }
    write_json(&o.out, &file)?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::layer;

    /// A model of four layers, two of which a forward pass runs more than once.
    fn model() -> Model {
        Model {
            name: "test".into(),
            layers: vec![
                layer("first", 2, 24, [1, 1, 1], [6, 20, 20], 1),
                layer("wide", 24, 24, [1, 1, 1], [6, 20, 20], 3),
                layer("down", 24, 56, [2, 2, 2], [6, 20, 20], 1),
                layer("deep", 56, 56, [1, 1, 1], [3, 10, 10], 2),
            ],
            norms: Vec::new(),
            others: Vec::new(),
        }
    }

    fn timed(spec: &str, ms: f64, differing: u64) -> Value {
        json!({"spec": spec, "ok": true, "median_seconds": ms / 1e3, "values_differing": differing})
    }

    #[test]
    fn the_plan_takes_the_fastest_kernel_that_is_the_defaults_in_every_bit() -> Result<()> {
        let (a, b, c) = (
            "sync-cyclic/cmma/t16x16x16/p2x3x2/s16x1",
            "sync-cyclic/cmma/t32x8x16/p1x6x2/s16x1",
            "sync-strided/cmma/t8x32x16/p4x3x1/s4x1",
        );
        let seeds = [
            ("r4-t4".to_string(), KernelSpec::parse(c)?),
            ("@seed.json".to_string(), KernelSpec::parse(a)?),
        ];
        // A is the fastest and within a thousandth, but three of its values differ; C
        // cannot be launched; B is the fastest of those equal in every bit.
        let kernels = [
            timed("sync-cyclic/cmma", 1.0, 0),
            timed(a, 0.25, 3),
            timed(b, 0.5, 0),
            json!({"spec": c, "ok": false, "error": "cannot run here\nat length"}),
        ];
        let entry = choose("level1", &kernels, &seeds)?;
        assert_eq!(entry["kernel"], b);
        assert_eq!(
            (entry["default_ms"].as_f64(), entry["kernel_ms"].as_f64()),
            (Some(1.0), Some(0.5))
        );
        assert_eq!(entry["kernels_tried"], 4);
        assert_eq!(entry["kernels_that_ran"], 3);
        assert_eq!(entry["kernels_same_in_every_bit"], 2);
        assert!(entry.get("note").is_none());
        assert_eq!(
            entry["seeds"],
            json!([
                {"from": "r4-t4", "kernel": c, "ms": null, "same_in_every_bit": false, "error": "cannot run here"},
                {"from": "@seed.json", "kernel": a, "ms": 0.25, "same_in_every_bit": false, "error": null},
            ])
        );
        // Nothing faster that is equal: the default kernel, at its own time.
        let entry = choose("stem", &kernels[..2], &[])?;
        assert_eq!(entry["kernel"], "sync-cyclic/cmma");
        assert_eq!(entry["kernel_ms"], entry["default_ms"]);
        // The default kernel itself not equal to its own result when run again: kept, and
        // the entry says so.
        let entry = choose(
            "stem",
            &[timed("sync-cyclic/cmma", 1.0, 7), timed(a, 0.25, 3)],
            &[],
        )?;
        assert_eq!(entry["kernel"], "sync-cyclic/cmma");
        assert_eq!(entry["kernel_ms"].as_f64(), Some(1.0));
        assert!(
            entry["note"]
                .as_str()
                .is_some_and(|note| note.contains("is kept"))
        );
        // A layer whose default kernel did not run, or was not timed first, is an error.
        let failed = [json!({"spec": "sync-cyclic/cmma", "ok": false, "error": "no device"})];
        let error = choose("down3", &failed, &[]).unwrap_err().to_string();
        assert!(
            error.contains("down3") && error.contains("no device"),
            "{error}"
        );
        assert!(choose("down3", &kernels[1..], &[]).is_err());
        assert!(choose("down3", &[], &[]).is_err());
        Ok(())
    }

    #[test]
    fn the_budget_is_shared_between_all_the_layers_the_large_ones_first() {
        let layers = model().layers;
        let shares = shares(&layers);
        let order: Vec<&str> = shares
            .iter()
            .map(|&(index, _)| layers[index].name)
            .collect();
        assert_eq!(order, ["wide", "deep", "first", "down"]);
        assert!((shares.iter().map(|&(_, share)| share).sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!((shares[0].1, shares[2].1), (0.375, 0.125));
        // Five layers run more than once and five run once: three twentieths each, then
        // one twentieth each.
        let ten: Vec<Layer> = (0..10)
            .map(|index| layer("layer", 8, 8, [1; 3], [2, 2, 2], 1 + index % 2))
            .collect();
        let shares = super::shares(&ten);
        assert_eq!(shares[0], (1, 3.0 / 20.0));
        assert_eq!(shares[9], (8, 0.05));
        // Layers of one kind share the whole budget; no layers, no shares.
        for calls in [1, 4] {
            let same: Vec<Layer> = (0..4)
                .map(|_| layer("layer", 8, 8, [1; 3], [2, 2, 2], calls))
                .collect();
            assert_eq!(
                super::shares(&same),
                [(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)]
            );
        }
        assert!(super::shares(&[]).is_empty());
    }

    #[test]
    fn dates_hand_worked() {
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc(86_399), "1970-01-01T23:59:59Z");
        // 2000 was a leap year: its 29 February is day 11,016.
        assert_eq!(utc(11_016 * 86_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc(11_017 * 86_400), "2000-03-01T00:00:00Z");
        // 2100 is not: 28 February is followed by 1 March.
        assert_eq!(utc(4_107_456_000), "2100-02-28T00:00:00Z");
        assert_eq!(utc(4_107_542_400), "2100-03-01T00:00:00Z");
        // The day this was written, by `date -u -r 1795086000`.
        assert_eq!(utc(1_795_086_000), "2026-11-19T11:00:00Z");
    }

    #[test]
    fn what_is_refused_before_any_search() {
        let good = PlanOptions {
            backend: "metal".into(),
            out: PathBuf::from("plan.json"),
            ..PlanOptions::default()
        };
        let refused = |o: PlanOptions| plan(&model(), &o).unwrap_err().to_string();
        let error = refused(PlanOptions {
            backend: "cpu".into(),
            ..good.clone()
        });
        assert!(
            error.contains("--backend cuda or --backend metal"),
            "{error}"
        );
        assert!(refused(PlanOptions::default()).contains("--backend"));
        let error = refused(PlanOptions {
            out: PathBuf::new(),
            ..good.clone()
        });
        assert!(error.contains("--out FILE"), "{error}");
        let error = refused(PlanOptions {
            budget_seconds: -1.0,
            ..good.clone()
        });
        assert!(error.contains("budget-seconds"), "{error}");
        let error = refused(PlanOptions {
            batch_size: 0,
            ..good.clone()
        });
        assert!(error.contains("batch-size"), "{error}");
        // A file that is there is not written over.
        let error = refused(PlanOptions {
            out: std::env::current_exe().unwrap(),
            ..good.clone()
        });
        assert!(error.contains("already exists"), "{error}");
        // A plan of another model's layers, as a seed or as what the search starts from.
        let other = HalfPlan::fused(&model().layers[..3]);
        if backend::check("metal", None).is_ok() {
            let error = refused(PlanOptions {
                own_seeds: vec![("other".to_string(), other.clone())],
                ..good.clone()
            });
            assert!(
                error.contains("the plan other is not a plan of this model's layers"),
                "{error}"
            );
            let error = refused(PlanOptions {
                base: Some(("other".to_string(), other)),
                ..good
            });
            assert!(
                error.contains("is not a plan of this model's layers"),
                "{error}"
            );
        }
    }
}
