//! The training loop of the reference (`train_softloss.py: main`), on host-memory stores.
//!
//! One update is `batch` examples: `replay` from the three-scroll store in its scroll-balanced
//! order, the rest from the other-scroll atlas by the mixture's group weights. They are
//! augmented together, run in microbatches whose gradients add up, clipped, and applied by
//! AdamW; an average of the weights follows. Every draw of an update comes from generators
//! seeded by the run's seed and the update's number, so a resumed run continues identically.
use crate::{
    augment::{self, Preset},
    data::{
        Atlas, AtlasItem, CONTEXT, CONTEXT_CT, CONTEXT_STATE, GroupStream, GroupStreamState,
        Member, PLANES, Role, StudioDoc, StudioItem, StudioStore, StudioStream, StudioStreamState,
    },
    defects::{self, Bank, Defects},
    eval, loss,
    model::{Model, save_named},
    optim::{self, AdamW, Ema, GradScaler, Schedule},
    precision::Precision,
};
use anyhow::{Context, Result, bail, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::Path,
    time::Instant,
};
use tch::{Kind, Tensor};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LossKind {
    /// `train_softloss.soft_terms` with this label smoothing.
    Soft(f64),
    /// `sparse_data.masked_terms`, the parent run's loss.
    Masked,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub total: i64,
    pub schedule: Schedule,
    pub weight_decay: f64,
    pub clip: f64,
    pub ema_decay: f64,
    /// Examples per update, and how many of them come from the three-scroll store.
    pub batch: usize,
    pub replay: usize,
    pub microbatch: usize,
    pub loss: LossKind,
    pub eval_every: i64,
    pub log_every: i64,
    pub seed: u64,
    pub precision: Precision,
    pub threads: usize,
    pub eval_batch: usize,
    /// Scores only the first patches of the holdout; for quick checks, never for a gate.
    pub eval_limit: Option<usize>,
    /// Stops after this many updates without the final export; for probes.
    pub stop_after: Option<i64>,
    /// Repeats the first update's examples and draws in every update; for the learning check.
    pub fixed_batch: bool,
    /// Draws replay examples from the opened training rows only, in a shuffled cycle, instead
    /// of the scroll-balanced order over the whole store; for a partly opened store.
    pub replay_from_opened_rows: bool,
    /// Turns the scroll-shift augmentation into its identity; for the learning check.
    pub plain_augmentation: bool,
    /// Step 2: how often a window gets a defect of our surfaces, and the SHA-256 of the bank
    /// of masks they are drawn from.
    pub defects: Option<(Defects, String)>,
}

pub struct Sources<'a> {
    pub doc: &'a StudioDoc,
    pub studio: &'a StudioStore,
    /// The other-scroll atlas and its groups; `None` only when `replay == batch`.
    pub atlas: Option<(&'a Atlas, &'a [Member])>,
    /// The bank of real valid masks; needed when the settings ask for defects.
    pub bank: Option<&'a Bank>,
}

/// A generator for one purpose (`stream`) of one update, from the run's seed.
fn update_rng(seed: u64, step: i64, stream: u64) -> StdRng {
    let mut z = seed
        ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ stream.wrapping_mul(0xD1B5_4A32_D192_ED03);
    // SplitMix64 finaliser: nearby inputs give unrelated seeds.
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    StdRng::seed_from_u64(z ^ (z >> 31))
}

/// `rng.multinomial(n, weights)`: how many of `n` draws fall to each weight.
fn multinomial(rng: &mut StdRng, n: usize, weights: &[f64]) -> Vec<usize> {
    let total: f64 = weights.iter().sum();
    let mut counts = vec![0; weights.len()];
    for _ in 0..n {
        let mut point = rng.r#gen::<f64>() * total;
        let mut chosen = weights.len() - 1;
        for (i, &weight) in weights.iter().enumerate() {
            if point < weight {
                chosen = i;
                break;
            }
            point -= weight;
        }
        counts[chosen] += 1;
    }
    counts
}

enum Replay {
    Balanced(StudioStream),
    Opened {
        entries: Vec<usize>,
        position: usize,
        cycle: u64,
        seed: u64,
    },
}
impl Replay {
    fn take(&mut self, n: usize) -> Vec<usize> {
        match self {
            Replay::Balanced(stream) => stream.take(n),
            Replay::Opened {
                entries,
                position,
                cycle,
                seed,
            } => {
                let mut out = Vec::with_capacity(n);
                while out.len() < n {
                    if *position == 0 {
                        entries.sort_unstable();
                        entries.shuffle(&mut update_rng(*seed, *cycle as i64, 3));
                    }
                    out.push(entries[*position]);
                    *position += 1;
                    if *position == entries.len() {
                        *position = 0;
                        *cycle += 1;
                    }
                }
                out
            }
        }
    }
    fn state(&self) -> Value {
        match self {
            Replay::Balanced(stream) => {
                let s = stream.state();
                json!({"epoch": s.epoch, "position": s.position})
            }
            Replay::Opened {
                position, cycle, ..
            } => json!({"cycle": cycle, "position": position}),
        }
    }
    fn load(&mut self, saved: &Value) -> Result<()> {
        let position = saved["position"]
            .as_u64()
            .context("Resume lacks a replay position")? as usize;
        match self {
            Replay::Balanced(stream) => stream.load(StudioStreamState {
                epoch: saved["epoch"]
                    .as_u64()
                    .context("Resume lacks a replay epoch")?,
                position,
            }),
            Replay::Opened {
                entries,
                position: p,
                cycle,
                seed,
            } => {
                *cycle = saved["cycle"]
                    .as_u64()
                    .context("Resume lacks a replay cycle")?;
                entries.sort_unstable();
                entries.shuffle(&mut update_rng(*seed, *cycle as i64, 3));
                ensure!(
                    position < entries.len(),
                    "Resume replay position out of range"
                );
                *p = position;
                Ok(())
            }
        }
    }
}

/// One update's examples on the model's device, before augmentation.
struct Examples {
    raw: Tensor,
    state: Tensor,
    legacy: augment::Legacy,
}

struct Sampler<'a> {
    sources: &'a Sources<'a>,
    settings: &'a Settings,
    replay: Replay,
    groups: Vec<GroupStream>,
    weights: Vec<f64>,
}
impl<'a> Sampler<'a> {
    fn new(sources: &'a Sources<'a>, settings: &'a Settings) -> Result<Self> {
        let host = settings.batch - settings.replay;
        let (groups, weights) = match sources.atlas {
            Some((_, members)) => (
                members
                    .iter()
                    .map(Member::stream)
                    .collect::<Result<Vec<_>>>()?,
                members.iter().map(|m| m.weight).collect::<Vec<_>>(),
            ),
            None => (Vec::new(), Vec::new()),
        };
        ensure!(
            host == 0 || !groups.is_empty(),
            "{host} examples an update need the other-scroll atlas"
        );
        let replay = if settings.replay_from_opened_rows {
            let entries: Vec<usize> = sources
                .studio
                .rows()
                .filter(|row| row.role == Role::Train)
                .flat_map(|row| row.entries.clone())
                .collect();
            ensure!(!entries.is_empty(), "No training row is opened");
            Replay::Opened {
                entries,
                position: 0,
                cycle: 0,
                seed: settings.seed,
            }
        } else {
            Replay::Balanced(StudioStream::new(sources.doc)?)
        };
        Ok(Self {
            sources,
            settings,
            replay,
            groups,
            weights,
        })
    }

    /// `train_softloss.produce`: group counts, group patches, replay entries, then the
    /// offsets and legacy parameters of all examples; replay examples come first.
    fn produce(&mut self, step: i64, device: tch::Device) -> Result<Examples> {
        let s = self.settings;
        let rng = &mut update_rng(s.seed, step, 1);
        let host = s.batch - s.replay;
        let counts = if host > 0 {
            multinomial(rng, host, &self.weights)
        } else {
            Vec::new()
        };
        let mut patches = Vec::with_capacity(host);
        for (stream, &count) in self.groups.iter_mut().zip(&counts) {
            patches.extend(stream.take(count));
        }
        let entries = self.replay.take(s.replay);
        let (offsets, legacy) = augment::draw(rng, s.batch);
        let mut ct = vec![0u8; s.batch * CONTEXT_CT];
        let mut state = vec![0u8; s.batch * CONTEXT_STATE];
        let (studio_ct, atlas_ct) = ct.split_at_mut(s.replay * CONTEXT_CT);
        let (studio_state, atlas_state) = state.split_at_mut(s.replay * CONTEXT_STATE);
        let items: Vec<StudioItem> = entries
            .iter()
            .zip(&offsets)
            .map(|(&entry, &offset)| StudioItem { entry, offset })
            .collect();
        self.sources
            .studio
            .fill(&items, studio_ct, studio_state, s.threads)?;
        if let Some((atlas, _)) = self.sources.atlas {
            let items: Vec<AtlasItem> = patches
                .iter()
                .zip(&offsets[s.replay..])
                .map(|(&patch, &offset)| AtlasItem { patch, offset })
                .collect();
            atlas.fill(&items, atlas_ct, atlas_state, s.threads)?;
        }
        let (n, side) = (s.batch as i64, CONTEXT as i64);
        Ok(Examples {
            raw: Tensor::f_from_slice(&ct)?
                .f_view([n, side, side, PLANES as i64])?
                .f_to_device(device)?,
            state: Tensor::f_from_slice(&state)?
                .f_view([n, side, side])?
                .f_to_device(device)?,
            legacy,
        })
    }

    fn state(&self) -> Value {
        json!({
            "replay": self.replay.state(),
            "groups": self.groups.iter().map(|g| {
                let s = g.state();
                json!({"cycle": s.cycle, "position": s.position, "patches": g.patches().len()})
            }).collect::<Vec<_>>(),
        })
    }

    fn load(&mut self, saved: &Value) -> Result<()> {
        self.replay.load(&saved["replay"])?;
        let groups = saved["groups"]
            .as_array()
            .context("Resume lacks group streams")?;
        ensure!(groups.len() == self.groups.len(), "Resume has other groups");
        for (stream, s) in self.groups.iter_mut().zip(groups) {
            ensure!(
                s["patches"].as_u64() == Some(stream.patches().len() as u64),
                "A group's patches changed since the resume file"
            );
            stream.load(GroupStreamState {
                cycle: s["cycle"].as_u64().context("Resume lacks a cycle")?,
                position: s["position"].as_u64().context("Resume lacks a position")? as usize,
            })?;
        }
        Ok(())
    }
}

fn write_atomic(path: &Path, value: &Value) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(value)?)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn settings_record(s: &Settings) -> Value {
    json!({
        "total_updates": s.total, "peak_lr": s.schedule.peak, "warmup_updates": s.schedule.warmup,
        "lr_floor_fraction": s.schedule.floor, "weight_decay": s.weight_decay,
        "gradient_clip_norm": s.clip, "ema_decay": s.ema_decay, "effective_batch": s.batch,
        "replay_per_update": s.replay, "microbatch": s.microbatch,
        "loss": match s.loss {
            LossKind::Soft(smooth) => json!({"kind": "0.5 masked BCE with label smoothing + 0.5 microbatch Dice (train_softloss.soft_terms)", "label_smoothing": smooth}),
            LossKind::Masked => json!({"kind": "0.5 masked BCE + 0.5 per-example Dice (sparse_data.masked_terms)"}),
        },
        "eval_every": s.eval_every, "seed": s.seed,
        "precision": s.precision.name(),
        "gradient_scaler": s.precision == Precision::Float16,
        "augmentation": if s.plain_augmentation { "legacy draws with the identity preset" } else { "Studio legacy + scroll-shift-v2 (rust-ink-train augment)" },
        "random_streams": "Rust StdRng seeded per update from the seed; the reference's NumPy streams are not reproduced",
        "defects": s.defects.as_ref().map(|(d, sha)| json!({"mask_share": d.mask_share, "edge_share": d.edge_share, "bank_sha256": sha,
            "applied": "after augmentation; CT zero and label unknown without surface; beyond an edge the CT mirrored and the label unknown"})),
        "fixed_batch": s.fixed_batch, "replay_from_opened_rows": s.replay_from_opened_rows,
        "eval_limit": s.eval_limit, "stop_after": s.stop_after,
    })
}

/// The values of a settings record that a resumed run must share with the run it continues.
fn resume_key(record: &Value) -> Value {
    let mut key = record.clone();
    for name in ["stop_after", "eval_limit", "eval_every"] {
        key.as_object_mut()
            .expect("settings are an object")
            .remove(name);
    }
    key
}

/// Draws the examples of `batches` updates exactly as training would, on the host, without a
/// model: a rehearsal of the stores, the mixture and the samplers over the full data before a
/// GPU is rented. Reports the time a batch takes and how many examples carried a label.
pub fn rehearse(sources: &Sources, settings: &Settings, batches: i64) -> Result<Value> {
    let mut sampler = Sampler::new(sources, settings)?;
    let began = Instant::now();
    let (mut labelled, mut inked) = (0f64, 0f64);
    for step in 0..batches {
        let examples = sampler.produce(step, tch::Device::Cpu)?;
        let per_example = |t: Tensor| -> Result<f64> {
            Ok(f64::try_from(
                t.f_to_kind(Kind::Float)?
                    .f_amax([1i64, 2].as_slice(), false)?
                    .f_sum(Kind::Float)?,
            )?)
        };
        labelled += per_example(examples.state.f_gt(0)?)?;
        inked += per_example(examples.state.f_eq(2)?)?;
    }
    let examples = (batches * settings.batch as i64).max(1) as f64;
    Ok(
        json!({"event": "rehearsal", "batches": batches, "examples_per_batch": settings.batch,
        "seconds_per_batch": began.elapsed().as_secs_f64() / batches.max(1) as f64,
        "share_of_examples_with_a_label_in_their_context": labelled / examples,
        "share_of_examples_with_ink_in_their_context": inked / examples,
        "sampler": sampler.state()}),
    )
}

/// Trains `model` in place and writes the run into `out`: `settings.json`, `training.jsonl`,
/// weights at every evaluation (`step-…`, `ema-…`), a resume pair, and at the end
/// `model.safetensors`, `model-ema.safetensors` and `training-result.json`, which it returns.
/// A run found in `out` with the same settings is continued from its resume pair.
pub fn run(model: &Model, sources: &Sources, settings: &Settings, out: &Path) -> Result<Value> {
    let s = settings;
    ensure!(
        s.batch >= 1
            && s.replay <= s.batch
            && s.microbatch >= 1
            && s.batch.is_multiple_of(s.microbatch),
        "The batch must be a whole number of microbatches and hold the replay examples"
    );
    ensure!(
        s.total >= 1 && s.eval_every >= 1 && s.log_every >= 1,
        "Counts are at least 1"
    );
    fs::create_dir_all(out)?;
    let device = model.device();
    let parameters = model.parameters();
    let record = settings_record(s);
    let mut sampler = Sampler::new(sources, s)?;
    let mut optimizer = AdamW::new(parameters, s.weight_decay)?;
    let mut ema = Ema::new(parameters, s.ema_decay)?;
    let mut scaler = GradScaler::new(s.precision == Precision::Float16 && device.is_cuda());
    let mut step = 0i64;
    let mut skipped = 0i64;
    let mut prior_seconds = 0f64;

    let (resume_json, resume_weights) = (out.join("resume.json"), out.join("resume.safetensors"));
    if resume_json.exists() {
        let saved: Value = serde_json::from_slice(&fs::read(&resume_json)?)?;
        ensure!(
            resume_key(&saved["settings"]) == resume_key(&record),
            "{} holds a run with other settings",
            out.display()
        );
        ensure!(
            saved["weights_sha256"] == json!(ink_studio::file_hash(&resume_weights)?),
            "The resume weights do not match their record"
        );
        let tensors = Tensor::read_safetensors(&resume_weights)?;
        tch::no_grad(|| -> Result<()> {
            for (name, p) in parameters {
                let key = format!("model.{name}");
                let (_, t) = tensors
                    .iter()
                    .find(|(n, _)| *n == key)
                    .with_context(|| format!("Resume file lacks {key}"))?;
                p.shallow_clone().f_copy_(&t.f_to_device(device)?)?;
            }
            Ok(())
        })?;
        step = saved["step"].as_i64().context("Resume lacks a step")?;
        optimizer.load(
            parameters,
            &tensors,
            saved["adamw_steps"].as_i64().context("adamw_steps")?,
        )?;
        ema.load(
            parameters,
            &tensors,
            saved["ema_updates"].as_i64().context("ema_updates")?,
        )?;
        scaler.scale = saved["scaler_scale"].as_f64().context("scaler_scale")?;
        scaler.clean = saved["scaler_clean"].as_i64().context("scaler_clean")?;
        skipped = saved["skipped_updates"].as_i64().unwrap_or(0);
        prior_seconds = saved["wall_seconds"].as_f64().unwrap_or(0.);
        sampler.load(&saved["sampler"])?;
        println!("{}", json!({"event": "resumed", "step": step}));
    } else {
        ensure!(
            !out.join("training.jsonl").exists(),
            "{} holds a run without a resume pair; use a new folder",
            out.display()
        );
        write_atomic(&out.join("settings.json"), &record)?;
    }
    let mut log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(out.join("training.jsonl"))?;
    let mut emit = |row: Value| -> Result<()> {
        println!("{row}");
        writeln!(log, "{row}")?;
        Ok(())
    };
    let began = Instant::now();
    let preset = if s.plain_augmentation {
        Preset::identity()
    } else {
        Preset::scroll_shift_v2()
    };

    let evaluate = |ema: &mut Ema, step: i64| -> Result<Value> {
        let raw = eval::holdout(
            model,
            sources.studio,
            s.eval_batch,
            s.threads,
            s.precision,
            s.eval_limit,
        )?;
        let raw_sha = model.save(&out.join(format!("step-{step:06}.safetensors")))?;
        ema.swap(parameters)?;
        let averaged = eval::holdout(
            model,
            sources.studio,
            s.eval_batch,
            s.threads,
            s.precision,
            s.eval_limit,
        )
        .and_then(|scores| {
            Ok((
                scores,
                model.save(&out.join(format!("ema-{step:06}.safetensors")))?,
            ))
        });
        ema.swap(parameters)?;
        let (averaged, ema_sha) = averaged?;
        Ok(json!({"event": "evaluation", "step": step,
            "weights": {"holdout": raw, "sha256": raw_sha},
            "ema": {"holdout": averaged, "sha256": ema_sha, "ema_updates": ema.updates}}))
    };

    if step == 0 {
        emit(evaluate(&mut ema, 0)?)?;
    }
    let last = s.stop_after.map_or(s.total, |stop| stop.min(s.total));
    let (mut interval_loss, mut interval_norm, mut interval_updates) = (0f64, 0f64, 0i64);
    let mut since_log = 0i64;
    let mut interval_began = Instant::now();
    let mut fixed: Option<Examples> = None;
    while step < last {
        let draw_step = if s.fixed_batch { 0 } else { step };
        let examples = match (s.fixed_batch, fixed.take()) {
            (true, Some(kept)) => kept,
            _ => sampler.produce(draw_step, device)?,
        };
        let (x, state) = augment::augment(
            &examples.raw,
            &examples.state,
            &examples.legacy,
            &mut update_rng(s.seed, draw_step, 2),
            &preset,
        )?;
        if s.fixed_batch {
            fixed = Some(examples);
        }
        let (x, state) = match (&s.defects, sources.bank) {
            (Some((defects, _)), Some(bank)) => {
                let rng = &mut update_rng(s.seed, draw_step, 4);
                let (x, state, _) = defects::apply(&x, &state, bank, *defects, rng)?;
                (x, state)
            }
            (Some(_), None) => bail!("The settings ask for defects and no bank of masks is given"),
            (None, _) => (x, state),
        };
        let core = state.f_narrow(2, 16, 96)?.f_narrow(3, 16, 96)?;
        let contributing = f64::try_from(
            core.f_gt(0)?
                .f_to_kind(Kind::Float)?
                .f_amax([1i64, 2, 3].as_slice(), false)?
                .f_sum(Kind::Float)?,
        )?;
        let lr = s.schedule.at(step);
        optim::zero_grad(parameters);
        let mut applied = false;
        let (mut loss_value, mut norm) = (f64::NAN, f64::NAN);
        if contributing > 0. {
            let mut per_example_sum = 0f64;
            for start in (0..s.batch).step_by(s.microbatch) {
                let xm = x.f_narrow(0, start as i64, s.microbatch as i64)?;
                let sm = state.f_narrow(0, start as i64, s.microbatch as i64)?;
                let logits = s.precision.scope(|| model.forward(&xm, true))?;
                let (loss_sum, logged) = match s.loss {
                    LossKind::Soft(smooth) => {
                        let terms = loss::soft_terms(&logits, &sm, smooth)?;
                        (terms.loss_sum, terms.per_example)
                    }
                    LossKind::Masked => {
                        let (vector, _) = loss::masked_terms(&logits, &sm)?;
                        (vector.f_sum(Kind::Float)?, vector.f_detach()?)
                    }
                };
                scaler
                    .scale_loss(&loss_sum.f_div_scalar(contributing)?)?
                    .f_backward()?;
                per_example_sum += f64::try_from(logged.f_sum(Kind::Float)?)?;
            }
            scaler.unscale(parameters)?;
            norm = optim::clip_grad_norm(parameters, s.clip)?;
            loss_value = per_example_sum / contributing;
            applied = scaler.settle(norm) && loss_value.is_finite();
            if applied {
                optimizer.update(parameters, lr)?;
                ema.update(parameters)?;
                interval_loss += loss_value;
                interval_norm += norm;
                interval_updates += 1;
            } else {
                // The reference skips an update whose loss or gradient is not finite.
                skipped += 1;
                emit(
                    json!({"event": "skipped_nonfinite", "step": step, "loss": format!("{loss_value}"),
                    "gradient_norm": format!("{norm}"), "scaler_scale": scaler.scale}),
                )?;
            }
        }
        step += 1;
        since_log += 1;
        if step <= 3 || step % s.log_every == 0 || step == last {
            let n = interval_updates.max(1) as f64;
            emit(
                json!({"event": "update", "step": step, "lr": lr, "loss": interval_loss / n,
                "gradient_norm": interval_norm / n, "applied_in_interval": interval_updates,
                "last_loss": if applied { json!(loss_value) } else { Value::Null },
                "last_gradient_norm": if applied { json!(norm) } else { Value::Null },
                "contributing": contributing, "skipped_updates": skipped,
                "scaler_scale": scaler.scale,
                "update_seconds": interval_began.elapsed().as_secs_f64() / since_log as f64,
                "wall_seconds": prior_seconds + began.elapsed().as_secs_f64()}),
            )?;
            (interval_loss, interval_norm, interval_updates) = (0., 0., 0);
            since_log = 0;
            interval_began = Instant::now();
        }
        if step % s.eval_every == 0 || step == s.total {
            emit(evaluate(&mut ema, step)?)?;
            let mut all: Vec<(String, Tensor)> = parameters
                .iter()
                .map(|(name, t)| (format!("model.{name}"), t.shallow_clone()))
                .collect();
            all.extend(optimizer.state(parameters));
            all.extend(ema.state(parameters));
            let sha = save_named(&all, &resume_weights)?;
            write_atomic(
                &resume_json,
                &json!({"step": step, "settings": record, "weights_sha256": sha,
                "adamw_steps": optimizer.steps, "ema_updates": ema.updates, "scaler_scale": scaler.scale,
                "scaler_clean": scaler.clean, "skipped_updates": skipped, "sampler": sampler.state(),
                "wall_seconds": prior_seconds + began.elapsed().as_secs_f64()}),
            )?;
            interval_began = Instant::now();
        }
    }
    let wall = prior_seconds + began.elapsed().as_secs_f64();
    if step < s.total {
        let result = json!({"status": "stopped", "step": step, "skipped_updates": skipped, "wall_seconds": wall});
        emit(json!({"event": "stopped", "result": result}))?;
        return Ok(result);
    }
    let weights = model.save(&out.join("model.safetensors"))?;
    ema.swap(parameters)?;
    let averaged = model.save(&out.join("model-ema.safetensors"));
    ema.swap(parameters)?;
    let result = json!({"status": "complete", "step": step, "model_sha256": weights,
        "ema_model_sha256": averaged?, "skipped_updates": skipped, "wall_seconds": wall, "settings": record});
    write_atomic(&out.join("training-result.json"), &result)?;
    File::open(out.join("training-result.json"))?.sync_all()?;
    emit(json!({"event": "complete", "result": result}))?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_generators_repeat_and_differ_by_step_and_stream() {
        let draw = |seed, step, stream| update_rng(seed, step, stream).r#gen::<u64>();
        assert_eq!(draw(7, 3, 1), draw(7, 3, 1));
        let all = [
            draw(7, 3, 1),
            draw(7, 4, 1),
            draw(7, 3, 2),
            draw(8, 3, 1),
            draw(7, 0, 1),
        ];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn multinomial_counts_sum_and_follow_the_weights() {
        let rng = &mut update_rng(1, 0, 0);
        let weights = [0.2, 0.0, 0.06, 0.74];
        let mut totals = [0usize; 4];
        for _ in 0..2000 {
            let counts = multinomial(rng, 44, &weights);
            assert_eq!(counts.iter().sum::<usize>(), 44);
            assert_eq!(counts[1], 0, "a weight of zero is never drawn");
            for (total, count) in totals.iter_mut().zip(counts) {
                *total += count;
            }
        }
        let n = 2000. * 44.;
        for (total, weight) in totals.iter().zip(weights) {
            let sigma = (n * weight * (1. - weight)).sqrt();
            assert!(
                (*total as f64 - n * weight).abs() <= 4. * sigma + 1e-9,
                "{total} draws for weight {weight}"
            );
        }
    }

    #[test]
    fn opened_row_replay_cycles_every_entry_and_resumes() -> Result<()> {
        let fresh = || Replay::Opened {
            entries: (10..17).collect(),
            position: 0,
            cycle: 0,
            seed: 5,
        };
        let mut replay = fresh();
        let first = replay.take(7);
        let mut sorted = first.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (10..17).collect::<Vec<_>>());
        let _ = replay.take(3);
        let saved = replay.state();
        let next = replay.take(9);
        let mut resumed = fresh();
        resumed.load(&saved)?;
        assert_eq!(resumed.take(9), next);
        assert_ne!(first, fresh().take(7).into_iter().rev().collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn a_resume_key_ignores_only_what_may_change_between_sittings() {
        let schedule = Schedule {
            peak: 6e-5,
            warmup: 200,
            total: 3000,
            floor: 0.02,
        };
        let base = Settings {
            total: 3000,
            schedule,
            weight_decay: 0.01,
            clip: 1.,
            ema_decay: 0.998,
            batch: 64,
            replay: 20,
            microbatch: 16,
            loss: LossKind::Soft(0.25),
            eval_every: 1000,
            log_every: 50,
            seed: 1,
            precision: Precision::BFloat16,
            threads: 8,
            eval_batch: 16,
            eval_limit: None,
            stop_after: None,
            fixed_batch: false,
            replay_from_opened_rows: false,
            plain_augmentation: false,
            defects: None,
        };
        let key = |s: &Settings| resume_key(&settings_record(s));
        let mut later = base.clone();
        later.stop_after = Some(20);
        later.eval_every = 500;
        assert_eq!(key(&base), key(&later));
        for change in [
            |s: &mut Settings| s.seed = 2,
            |s: &mut Settings| s.loss = LossKind::Masked,
            |s: &mut Settings| s.replay = 21,
            |s: &mut Settings| s.precision = Precision::Float32,
            |s: &mut Settings| s.schedule.peak = 1e-4,
        ] {
            let mut other = base.clone();
            change(&mut other);
            assert_ne!(key(&base), key(&other));
        }
    }
}
