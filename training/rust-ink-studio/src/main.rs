use anyhow::{Context, Result, bail, ensure};
use ink_studio::{Options, compare_devices, infer, initialize, load_network, model, write_json};
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut o = Options::default();
    let mut crop = None;
    let start = match a.first().map(String::as_str) {
        Some("infer") if a.len() >= 4 => 4,
        Some("compare-devices") if a.len() >= 3 => 3,
        Some("inventory") if a.len() >= 3 => 3,
        _ => bail!(
            "Usage: ink-studio infer CHECKPOINT STACK.npy OUT_DIR [--first-plane N] [--reverse] [--stride 64] [--batch-size B] [--threads 1..64] [--device cpu|mps] [--checkpoint-sha256 HASH]\n       ink-studio compare-devices CHECKPOINT STACK.npy --crop Y X [same options]\n       ink-studio inventory CHECKPOINT OUT_DIR [--checkpoint-sha256 HASH]"
        ),
    };
    let mut i = start;
    while i < a.len() {
        if a[i] == "--reverse" {
            o.reverse = true;
            i += 1;
            continue;
        }
        let v = a.get(i + 1).context("Missing flag value")?;
        match a[i].as_str() {
            "--first-plane" => o.first_plane = v.parse()?,
            "--stride" => o.stride = v.parse()?,
            "--batch-size" => o.batch_size = v.parse()?,
            "--threads" => o.threads = v.parse()?,
            "--device" => o.device = v.clone(),
            "--checkpoint-sha256" => o.checkpoint_sha256 = v.clone(),
            "--crop" => {
                crop = Some((
                    v.parse()?,
                    a.get(i + 2).context("--crop needs Y X")?.parse()?,
                ));
                i += 1;
            }
            _ => bail!("Unknown flag: {}", a[i]),
        }
        i += 2;
    }
    initialize(o.threads)?;
    match a[0].as_str() {
        "infer" => {
            ensure!(crop.is_none(), "--crop belongs to compare-devices");
            infer(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]), &o)?;
        }
        "compare-devices" => {
            compare_devices(
                Path::new(&a[1]),
                Path::new(&a[2]),
                crop.context("--crop Y X is required")?,
                &o,
            )?;
        }
        "inventory" => {
            let out = Path::new(&a[2]);
            std::fs::create_dir(out)?;
            let (_, report) = load_network(Path::new(&a[1]), &o, tch::Device::Cpu)?;
            write_json(&out.join("inventory.json"), &report)?;
            println!(
                "{} tensors, {} parameters; release expected {}",
                report["tensors_total"],
                report["parameter_count"],
                model::PARAMETER_COUNT
            );
        }
        _ => unreachable!(),
    }
    Ok(())
}
