//! The example `small_net` as a test: the small model on the CPU backend and on the GPU
//! backend this build carries, in float32, split and half, by a plan the library's search
//! writes for its layers. It fails if a bound of the example does not hold.
//!
//! It has no test harness (`harness = false`): the search starts this very program again
//! with `layers-eval` as its first argument, which a harness would not hand on. Whatever
//! else stands on the command line is the test runner's (`--nocapture`, `--test-threads`)
//! and is left alone: the test runs with the example's defaults.
#[path = "../examples/small_net.rs"]
mod small_net;

fn main() -> anyhow::Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.first().is_some_and(|a| a == "layers-eval") {
        return small_net::run_from(&arguments);
    }
    println!("running the example small_net as a test");
    small_net::run_from(&[])?;
    println!("test small_net ... ok");
    Ok(())
}
