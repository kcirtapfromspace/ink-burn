# ink-train

The trainer of the Studio ink model: device and precision probes, the holdout evaluation,
training, the preparation of the Reader rows and a bank of surface masks. How to build it,
test it and run it is in [../README.md](../README.md); what it was measured to do is in
[../../docs/results.md](../../docs/results.md).

It links the LibTorch 2.11 SDK named by `LIBTORCH` and uses the sibling crate
`../rust-ink-studio` for the checkpoint reader and the reference model.
