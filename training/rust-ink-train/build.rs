fn main() {
    let sdk = std::env::var("LIBTORCH").expect("Set explicit native LibTorch 2.11 SDK");
    let sdk = std::path::Path::new(&sdk);
    assert!(sdk.is_absolute());
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}/lib", sdk.display());
    // A CUDA build of LibTorch registers its backend from libtorch_cuda; the linker drops a
    // library nothing names, so name it.
    if sdk.join("lib/libtorch_cuda.so").exists() {
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed,-ltorch_cuda,-lc10_cuda,--as-needed");
    }
}
