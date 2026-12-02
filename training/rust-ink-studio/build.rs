fn main() {
    let sdk = std::env::var("LIBTORCH").expect("Set explicit native LibTorch 2.11 SDK");
    assert!(std::path::Path::new(&sdk).is_absolute());
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{sdk}/lib");
}
