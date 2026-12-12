fn main() {
    #[cfg(feature = "vulkan")]
    {
        let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        println!("cargo:rerun-if-changed=src/vulkan/matvec.comp");
        println!("cargo:rerun-if-changed=src/vulkan/runtime.cpp");
        let status = std::process::Command::new("glslc")
            .args([
                "--target-env=vulkan1.2",
                "-O",
                "src/vulkan/matvec.comp",
                "-o",
            ])
            .arg(out.join("matvec.spv"))
            .status()
            .expect("the Vulkan feature requires glslc on PATH");
        assert!(status.success(), "failed to compile matvec.comp");
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .file("src/vulkan/runtime.cpp")
            .compile("tachyon_vulkan");
        println!("cargo:rustc-link-lib=vulkan");
    }
}
