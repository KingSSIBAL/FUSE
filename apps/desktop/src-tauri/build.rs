fn main() {
    println!("cargo:rerun-if-changed=windows-app-manifest.xml");
    println!("cargo:rerun-if-changed=icons/icon.ico");
    println!("cargo:rerun-if-changed=icons/icon.png");
    println!("cargo:rerun-if-changed=../dist");
    if std::env::var_os("FUSE_ALLOW_STUB_DIST").is_some()
        && std::env::var("PROFILE").as_deref() != Ok("release")
    {
        let dist_dir = std::path::Path::new("../dist");
        if !dist_dir.exists() {
            // ponytail: compile-only stub for cargo-mutants scratch dir when gitignore=true skips ../dist.
            let _ = std::fs::create_dir_all(dist_dir);
            let _ = std::fs::write(
                dist_dir.join("index.html"),
                "<!doctype html><title>FUSE</title>\n",
            );
        }
    }
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut attrs = tauri_build::Attributes::new();
    #[cfg(windows)]
    {
        let Ok(xml) = std::fs::read_to_string("windows-app-manifest.xml") else {
            panic!("Missing or unreadable windows-app-manifest.xml");
        };
        attrs = attrs.windows_attributes(tauri_build::WindowsAttributes::new().app_manifest(xml));
    }
    if let Err(e) = tauri_build::try_build(attrs) {
        panic!("error running tauri-build: {e}");
    }
    #[cfg(windows)]
    if let Ok(out_dir) = std::env::var("OUT_DIR") {
        let resource_lib = std::path::Path::new(&out_dir).join("resource.lib");
        if resource_lib.is_file() {
            println!("cargo:rustc-link-arg-tests={}", resource_lib.display());
        }
    }
}
