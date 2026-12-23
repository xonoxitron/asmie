use std::env;
use std::path::{Path, PathBuf};

fn find_lib_dir(manifest_dir: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("ASMIE_LIB_DIR") {
        if !explicit.is_empty() {
            return Some(PathBuf::from(explicit));
        }
    }
    let repo_root = manifest_dir.parent().and_then(|p| p.parent())?;
    let candidates = [
        repo_root.join("build").join("native"),
        repo_root.join("build").join("release"),
        repo_root.join("build").join("portable"),
    ];
    candidates.into_iter().find(|dir| {
        dir.join("libasmie.a").exists()
            || dir.join("libasmie.so").exists()
            || dir.join("libasmie.dylib").exists()
            || dir.join("asmie.lib").exists()
            || dir.join("libasmie.dll.a").exists()
    })
}

fn main() {
    println!("cargo:rerun-if-env-changed=ASMIE_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ASMIE_LINK_DYNAMIC");

    let manifest_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set by Cargo"),
    );

    if let Some(lib_dir) = find_lib_dir(&manifest_dir) {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        for fname in ["libasmie.a", "libasmie.so", "libasmie.dylib", "asmie.lib"] {
            let p = lib_dir.join(fname);
            if p.exists() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }

        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        let prefer_dynamic = env::var("ASMIE_LINK_DYNAMIC")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let has_static = lib_dir.join("libasmie.a").exists() || lib_dir.join("asmie.lib").exists();
        let has_shared = lib_dir.join("libasmie.so").exists()
            || lib_dir.join("libasmie.dylib").exists()
            || lib_dir.join("libasmie.dll.a").exists();

        if (!prefer_dynamic && has_static) || !has_shared {
            println!("cargo:rustc-link-lib=static=asmie");
            if target_os == "linux" {
                println!("cargo:rustc-link-lib=m");
                println!("cargo:rustc-link-lib=pthread");
            } else if target_os == "macos" || target_os == "freebsd" {
                println!("cargo:rustc-link-lib=m");
            }
        } else {
            println!("cargo:rustc-link-lib=dylib=asmie");
            if target_os == "linux" || target_os == "macos" || target_os == "freebsd" {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
            }
        }
    } else {
        // Allow external linker flags (e.g. RUSTFLAGS="-L ...") or system-installed libasmie.
        println!("cargo:rustc-link-lib=asmie");
    }
}
