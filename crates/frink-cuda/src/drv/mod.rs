//! The vendor seam: the one module that names a GPU vendor's runtime.
//!
//! Every device type, launch, copy and raw driver call in `frink-cuda`,
//! `frink-core` and `frink-models` goes through `frink_cuda::drv`. The
//! shape is llama.cpp's: `ggml-hip` compiles `ggml-cuda`'s sources
//! through `vendors/hip.h`, which renames the CUDA runtime to HIP's, so
//! one body of kernels and host code serves both vendors and a vendor
//! is chosen per binary (#494, `docs/plans/amd.md`).
//!
//! Under `cuda`, `cuda.rs` re-exports `cudarc`'s types as they are and
//! wraps each raw `sys` call the crate makes in a named function, so no
//! caller touches `sys`. Nothing else in the workspace may name
//! `cudarc`; the test below fails if anything does.
//!
//! Under `rocm`, `hip/` gives the same names over a `dlopen`ed
//! `libamdhip64` and `libhiprtc`. One vendor per binary, as llama.cpp
//! builds one: asking for both is a compile error, not a silent choice.

#[cfg(all(feature = "cuda", feature = "rocm"))]
compile_error!(
    "frink-cuda: the `cuda` and `rocm` features are exclusive; a binary drives one GPU vendor \
     (llama.cpp builds ggml-cuda for CUDA or for HIP, never both)"
);

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
mod cuda;
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub use cuda::*;
/// The vendor this binary drives.
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub const VENDOR: crate::capability::GpuVendor = crate::capability::GpuVendor::Nvidia;

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub mod hip;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub use hip::*;
/// The vendor this binary drives.
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub const VENDOR: crate::capability::GpuVendor = crate::capability::GpuVendor::Amd;

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n == "target") {
                    continue;
                }
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs" || x == "toml") {
                out.push(p);
            }
        }
    }

    /// The lines of `text` that name `cudarc` as code: a path, a `use`,
    /// or a dependency key. Comments and prose mentions are not code.
    fn offending_lines(text: &str) -> Vec<usize> {
        text.lines()
            .enumerate()
            .filter(|(_, line)| {
                let t = line.trim_start();
                !t.starts_with("//")
                    && !t.starts_with('#')
                    && (line.contains("cudarc::")
                        || t.starts_with("use cudarc")
                        || t.starts_with("cudarc =")
                        || line.contains("dep:cudarc"))
            })
            .map(|(i, _)| i + 1)
            .collect()
    }

    /// The seam is only a seam if nothing goes round it. Before it, 37
    /// files in three crates named `cudarc` directly (raw `sys` calls in
    /// six of them), so a second vendor would have had to touch all of
    /// them. This walks every crate's sources and manifest and allows
    /// `cudarc` in this module and in `frink-cuda`'s own manifest only.
    #[test]
    fn nothing_outside_the_vendor_seam_names_cudarc() {
        let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let seam = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("drv");
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let mut files = Vec::new();
        walk(crates, &mut files);
        assert!(
            files.len() > 100,
            "found the workspace's sources: {}",
            files.len()
        );
        let mut offenders = Vec::new();
        for f in &files {
            if f.starts_with(&seam) || *f == manifest {
                continue;
            }
            let text = std::fs::read_to_string(f).unwrap();
            for line in offending_lines(&text) {
                offenders.push(format!("{}:{line}", f.display()));
            }
        }
        assert!(
            offenders.is_empty(),
            "`cudarc` named outside frink_cuda::drv (use the seam's re-exports or add a \
             wrapper there):\n{}",
            offenders.join("\n")
        );
    }

    /// The matcher sees the forms code names a crate in, and passes
    /// comments, so the walk above is not vacuous.
    #[test]
    fn the_matcher_sees_paths_uses_and_dependencies_and_skips_comments() {
        assert_eq!(
            offending_lines("let d = cudarc::driver::CudaDevice::new(0);"),
            [1]
        );
        assert_eq!(offending_lines("    use cudarc::driver::LaunchAsync;"), [1]);
        assert_eq!(offending_lines("cudarc = { version = \"=0.11.9\" }"), [1]);
        assert_eq!(offending_lines("cuda = [\"dep:cudarc\"]"), [1]);
        assert!(offending_lines("// cudarc::driver panics here").is_empty());
        assert!(offending_lines("/// what `cudarc` does").is_empty());
        assert!(offending_lines("# cudarc's pin").is_empty());
    }
}
