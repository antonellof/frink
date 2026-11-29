//! `hiprtc`: compiling a `frink-cuda` translation unit to an AMD code
//! object, through ROCm's runtime compiler opened with `dlopen`.

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::OnceLock;

use libloading::Library;

use crate::rocm::prelude::hip_translation_unit;

type Program = *mut c_void;
type CreateFn = unsafe extern "C" fn(
    *mut Program,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type CompileFn = unsafe extern "C" fn(Program, c_int, *const *const c_char) -> c_int;
type SizeFn = unsafe extern "C" fn(Program, *mut usize) -> c_int;
type BytesFn = unsafe extern "C" fn(Program, *mut c_char) -> c_int;
type DestroyFn = unsafe extern "C" fn(*mut Program) -> c_int;

/// `FRINK_HIPRTC_LIB` overrides the search.
pub const LIB_ENV: &str = "FRINK_HIPRTC_LIB";
const CANDIDATES: &[&str] = &[
    "libhiprtc.so.6",
    "libhiprtc.so.7",
    "libhiprtc.so",
    "/opt/rocm/lib/libhiprtc.so.6",
    "/opt/rocm/lib/libhiprtc.so",
    "hiprtc0605.dll",
    "hiprtc0604.dll",
    "hiprtc0603.dll",
];

/// ROCm's runtime compiler: the library and its seven entry points.
pub struct Hiprtc {
    _lib: Library,
    create: CreateFn,
    compile: CompileFn,
    log_size: SizeFn,
    log: BytesFn,
    code_size: SizeFn,
    code: BytesFn,
    destroy: DestroyFn,
}

// SAFETY: function pointers into a library held as long as they are;
// a hiprtc program is created and destroyed inside one call.
unsafe impl Send for Hiprtc {}
// SAFETY: as above; nothing is mutated after loading.
unsafe impl Sync for Hiprtc {}

fn sym<T: Copy>(lib: &Library, name: &str) -> Result<T, String> {
    let cname = format!("{name}\0");
    // SAFETY: `T` is the C signature ROCm's `hip/hiprtc.h` declares for
    // `name`; the symbol lives as long as `lib`, which the same
    // `Hiprtc` holds.
    unsafe {
        lib.get::<T>(cname.as_bytes())
            .map(|s| *s)
            .map_err(|e| format!("libhiprtc has no {name}: {e}"))
    }
}

impl Hiprtc {
    /// Opens `libhiprtc` (`FRINK_HIPRTC_LIB` overrides the search).
    /// Private: the library is opened once, by [`Self::shared`], and
    /// held, because closing and reopening a ROCm library aborts the
    /// process (see `api::library_opens`).
    fn open() -> Result<Self, String> {
        let lib = super::api::open_library(LIB_ENV, CANDIDATES)?;
        Ok(Self {
            create: sym(&lib, "hiprtcCreateProgram")?,
            compile: sym(&lib, "hiprtcCompileProgram")?,
            log_size: sym(&lib, "hiprtcGetProgramLogSize")?,
            log: sym(&lib, "hiprtcGetProgramLog")?,
            code_size: sym(&lib, "hiprtcGetCodeSize")?,
            code: sym(&lib, "hiprtcGetCode")?,
            destroy: sym(&lib, "hiprtcDestroyProgram")?,
            _lib: lib,
        })
    }

    /// The process's compiler, opened once.
    pub fn shared() -> Result<&'static Self, String> {
        static RTC: OnceLock<Result<Hiprtc, String>> = OnceLock::new();
        RTC.get_or_init(Self::open).as_ref().map_err(Clone::clone)
    }

    /// Compiles `src` (a `frink-cuda` translation unit, without the
    /// prelude) for `gfx` and returns the code object `hipModuleLoadData`
    /// takes. The error carries hiprtc's log.
    pub fn compile(&self, name: &str, src: &str, gfx: &str) -> Result<Vec<u8>, String> {
        let tu = CString::new(hip_translation_unit(src)).expect("kernel text has no NUL");
        let file = CString::new(format!("{}.cu", name.replace(' ', "_"))).expect("no NUL");
        let opts: Vec<CString> = [format!("--offload-arch={gfx}"), "-O3".to_string()]
            .into_iter()
            .map(|o| CString::new(o).expect("no NUL"))
            .collect();
        let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();

        let mut prog: Program = std::ptr::null_mut();
        // SAFETY: every pointer is a live, NUL-terminated C string owned
        // above; zero headers means the two header arrays are not read.
        let rc = unsafe {
            (self.create)(
                &mut prog,
                tu.as_ptr(),
                file.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "{name} for {gfx}: hiprtcCreateProgram returned {rc}"
            ));
        }
        // SAFETY: `prog` was created above; `opt_ptrs` holds
        // `opt_ptrs.len()` live C strings.
        let rc = unsafe { (self.compile)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr()) };
        let result = if rc == 0 {
            let mut n = 0usize;
            // SAFETY: `prog` compiled successfully; `buf` is sized to the
            // length hiprtc reports before it writes that many bytes.
            unsafe {
                (self.code_size)(prog, &mut n);
                let mut buf = vec![0u8; n];
                (self.code)(prog, buf.as_mut_ptr() as *mut c_char);
                Ok(buf)
            }
        } else {
            let mut n = 0usize;
            // SAFETY: as above, for the compile log.
            let text = unsafe {
                (self.log_size)(prog, &mut n);
                let mut buf = vec![0u8; n.max(1)];
                (self.log)(prog, buf.as_mut_ptr() as *mut c_char);
                String::from_utf8_lossy(&buf)
                    .trim_end_matches('\0')
                    .to_string()
            };
            Err(format!("hiprtc could not compile {name} for {gfx}: {text}"))
        };
        // SAFETY: `prog` is destroyed exactly once, after its last use.
        unsafe { (self.destroy)(&mut prog) };
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::census::{kernels, Kernel};

    /// The kernels `frink-cuda` compiles only with a GPU vendor
    /// (attention, prefill, elementwise), which `rocm` is.
    fn feature_gated() -> Vec<Kernel> {
        let k = |name: &str, src: &str| Kernel::new(name, src);
        use crate::prefill::kernels as p;
        vec![
            k("gqa_decode", crate::attn::GQA_DECODE_KERNEL_SRC),
            k("silu_mul", crate::gpu::SILU_MUL_KERNEL_SRC),
            k("swiglu_oai", crate::gpu::SWIGLU_OAI_SRC),
            k(
                "fused_add_rmsnorm",
                crate::gpu::FUSED_ADD_RMSNORM_KERNEL_SRC,
            ),
            k("prefill rmsnorm_rows", p::RMSNORM_ROWS_KERNEL_SRC),
            k("prefill add_bias_rows", p::ADD_BIAS_ROWS_KERNEL_SRC),
            k("prefill add_rows", p::ADD_ROWS_KERNEL_SRC),
            k("prefill rope_rows", p::ROPE_ROWS_KERNEL_SRC),
            k("prefill kv_append", p::KV_APPEND_KERNEL_SRC),
            k("prefill causal_gqa", p::CAUSAL_GQA_PREFILL_KERNEL_SRC),
            k("prefill add_bias_tab_rows", p::ADD_BIAS_TAB_ROWS_KERNEL_SRC),
            k("prefill moe_topk", p::MOE_TOPK_KERNEL_SRC),
            k("prefill gather_ptrs", p::GATHER_PTRS_KERNEL_SRC),
            k("prefill moe_group", p::MOE_GROUP_KERNEL_SRC),
        ]
    }

    /// **The R1 gate.** Every `frink-cuda` kernel frink would run on an
    /// AMD GPU compiles under ROCm's `hiprtc` for every served target.
    /// Needs `libhiprtc` and no GPU: CI runs it in a ROCm container.
    /// Reports every failure, not the first, so one run is the list.
    #[test]
    #[ignore = "needs libhiprtc (ROCm); no GPU. Run: cargo test -p frink-cuda --features rocm -- --ignored census"]
    fn census_every_kernel_compiles_for_every_served_target() {
        let rtc = Hiprtc::shared().expect("libhiprtc");
        let mut all = kernels();
        all.extend(feature_gated());
        let mut failures = Vec::new();
        let mut compiled = 0usize;
        for arch in crate::rocm::targets::served() {
            for k in &all {
                match rtc.compile(&k.name, &k.source, arch.gfx) {
                    Ok(code) => {
                        assert!(
                            !code.is_empty(),
                            "{} for {}: empty code object",
                            k.name,
                            arch.gfx
                        );
                        compiled += 1;
                    }
                    Err(e) => failures.push(e),
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {} compiles failed:\n{}",
            failures.len(),
            compiled + failures.len(),
            failures.join("\n\n")
        );
        eprintln!("census: {compiled} kernels compiled across the served targets");
    }

    /// The prelude is load-bearing: a `_sync` shuffle compiles with it
    /// and not without it, so a refactor that dropped it fails here.
    #[test]
    #[ignore = "needs libhiprtc (ROCm); no GPU. Run: cargo test -p frink-cuda --features rocm -- --ignored census"]
    fn census_the_prelude_is_what_makes_a_sync_shuffle_compile() {
        let rtc = Hiprtc::shared().expect("libhiprtc");
        let src = r#"extern "C" __global__ void k(float* v) {
            float x = v[threadIdx.x];
            x += __shfl_down_sync(0xffffffff, x, 1);
            v[threadIdx.x] = x;
        }"#;
        assert!(rtc.compile("with_prelude", src, "gfx1100").is_ok());
        let err = rtc
            .compile_without_prelude("no_prelude", src, "gfx1100")
            .unwrap_err();
        assert!(err.contains("__shfl_down_sync"), "{err}");
    }

    impl Hiprtc {
        /// Test-only: compile without [`crate::rocm::prelude::HIP_PRELUDE`].
        fn compile_without_prelude(
            &self,
            name: &str,
            src: &str,
            gfx: &str,
        ) -> Result<Vec<u8>, String> {
            // The prelude is `#define`s only, so undefining them after it
            // is the same translation unit as compiling without it.
            let undo = "#undef __shfl_sync\n#undef __shfl_up_sync\n#undef __shfl_down_sync\n#undef __shfl_xor_sync\n";
            self.compile(name, &format!("{undo}{src}"), gfx)
        }
    }
}
