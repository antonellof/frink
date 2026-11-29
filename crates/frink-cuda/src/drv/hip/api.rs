//! The HIP runtime, opened with `dlopen` once per process: every entry
//! point the seam calls, typed as `hip/hip_runtime_api.h` (ROCm 6.4)
//! declares it.
//!
//! The enum values and the `hipDeviceProp_tR0600` offsets below were
//! read off ROCm 6.4's headers with a C program (`offsetof`, the enum
//! constants printed); `abi_tests::census_the_abi_constants_match_rocm`
//! recompiles that check against the installed headers in CI's ROCm
//! job, so a header that moved one fails there, not on a user's GPU.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use libloading::Library;

use super::DriverError;

/// `FRINK_HIP_LIB` overrides the search.
pub const LIB_ENV: &str = "FRINK_HIP_LIB";
const CANDIDATES: &[&str] = &[
    "libamdhip64.so.6",
    "libamdhip64.so.7",
    "libamdhip64.so",
    "/opt/rocm/lib/libamdhip64.so.6",
    "/opt/rocm/lib/libamdhip64.so",
    "amdhip64_6.dll",
    "amdhip64_7.dll",
];

/// `hipDeviceAttribute_t` values (ROCm 6.4).
pub mod attr {
    pub const COMPUTE_CAPABILITY_MAJOR: i32 = 23;
    pub const COMPUTE_CAPABILITY_MINOR: i32 = 61;
    pub const MULTIPROCESSOR_COUNT: i32 = 63;
    pub const MAX_SHARED_MEMORY_PER_BLOCK: i32 = 74;
    pub const SHARED_MEM_PER_BLOCK_OPTIN: i32 = 75;
    pub const WARP_SIZE: i32 = 87;
    pub const MEMORY_POOLS_SUPPORTED: i32 = 88;
}

/// `hipStreamNonBlocking`.
pub const STREAM_NON_BLOCKING: c_uint = 1;
/// `hipErrorNotSupported`, for the refusals the seam raises itself.
pub const ERROR_NOT_SUPPORTED: c_int = 801;

/// `hipDeviceProp_tR0600`, read as bytes at the offsets ROCm's own
/// header gives: the struct behind the versioned symbol
/// `hipGetDevicePropertiesR0600@@hip_6.0`, whose layout is fixed for
/// every ROCm that exports that symbol. Read by offset rather than
/// mirrored as a Rust struct because only four fields are needed and a
/// 1472-byte mirror would be four hundred lines nobody can check.
pub mod props_r0600 {
    pub const SIZE: usize = 1472;
    pub const NAME: (usize, usize) = (0, 256);
    pub const TOTAL_GLOBAL_MEM: usize = 288;
    pub const WARP_SIZE: usize = 308;
    pub const GCN_ARCH_NAME: (usize, usize) = (1160, 256);
}

/// The fields the seam reads out of a `hipDeviceProp_tR0600`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProps {
    pub name: String,
    /// `gfx1100:sramecc-:xnack-` and the like.
    pub gcn_arch: String,
    pub total_mem: u64,
    pub warp_size: i32,
}

/// [`DeviceProps`] out of the raw struct.
pub fn parse_props(raw: &[u8]) -> DeviceProps {
    use props_r0600::*;
    let cstr = |(off, len): (usize, usize)| {
        let s = &raw[off..off + len];
        let end = s.iter().position(|&b| b == 0).unwrap_or(len);
        String::from_utf8_lossy(&s[..end]).into_owned()
    };
    let word = |off: usize, n: usize| -> [u8; 8] {
        let mut w = [0u8; 8];
        w[..n].copy_from_slice(&raw[off..off + n]);
        w
    };
    DeviceProps {
        name: cstr(NAME),
        gcn_arch: cstr(GCN_ARCH_NAME),
        total_mem: u64::from_le_bytes(word(TOTAL_GLOBAL_MEM, 8)),
        warp_size: i32::from_le_bytes(word(WARP_SIZE, 4)[..4].try_into().expect("four bytes")),
    }
}

type Err = c_int;
type Ptr = *mut c_void;

/// Every HIP entry point the seam calls. The library is held for the
/// process, so each pointer stays valid as long as this value.
pub struct Api {
    _lib: Library,
    pub get_error_string: unsafe extern "C" fn(Err) -> *const c_char,
    pub init: unsafe extern "C" fn(c_uint) -> Err,
    pub get_device_count: unsafe extern "C" fn(*mut c_int) -> Err,
    pub set_device: unsafe extern "C" fn(c_int) -> Err,
    pub device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Err,
    pub get_device_properties: unsafe extern "C" fn(Ptr, c_int) -> Err,
    pub mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> Err,
    pub stream_create_with_flags: unsafe extern "C" fn(*mut Ptr, c_uint) -> Err,
    pub stream_destroy: unsafe extern "C" fn(Ptr) -> Err,
    pub stream_synchronize: unsafe extern "C" fn(Ptr) -> Err,
    pub malloc: unsafe extern "C" fn(*mut Ptr, usize) -> Err,
    pub free: unsafe extern "C" fn(Ptr) -> Err,
    pub malloc_async: unsafe extern "C" fn(*mut Ptr, usize, Ptr) -> Err,
    pub free_async: unsafe extern "C" fn(Ptr, Ptr) -> Err,
    pub host_malloc: unsafe extern "C" fn(*mut Ptr, usize, c_uint) -> Err,
    pub host_free: unsafe extern "C" fn(Ptr) -> Err,
    pub memcpy_htod_async: unsafe extern "C" fn(Ptr, Ptr, usize, Ptr) -> Err,
    pub memcpy_dtoh_async: unsafe extern "C" fn(Ptr, Ptr, usize, Ptr) -> Err,
    pub memcpy_dtod_async: unsafe extern "C" fn(Ptr, Ptr, usize, Ptr) -> Err,
    pub memset_d8_async: unsafe extern "C" fn(Ptr, u8, usize, Ptr) -> Err,
    pub module_load_data: unsafe extern "C" fn(*mut Ptr, *const c_void) -> Err,
    pub module_get_function: unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> Err,
    #[allow(clippy::type_complexity)]
    pub module_launch_kernel: unsafe extern "C" fn(
        Ptr,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Ptr,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> Err,
}

// SAFETY: the table is function pointers into a library held for the
// process; the HIP runtime is thread-safe and every call binds the
// device first.
unsafe impl Send for Api {}
// SAFETY: as above; nothing here is mutated after it is loaded.
unsafe impl Sync for Api {}

/// Opens the first library that loads: the path in `env` when it is
/// set, else each candidate in turn. The error names what was tried.
pub fn open_library(env: &str, candidates: &[&str]) -> Result<Library, String> {
    let names: Vec<String> = match std::env::var(env) {
        Ok(path) if !path.is_empty() => vec![path],
        _ => candidates.iter().map(|s| s.to_string()).collect(),
    };
    for name in &names {
        // SAFETY: loading a shared library runs its initialisers; ROCm's
        // libraries are the intended, trusted target of this call.
        if let Ok(l) = unsafe { Library::new(name) } {
            return Ok(l);
        }
    }
    Err(format!(
        "could not open {} (tried {}); install ROCm, or point {env} at it",
        candidates.first().copied().unwrap_or("the library"),
        names.join(", ")
    ))
}

fn sym<T: Copy>(lib: &Library, name: &str) -> Result<T, String> {
    let cname = format!("{name}\0");
    // SAFETY: `T` is the C signature `hip_runtime_api.h` declares for
    // `name` (the field it is stored in says which), and `lib` is held
    // by the same `Api` for as long as the pointer is.
    unsafe {
        lib.get::<T>(cname.as_bytes())
            .map(|s| *s)
            .map_err(|e| format!("libamdhip64 has no {name}: {e}"))
    }
}

impl Api {
    fn load() -> Result<Self, String> {
        let lib = open_library(LIB_ENV, CANDIDATES)?;
        Ok(Self {
            get_error_string: sym(&lib, "hipGetErrorString")?,
            init: sym(&lib, "hipInit")?,
            get_device_count: sym(&lib, "hipGetDeviceCount")?,
            set_device: sym(&lib, "hipSetDevice")?,
            device_get_attribute: sym(&lib, "hipDeviceGetAttribute")?,
            get_device_properties: sym(&lib, "hipGetDevicePropertiesR0600")?,
            mem_get_info: sym(&lib, "hipMemGetInfo")?,
            stream_create_with_flags: sym(&lib, "hipStreamCreateWithFlags")?,
            stream_destroy: sym(&lib, "hipStreamDestroy")?,
            stream_synchronize: sym(&lib, "hipStreamSynchronize")?,
            malloc: sym(&lib, "hipMalloc")?,
            free: sym(&lib, "hipFree")?,
            malloc_async: sym(&lib, "hipMallocAsync")?,
            free_async: sym(&lib, "hipFreeAsync")?,
            host_malloc: sym(&lib, "hipHostMalloc")?,
            host_free: sym(&lib, "hipHostFree")?,
            memcpy_htod_async: sym(&lib, "hipMemcpyHtoDAsync")?,
            memcpy_dtoh_async: sym(&lib, "hipMemcpyDtoHAsync")?,
            memcpy_dtod_async: sym(&lib, "hipMemcpyDtoDAsync")?,
            memset_d8_async: sym(&lib, "hipMemsetD8Async")?,
            module_load_data: sym(&lib, "hipModuleLoadData")?,
            module_get_function: sym(&lib, "hipModuleGetFunction")?,
            module_launch_kernel: sym(&lib, "hipModuleLaunchKernel")?,
            _lib: lib,
        })
    }

    /// `code` as a [`DriverError`] naming `call`, or `Ok` for success.
    pub fn check(&self, call: &'static str, code: Err) -> Result<(), DriverError> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: hipGetErrorString returns a static C string for any
        // code, known or not.
        let p = unsafe { (self.get_error_string)(code) };
        let message = if p.is_null() {
            String::new()
        } else {
            // SAFETY: non-null, NUL-terminated and static, as above.
            unsafe { std::ffi::CStr::from_ptr(p) }
                .to_string_lossy()
                .into_owned()
        };
        Err(DriverError {
            call,
            code,
            message,
        })
    }
}

/// The process's HIP runtime, opened and initialised once. A host
/// without ROCm gets the reason, every time it asks.
pub fn api() -> Result<&'static Api, DriverError> {
    static API: OnceLock<Result<Api, DriverError>> = OnceLock::new();
    let loaded = API.get_or_init(|| {
        let api = Api::load().map_err(|why| DriverError {
            call: "dlopen libamdhip64",
            code: ERROR_NOT_SUPPORTED,
            message: why,
        })?;
        // SAFETY: `hipInit(0)` takes no pointers.
        let rc = unsafe { (api.init)(0) };
        api.check("hipInit", rc)?;
        Ok(api)
    });
    loaded.as_ref().map_err(Clone::clone)
}

/// Whether the runtime opened and initialised: the device probe asks
/// this first, so a host without ROCm is a quiet `None`.
///
/// It goes through [`api`], never a second open that is dropped: ROCm's
/// libraries carry LLVM, and a `dlclose` then `dlopen` of one runs
/// LLVM's option registration twice in one process and aborts it
/// (`CommandLine Error: Option 'disassemble' registered more than
/// once`, CI's ROCm job). So each library is opened once and held.
pub fn library_opens() -> bool {
    api().is_ok()
}

/// Device `ordinal`'s properties.
pub fn device_props(ordinal: usize) -> Result<DeviceProps, DriverError> {
    let api = api()?;
    // u64 words so the buffer is 8-byte aligned, as the struct is.
    let mut buf = vec![0u64; props_r0600::SIZE / 8];
    // SAFETY: `buf` is `SIZE` bytes, the size of the struct this
    // versioned symbol writes.
    let rc = unsafe { (api.get_device_properties)(buf.as_mut_ptr().cast(), ordinal as c_int) };
    api.check("hipGetDevicePropertiesR0600", rc)?;
    // SAFETY: reinterpreting initialised u64 words as bytes.
    let raw = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), props_r0600::SIZE) };
    Ok(parse_props(raw))
}

/// Every device the runtime sees, in its order (`HIP_VISIBLE_DEVICES`
/// is the runtime's to apply, as it is llama.cpp's).
pub fn devices() -> Result<Vec<DeviceProps>, DriverError> {
    let api = api()?;
    let mut n: c_int = 0;
    // SAFETY: `n` is a valid out-pointer.
    api.check("hipGetDeviceCount", unsafe {
        (api.get_device_count)(&mut n)
    })?;
    (0..n.max(0) as usize).map(device_props).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The four offsets sit inside the struct and do not overlap, and a
    /// synthetic struct written at them reads back field for field.
    #[test]
    fn the_props_offsets_read_what_they_name() {
        use props_r0600::*;
        let mut raw = vec![0u8; SIZE];
        raw[NAME.0..NAME.0 + 13].copy_from_slice(b"AMD Radeon X\0");
        raw[GCN_ARCH_NAME.0..GCN_ARCH_NAME.0 + 23].copy_from_slice(b"gfx1100:sramecc-:xnack-");
        raw[TOTAL_GLOBAL_MEM..TOTAL_GLOBAL_MEM + 8].copy_from_slice(&(24u64 << 30).to_le_bytes());
        raw[WARP_SIZE..WARP_SIZE + 4].copy_from_slice(&32i32.to_le_bytes());
        let d = parse_props(&raw);
        assert_eq!(d.name, "AMD Radeon X");
        assert_eq!(d.gcn_arch, "gfx1100:sramecc-:xnack-");
        assert_eq!((d.total_mem, d.warp_size), (24 << 30, 32));
        assert!(GCN_ARCH_NAME.0 + GCN_ARCH_NAME.1 <= SIZE && NAME.1 <= TOTAL_GLOBAL_MEM);
    }

    /// The constants above against the installed ROCm headers: a C
    /// program built from this file's own values `static_assert`s each
    /// one, so the two cannot drift. Needs ROCm's headers and a C
    /// compiler, no GPU (CI's ROCm job).
    #[test]
    #[ignore = "needs ROCm's headers (hip-dev) and cc; no GPU. Run: cargo test -p frink-cuda --features rocm -- --ignored census"]
    fn census_the_abi_constants_match_rocm() {
        let include =
            std::env::var("FRINK_ROCM_INCLUDE").unwrap_or_else(|_| "/opt/rocm/include".into());
        let src = abi_check_source();
        let dir = std::env::temp_dir().join(format!("frink-hip-abi-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("abi.c");
        std::fs::write(&file, &src).unwrap();
        let out = std::process::Command::new("cc")
            .args(["-fsyntax-only", "-std=c11", "-I", &include])
            .arg(&file)
            .output()
            .expect("cc");
        assert!(
            out.status.success(),
            "the HIP ABI constants disagree with {include}:\n{}\n{src}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// The C check [`census_the_abi_constants_match_rocm`] compiles.
    fn abi_check_source() -> String {
        use props_r0600::*;
        let mut s = String::from(
            "#define __HIP_PLATFORM_AMD__ 1\n#include <hip/hip_runtime_api.h>\n#include <stddef.h>\n",
        );
        let mut eq = |c: String, v: String| {
            s.push_str(&format!("_Static_assert(({c}) == ({v}), \"{c}\");\n"));
        };
        for (c, v) in [
            (
                "hipDeviceAttributeComputeCapabilityMajor",
                attr::COMPUTE_CAPABILITY_MAJOR,
            ),
            (
                "hipDeviceAttributeComputeCapabilityMinor",
                attr::COMPUTE_CAPABILITY_MINOR,
            ),
            (
                "hipDeviceAttributeMultiprocessorCount",
                attr::MULTIPROCESSOR_COUNT,
            ),
            (
                "hipDeviceAttributeMaxSharedMemoryPerBlock",
                attr::MAX_SHARED_MEMORY_PER_BLOCK,
            ),
            (
                "hipDeviceAttributeSharedMemPerBlockOptin",
                attr::SHARED_MEM_PER_BLOCK_OPTIN,
            ),
            ("hipDeviceAttributeWarpSize", attr::WARP_SIZE),
            (
                "hipDeviceAttributeMemoryPoolsSupported",
                attr::MEMORY_POOLS_SUPPORTED,
            ),
            ("hipErrorNotSupported", ERROR_NOT_SUPPORTED),
            ("hipStreamNonBlocking", STREAM_NON_BLOCKING as i32),
        ] {
            eq(c.to_string(), v.to_string());
        }
        for (field, off) in [
            ("name", NAME.0),
            ("totalGlobalMem", TOTAL_GLOBAL_MEM),
            ("warpSize", WARP_SIZE),
            ("gcnArchName", GCN_ARCH_NAME.0),
        ] {
            eq(
                format!("offsetof(hipDeviceProp_tR0600, {field})"),
                off.to_string(),
            );
        }
        eq("sizeof(hipDeviceProp_tR0600)".into(), SIZE.to_string());
        eq(
            "sizeof(((hipDeviceProp_tR0600*)0)->gcnArchName)".into(),
            GCN_ARCH_NAME.1.to_string(),
        );
        s
    }

    /// The generated check names every constant, so a constant added
    /// above without a line here is visible in review.
    #[test]
    fn the_abi_check_asserts_every_constant() {
        let s = abi_check_source();
        assert_eq!(s.matches("_Static_assert").count(), 15, "{s}");
        assert!(s.contains("(hipDeviceAttributeComputeCapabilityMajor) == (23)"));
    }
}
