//! A kernel launch: the grid, the function, and the tuple of
//! arguments (cudarc's `LaunchConfig`, `CudaFunction`, `LaunchAsync`).

use std::ffi::c_void;
use std::sync::Arc;

use super::api::api;
use super::slice::DeviceRepr;
use super::{CudaDevice, DriverError};

/// Grid, block and dynamic shared memory of one launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}

/// One kernel entry point of a loaded module.
#[derive(Clone)]
pub struct CudaFunction {
    pub(super) func: *mut c_void,
    pub(super) device: Arc<CudaDevice>,
}

// SAFETY: a function handle is immutable and usable from any thread
// once its device is bound, which every launch does.
unsafe impl Send for CudaFunction {}
// SAFETY: as above.
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    /// # Safety
    /// `params` are the kernel's arguments in order, each pointing at
    /// a live value of the parameter's type, and `cfg` stays inside
    /// what the kernel's indexing assumes.
    unsafe fn launch_impl(
        &self,
        cfg: LaunchConfig,
        params: &mut [*mut c_void],
    ) -> Result<(), DriverError> {
        self.device.bind_to_thread()?;
        let api = api()?;
        let (g, b) = (cfg.grid_dim, cfg.block_dim);
        // SAFETY: the caller's contract; the stream is the device's own.
        api.check("hipModuleLaunchKernel", unsafe {
            (api.module_launch_kernel)(
                self.func,
                g.0,
                g.1,
                g.2,
                b.0,
                b.1,
                b.2,
                cfg.shared_mem_bytes,
                self.device.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}

/// Launches a function with a tuple of arguments (cudarc's
/// `LaunchAsync`).
///
/// # Safety
/// Implemented only for [`CudaFunction`] over tuples of [`DeviceRepr`].
pub unsafe trait LaunchAsync<Params> {
    /// # Safety
    /// `params` are the kernel's arguments, in number, type and order,
    /// and `cfg` stays inside what the kernel's indexing assumes; a
    /// buffer a kernel writes must outlive the launch on the stream.
    unsafe fn launch(self, cfg: LaunchConfig, params: Params) -> Result<(), DriverError>;
}

macro_rules! impl_launch {
    ([$($V:ident),*], [$($i:tt),*]) => {
        // SAFETY: each argument is a `DeviceRepr`, passed by address.
        unsafe impl<$($V: DeviceRepr),*> LaunchAsync<($($V,)*)> for CudaFunction {
            unsafe fn launch(self, cfg: LaunchConfig, args: ($($V,)*)) -> Result<(), DriverError> {
                let params = &mut [$(args.$i.as_kernel_param(),)*];
                // SAFETY: the caller's contract; `args` outlives the call.
                unsafe { self.launch_impl(cfg, params) }
            }
        }
    };
}
impl_launch!([A], [0]);
impl_launch!([A, B], [0, 1]);
impl_launch!([A, B, C], [0, 1, 2]);
impl_launch!([A, B, C, D], [0, 1, 2, 3]);
impl_launch!([A, B, C, D, E], [0, 1, 2, 3, 4]);
impl_launch!([A, B, C, D, E, F], [0, 1, 2, 3, 4, 5]);
impl_launch!([A, B, C, D, E, F, G], [0, 1, 2, 3, 4, 5, 6]);
impl_launch!([A, B, C, D, E, F, G, H], [0, 1, 2, 3, 4, 5, 6, 7]);
impl_launch!([A, B, C, D, E, F, G, H, I], [0, 1, 2, 3, 4, 5, 6, 7, 8]);
impl_launch!(
    [A, B, C, D, E, F, G, H, I, J],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
);
impl_launch!(
    [A, B, C, D, E, F, G, H, I, J, K],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
);
impl_launch!(
    [A, B, C, D, E, F, G, H, I, J, K, L],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
);
