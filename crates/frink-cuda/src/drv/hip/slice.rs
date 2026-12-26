//! Device memory: owned slices, borrowed views, and the traits the
//! shared code reads their length and address through (cudarc's
//! `CudaSlice`, `CudaView`, `DeviceSlice`, `DevicePtr`, `DeviceRepr`).

use std::ffi::c_void;
use std::ops::{Bound, RangeBounds};
use std::pin::Pin;
use std::sync::Arc;

use super::api::api;
use super::{ptr, CudaDevice, RawDevicePtr};

/// Owned device memory for `len` values of `T`, freed on its device's
/// stream when dropped.
pub struct CudaSlice<T> {
    pub(super) ptr: RawDevicePtr,
    pub(super) len: usize,
    pub(super) device: Arc<CudaDevice>,
    pub(super) host_buf: Option<Pin<Vec<T>>>,
}

// SAFETY: the allocation is owned by this value alone.
unsafe impl<T: Send> Send for CudaSlice<T> {}
// SAFETY: `&self` hands out only the address and the length.
unsafe impl<T: Sync> Sync for CudaSlice<T> {}

impl<T> Drop for CudaSlice<T> {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            let _ = self.device.bind_to_thread();
            // SAFETY: this value's allocation, freed once, on the stream
            // every use of it was enqueued on.
            let _ = unsafe {
                if self.device.is_async {
                    (api.free_async)(ptr(self.ptr), self.device.stream)
                } else {
                    (api.free)(ptr(self.ptr))
                }
            };
        }
    }
}

impl<T> CudaSlice<T> {
    /// The device this memory lives on.
    pub fn device(&self) -> Arc<CudaDevice> {
        self.device.clone()
    }
}

impl<T: DeviceRepr> Clone for CudaSlice<T> {
    /// A device-side copy into a new allocation, as cudarc's.
    fn clone(&self) -> Self {
        // SAFETY: filled by the copy below before anything reads it.
        let mut dst = unsafe { self.device.alloc(self.len) }.expect("hipMalloc for a clone");
        self.device
            .dtod_copy(self, &mut dst)
            .expect("hipMemcpyDtoDAsync for a clone");
        dst
    }
}

pub(super) fn bounds(range: impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s + 1,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&e) => e + 1,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    assert!(
        start <= end && end <= len,
        "device slice {start}..{end} out of range for {len} values"
    );
    (start, end)
}

/// A borrowed range of a [`CudaSlice`].
pub struct CudaView<'a, T> {
    pub(super) ptr: RawDevicePtr,
    pub(super) len: usize,
    pub(super) _marker: std::marker::PhantomData<&'a T>,
}

/// A mutably borrowed range of a [`CudaSlice`].
pub struct CudaViewMut<'a, T> {
    ptr: RawDevicePtr,
    len: usize,
    _marker: std::marker::PhantomData<&'a mut T>,
}

fn offset<T>(base: RawDevicePtr, start: usize) -> RawDevicePtr {
    base + (start * std::mem::size_of::<T>()) as u64
}

impl<T> CudaSlice<T> {
    /// Values `range` of this buffer. Panics when out of range.
    pub fn slice(&self, range: impl RangeBounds<usize>) -> CudaView<'_, T> {
        let (s, e) = bounds(range, self.len);
        CudaView {
            ptr: offset::<T>(self.ptr, s),
            len: e - s,
            _marker: std::marker::PhantomData,
        }
    }

    /// Values `range` of this buffer, mutably. Panics when out of range.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> CudaViewMut<'_, T> {
        let (s, e) = bounds(range, self.len);
        CudaViewMut {
            ptr: offset::<T>(self.ptr, s),
            len: e - s,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<'a, T> CudaView<'a, T> {
    /// Values `range` of this view. Panics when out of range.
    pub fn slice(&self, range: impl RangeBounds<usize>) -> CudaView<'a, T> {
        let (s, e) = bounds(range, self.len);
        CudaView {
            ptr: offset::<T>(self.ptr, s),
            len: e - s,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<T> CudaViewMut<'_, T> {
    /// Values `range` of this view. Panics when out of range.
    pub fn slice(&self, range: impl RangeBounds<usize>) -> CudaView<'_, T> {
        let (s, e) = bounds(range, self.len);
        CudaView {
            ptr: offset::<T>(self.ptr, s),
            len: e - s,
            _marker: std::marker::PhantomData,
        }
    }

    /// Values `range` of this view, mutably. Panics when out of range.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> CudaViewMut<'_, T> {
        let (s, e) = bounds(range, self.len);
        CudaViewMut {
            ptr: offset::<T>(self.ptr, s),
            len: e - s,
            _marker: std::marker::PhantomData,
        }
    }
}

/// A device range's length (cudarc's `DeviceSlice`).
pub trait DeviceSlice<T> {
    fn len(&self) -> usize;
    fn num_bytes(&self) -> usize {
        self.len() * std::mem::size_of::<T>()
    }
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A device range's address (cudarc's `DevicePtr`).
pub trait DevicePtr<T>: DeviceSlice<T> {
    fn device_ptr(&self) -> &RawDevicePtr;
}

/// A device range's address, for writing (cudarc's `DevicePtrMut`).
pub trait DevicePtrMut<T>: DeviceSlice<T> {
    fn device_ptr_mut(&mut self) -> &mut RawDevicePtr;
}

macro_rules! device_range {
    ($ty:ident $(, $lt:lifetime)?) => {
        impl<$($lt,)? T> DeviceSlice<T> for $ty<$($lt,)? T> {
            fn len(&self) -> usize {
                self.len
            }
        }
        impl<$($lt,)? T> DevicePtr<T> for $ty<$($lt,)? T> {
            fn device_ptr(&self) -> &RawDevicePtr {
                &self.ptr
            }
        }
    };
}
device_range!(CudaSlice);
device_range!(CudaView, 'a);
device_range!(CudaViewMut, 'a);

impl<T> DevicePtrMut<T> for CudaSlice<T> {
    fn device_ptr_mut(&mut self) -> &mut RawDevicePtr {
        &mut self.ptr
    }
}

impl<T> DevicePtrMut<T> for CudaViewMut<'_, T> {
    fn device_ptr_mut(&mut self) -> &mut RawDevicePtr {
        &mut self.ptr
    }
}

/// A value a kernel takes as an argument, by the address of its bytes.
///
/// # Safety
/// The implementor's bytes are exactly what the kernel's parameter
/// expects: a plain scalar, or (for the device ranges) the 64-bit
/// device address.
pub unsafe trait DeviceRepr {
    fn as_kernel_param(&self) -> *mut c_void {
        self as *const Self as *mut c_void
    }
}

/// A type whose all-zero bytes are a valid value.
///
/// # Safety
/// Every bit pattern of zeros must be a valid `Self`.
pub unsafe trait ValidAsZeroBits {}

macro_rules! scalars {
    ($($t:ty),*) => {$(
        // SAFETY: a plain scalar, passed by value as its bytes.
        unsafe impl DeviceRepr for $t {}
        // SAFETY: zero is a valid value of every primitive number.
        unsafe impl ValidAsZeroBits for $t {}
    )*};
}
scalars!(bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64);

// SAFETY: for all four impls, the parameter is the range's 64-bit device
// address, which is what a `T*` kernel parameter is on AMD's 64-bit
// targets.
unsafe impl<T: DeviceRepr> DeviceRepr for &CudaSlice<T> {
    fn as_kernel_param(&self) -> *mut c_void {
        (&self.ptr) as *const RawDevicePtr as *mut c_void
    }
}
// SAFETY: as above.
unsafe impl<T: DeviceRepr> DeviceRepr for &mut CudaSlice<T> {
    fn as_kernel_param(&self) -> *mut c_void {
        (&self.ptr) as *const RawDevicePtr as *mut c_void
    }
}
// SAFETY: as above.
unsafe impl<T: DeviceRepr> DeviceRepr for &CudaView<'_, T> {
    fn as_kernel_param(&self) -> *mut c_void {
        (&self.ptr) as *const RawDevicePtr as *mut c_void
    }
}
// SAFETY: as above.
unsafe impl<T: DeviceRepr> DeviceRepr for &mut CudaViewMut<'_, T> {
    fn as_kernel_param(&self) -> *mut c_void {
        (&self.ptr) as *const RawDevicePtr as *mut c_void
    }
}
