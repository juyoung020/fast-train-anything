//! Shared types: errors, `bf16`, dtypes, `Pod`, device slices `Dev<T>`, the raw CUDA runtime FFI
//! (C wrappers in `kernels/foundation.cu`). (Task A1)
use std::fmt;

/// Error with a one-line message that says what to do next (R8).
#[derive(Clone, PartialEq)]
pub struct Error(pub String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<String> for Error {
    fn from(s: String) -> Self {
        Error(s)
    }
}
impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Error(s.to_string())
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string())
    }
}
pub type Res<T> = Result<T, Error>;

/// `Err(Error(format!(..)))`
#[macro_export]
macro_rules! fta_bail {
    ($($t:tt)*) => { return Err($crate::types::Error(format!($($t)*))) };
}

/// bfloat16 stored as raw bits; conversions round-to-nearest-even exactly like `__float2bfloat16_rn`.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct bf16(pub u16);
impl bf16 {
    pub fn from_f32(x: f32) -> bf16 {
        let b = x.to_bits();
        if x.is_nan() {
            return bf16(((b >> 16) as u16) | 0x40);
        }
        let r = 0x7FFF + ((b >> 16) & 1);
        bf16((b.wrapping_add(r) >> 16) as u16)
    }
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}
/// Round an f32 through bf16 (CPU references use this to mirror the device's bf16 operands).
pub fn rbf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
impl fmt::Debug for bf16 {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}bf16", self.to_f32())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F64,
    F32,
    BF16,
    F16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}
impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 | DType::U64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::BF16 | DType::F16 | DType::I16 | DType::U16 => 2,
            DType::U8 | DType::I8 | DType::Bool => 1,
        }
    }
    /// safetensors dtype string
    pub fn st_name(self) -> &'static str {
        match self {
            DType::F64 => "F64",
            DType::F32 => "F32",
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            DType::I64 => "I64",
            DType::I32 => "I32",
            DType::I16 => "I16",
            DType::I8 => "I8",
            DType::U64 => "U64",
            DType::U32 => "U32",
            DType::U16 => "U16",
            DType::U8 => "U8",
            DType::Bool => "BOOL",
        }
    }
    pub fn from_st(s: &str) -> Option<DType> {
        Some(match s {
            "F64" => DType::F64,
            "F32" => DType::F32,
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "I64" => DType::I64,
            "I32" => DType::I32,
            "I16" => DType::I16,
            "I8" => DType::I8,
            "U64" => DType::U64,
            "U32" => DType::U32,
            "U16" => DType::U16,
            "U8" => DType::U8,
            "BOOL" => DType::Bool,
            _ => return None,
        })
    }
    pub fn is_float(self) -> bool {
        matches!(self, DType::F64 | DType::F32 | DType::BF16 | DType::F16)
    }
}

/// Plain-old-data element types that may live in the arena.
///
/// # Safety
/// Implementors must be valid for every bit pattern and have no padding.
pub unsafe trait Pod: Copy + Default + Send + Sync + 'static {
    const DTYPE: DType;
}
unsafe impl Pod for f32 {
    const DTYPE: DType = DType::F32;
}
unsafe impl Pod for f64 {
    const DTYPE: DType = DType::F64;
}
unsafe impl Pod for bf16 {
    const DTYPE: DType = DType::BF16;
}
unsafe impl Pod for i32 {
    const DTYPE: DType = DType::I32;
}
unsafe impl Pod for u32 {
    const DTYPE: DType = DType::U32;
}
unsafe impl Pod for i64 {
    const DTYPE: DType = DType::I64;
}
unsafe impl Pod for u64 {
    const DTYPE: DType = DType::I64;
}
unsafe impl Pod for u8 {
    const DTYPE: DType = DType::U8;
}

/// Byte view of a Pod slice.
pub fn as_bytes<T: Pod>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
pub fn as_bytes_mut<T: Pod>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
/// Pod vector from little-endian bytes (length must divide).
pub fn from_bytes<T: Pod>(b: &[u8]) -> Vec<T> {
    let n = b.len() / std::mem::size_of::<T>();
    let mut v = vec![T::default(); n];
    as_bytes_mut(&mut v).copy_from_slice(&b[..n * std::mem::size_of::<T>()]);
    v
}

/// A typed view of device memory (or host memory in CPU mode): pointer + element count. `Copy`, so
/// it can be captured into launch closures; validity is tied to the arena that produced it.
#[derive(Debug)]
pub struct Dev<T> {
    pub ptr: u64,
    pub len: usize,
    _p: std::marker::PhantomData<T>,
}
impl<T> Clone for Dev<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Dev<T> {}
unsafe impl<T> Send for Dev<T> {}
unsafe impl<T> Sync for Dev<T> {}
impl<T: Pod> Dev<T> {
    /// # Safety
    /// `ptr` must point to `len` valid elements for as long as the view is used.
    pub unsafe fn from_raw(ptr: u64, len: usize) -> Self {
        Dev { ptr, len, _p: std::marker::PhantomData }
    }
    pub fn null() -> Self {
        Dev { ptr: 0, len: 0, _p: std::marker::PhantomData }
    }
    pub fn is_null(&self) -> bool {
        self.ptr == 0
    }
    pub fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
    /// Sub-view `[start, start+len)` of the same memory (zero-copy, hierarchical-state-views).
    pub fn slice(&self, start: usize, len: usize) -> Dev<T> {
        assert!(start + len <= self.len, "Dev::slice {start}+{len} > {}", self.len);
        Dev { ptr: self.ptr + (start * std::mem::size_of::<T>()) as u64, len, _p: std::marker::PhantomData }
    }
    /// Reinterpret as another Pod type (length in bytes must divide).
    pub fn cast<U: Pod>(&self) -> Dev<U> {
        let b = self.bytes();
        assert_eq!(b % std::mem::size_of::<U>(), 0);
        Dev { ptr: self.ptr, len: b / std::mem::size_of::<U>(), _p: std::marker::PhantomData }
    }
    pub fn raw(&self) -> *mut std::ffi::c_void {
        self.ptr as *mut std::ffi::c_void
    }
    /// Host slice (CPU mode only: the arena is host memory).
    ///
    /// # Safety
    /// Only valid in CPU mode; caller must avoid aliasing mutable views.
    pub unsafe fn host<'a>(self) -> &'a [T] {
        if self.len == 0 {
            return &[];
        }
        std::slice::from_raw_parts(self.ptr as *const T, self.len)
    }
    /// # Safety
    /// See [`Dev::host`].
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn host_mut<'a>(self) -> &'a mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len)
    }
}

/// Raw CUDA runtime wrappers (kernels/foundation.cu). Only present in CUDA builds.
#[cfg(fta_cuda)]
pub mod sys {
    use std::ffi::{c_char, c_int, c_void};
    #[repr(C)]
    pub struct DeviceInfoC {
        pub name: [c_char; 256],
        pub cc_major: c_int,
        pub cc_minor: c_int,
        pub sm_count: c_int,
        pub max_threads_per_sm: c_int,
        pub smem_per_block_optin: c_int,
        pub smem_per_sm: c_int,
        pub l2_bytes: c_int,
        pub regs_per_sm: c_int,
        pub total_mem: u64,
    }
    extern "C" {
        pub fn fta_err_str(e: c_int) -> *const c_char;
        pub fn fta_device_count(n: *mut c_int) -> c_int;
        pub fn fta_set_device(d: c_int) -> c_int;
        pub fn fta_device_sync() -> c_int;
        pub fn fta_device_info(d: c_int, out: *mut DeviceInfoC) -> c_int;
        pub fn fta_mem_info(free_b: *mut usize, total_b: *mut usize) -> c_int;
        pub fn fta_malloc(p: *mut *mut c_void, n: usize) -> c_int;
        pub fn fta_free(p: *mut c_void) -> c_int;
        pub fn fta_host_alloc(p: *mut *mut c_void, n: usize) -> c_int;
        pub fn fta_host_free(p: *mut c_void) -> c_int;
        pub fn fta_memcpy_async(d: *mut c_void, s: *const c_void, n: usize, kind: c_int, st: *mut c_void) -> c_int;
        pub fn fta_memset_async(d: *mut c_void, v: c_int, n: usize, st: *mut c_void) -> c_int;
        pub fn fta_stream_create(s: *mut *mut c_void) -> c_int;
        pub fn fta_stream_destroy(s: *mut c_void) -> c_int;
        pub fn fta_stream_sync(s: *mut c_void) -> c_int;
        pub fn fta_event_create(e: *mut *mut c_void, timing: c_int) -> c_int;
        pub fn fta_event_destroy(e: *mut c_void) -> c_int;
        pub fn fta_event_record(e: *mut c_void, s: *mut c_void) -> c_int;
        pub fn fta_stream_wait_event(s: *mut c_void, e: *mut c_void) -> c_int;
        pub fn fta_event_sync(e: *mut c_void) -> c_int;
        pub fn fta_event_query(e: *mut c_void) -> c_int;
        pub fn fta_event_elapsed(ms: *mut f32, a: *mut c_void, b: *mut c_void) -> c_int;
        pub fn fta_capture_begin(s: *mut c_void) -> c_int;
        pub fn fta_capture_end(s: *mut c_void, exec: *mut *mut c_void, nodes: *mut usize) -> c_int;
        pub fn fta_capture_abort(s: *mut c_void) -> c_int;
        pub fn fta_stream_capturing(s: *mut c_void, on: *mut c_int) -> c_int;
        pub fn fta_graph_launch(exec: *mut c_void, s: *mut c_void) -> c_int;
        pub fn fta_graph_destroy(exec: *mut c_void) -> c_int;
        pub fn fta_nvtx_push(name: *const c_char);
        pub fn fta_nvtx_pop();
        pub fn fta_nvtx_mark(name: *const c_char);
        pub fn fta_fill_u32(p: *mut c_void, v: u32, n: usize, s: *mut c_void) -> c_int;
        pub fn fta_count_ne(p: *const c_void, v: u8, n: usize, bad: *mut u64, s: *mut c_void) -> c_int;
        pub fn fta_step_advance(ctl: *mut c_void, s: *mut c_void) -> c_int;
    }
}

/// Turn a CUDA error code into an [`Error`] naming the call.
#[cfg(fta_cuda)]
pub fn ck(code: i32, what: &str) -> Res<()> {
    if code == 0 {
        return Ok(());
    }
    let s = unsafe { std::ffi::CStr::from_ptr(sys::fta_err_str(code)) }.to_string_lossy().to_string();
    Err(Error(format!("{what}: CUDA error {code} ({s})")))
}

/// Device control block shared with kernels (`FtaStepCtl` in common.cuh).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct StepCtl {
    pub step: u64,
    pub nonfinite: u32,
    pub skipped: u32,
}
unsafe impl Pod for StepCtl {
    const DTYPE: DType = DType::U8;
}
