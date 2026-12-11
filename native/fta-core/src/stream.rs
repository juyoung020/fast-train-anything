//! Context (CUDA or CPU), named streams, events. (Task A1)
//!
//! `Ctx::new(Device::Auto)` picks `cuda:0` when the build has CUDA and a GPU is present, else the
//! CPU context in which every part runs its `*_cpu` path on host memory. `FTA_DEVICE=cpu|cuda:N`
//! overrides via [`Device::from_env`]. Streams are non-blocking; events are blocking-sync (a host
//! wait sleeps instead of spinning) and timing-free unless asked. Cross-stream reads wait on an
//! event (`Stream::wait`), never on the host.
use crate::guard::{self, Kind};
use crate::types::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cpu,
    Cuda(i32),
}
impl Device {
    /// `FTA_DEVICE=cpu|cuda|cuda:N`, default Auto.
    pub fn from_env() -> Device {
        match std::env::var("FTA_DEVICE").unwrap_or_default().trim() {
            "cpu" => Device::Cpu,
            "cuda" => Device::Cuda(0),
            s if s.starts_with("cuda:") => Device::Cuda(s[5..].parse().unwrap_or(0)),
            _ => Device::Auto,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DeviceInfo {
    pub name: String,
    pub cc: (i32, i32),
    pub sm_count: i32,
    pub max_threads_per_sm: i32,
    pub smem_per_block_optin: i32,
    pub smem_per_sm: i32,
    pub l2_bytes: i32,
    pub total_mem: u64,
}

pub struct Ctx {
    pub device: Device,
    pub info: DeviceInfo,
}

impl Ctx {
    pub fn new(device: Device) -> Res<Ctx> {
        let device = match device {
            Device::Auto => {
                if Self::gpu_count() > 0 {
                    Device::Cuda(0)
                } else {
                    Device::Cpu
                }
            }
            d => d,
        };
        match device {
            Device::Cpu => Ok(Ctx { device, info: DeviceInfo { name: "cpu".into(), ..Default::default() } }),
            Device::Cuda(i) => Self::new_cuda(i),
            Device::Auto => unreachable!(),
        }
    }

    /// GPUs visible to this build (0 in a CPU-only build).
    pub fn gpu_count() -> i32 {
        #[cfg(fta_cuda)]
        {
            let mut n = 0;
            if unsafe { sys::fta_device_count(&mut n) } != 0 {
                return 0;
            }
            n
        }
        #[cfg(not(fta_cuda))]
        0
    }

    #[cfg(fta_cuda)]
    fn new_cuda(i: i32) -> Res<Ctx> {
        unsafe {
            ck(sys::fta_set_device(i), "cudaSetDevice")?;
            let mut d: sys::DeviceInfoC = std::mem::zeroed();
            ck(sys::fta_device_info(i, &mut d), "cudaGetDeviceProperties")?;
            let name = std::ffi::CStr::from_ptr(d.name.as_ptr()).to_string_lossy().to_string();
            Ok(Ctx {
                device: Device::Cuda(i),
                info: DeviceInfo {
                    name,
                    cc: (d.cc_major, d.cc_minor),
                    sm_count: d.sm_count,
                    max_threads_per_sm: d.max_threads_per_sm,
                    smem_per_block_optin: d.smem_per_block_optin,
                    smem_per_sm: d.smem_per_sm,
                    l2_bytes: d.l2_bytes,
                    total_mem: d.total_mem,
                },
            })
        }
    }
    #[cfg(not(fta_cuda))]
    fn new_cuda(_i: i32) -> Res<Ctx> {
        Err("FTA_DEVICE=cuda but fta-core was built without CUDA (no toolkit or FTA_NO_CUDA=1)".into())
    }

    pub fn is_cpu(&self) -> bool {
        self.device == Device::Cpu
    }
    pub fn is_cuda(&self) -> bool {
        !self.is_cpu()
    }
    /// "cpu" or "cuda:N <name>"
    pub fn describe(&self) -> String {
        match self.device {
            Device::Cuda(i) => format!("cuda:{i} {} sm_{}{}", self.info.name, self.info.cc.0, self.info.cc.1),
            _ => "cpu".into(),
        }
    }

    /// A new named stream (non-blocking w.r.t. the legacy default stream).
    pub fn stream(&self, name: &str) -> Res<Stream> {
        let mut raw = std::ptr::null_mut();
        #[cfg(fta_cuda)]
        if self.is_cuda() {
            ck(unsafe { sys::fta_stream_create(&mut raw) }, "cudaStreamCreate")?;
        }
        Ok(Stream { raw, cpu: self.is_cpu(), name: name.to_string(), borrowed: false })
    }

    /// Free and total device memory in bytes (CPU: 0, 0).
    pub fn mem_info(&self) -> Res<(usize, usize)> {
        #[cfg(fta_cuda)]
        if self.is_cuda() {
            let (mut f, mut t) = (0usize, 0usize);
            ck(unsafe { sys::fta_mem_info(&mut f, &mut t) }, "cudaMemGetInfo")?;
            return Ok((f, t));
        }
        Ok((0, 0))
    }

    /// Async H2D copy of `src` into `dst` (pageable source: CUDA stages it, so this is setup-time API).
    #[track_caller]
    pub fn upload<T: Pod>(&self, s: &Stream, dst: Dev<T>, src: &[T]) -> Res<()> {
        if src.len() > dst.len {
            crate::fta_bail!("upload: {} elements into a view of {}", src.len(), dst.len);
        }
        guard::note(Kind::H2d);
        if self.is_cpu() {
            unsafe { dst.host_mut()[..src.len()].copy_from_slice(src) };
            return Ok(());
        }
        #[cfg(fta_cuda)]
        ck(unsafe { sys::fta_memcpy_async(dst.raw(), src.as_ptr() as *const _, std::mem::size_of_val(src), 1, s.raw) }, "upload")?;
        let _ = s;
        Ok(())
    }

    /// Blocking D2H copy (trapped inside a step scope).
    #[track_caller]
    pub fn download<T: Pod>(&self, s: &Stream, src: Dev<T>) -> Res<Vec<T>> {
        guard::note(Kind::D2h);
        let mut out = vec![T::default(); src.len];
        if self.is_cpu() {
            out.copy_from_slice(unsafe { src.host() });
            return Ok(out);
        }
        #[cfg(fta_cuda)]
        unsafe {
            ck(sys::fta_memcpy_async(out.as_mut_ptr() as *mut _, src.raw() as *const _, src.bytes(), 2, s.raw), "download")?;
            ck(sys::fta_stream_sync(s.raw), "download sync")?;
        }
        let _ = s;
        Ok(out)
    }

    /// Device-to-device async copy (capturable).
    pub fn copy<T: Pod>(&self, s: &Stream, dst: Dev<T>, src: Dev<T>) -> Res<()> {
        assert!(src.len <= dst.len, "copy: src {} > dst {}", src.len, dst.len);
        if self.is_cpu() {
            unsafe { std::ptr::copy(src.ptr as *const T, dst.ptr as *mut T, src.len) };
            return Ok(());
        }
        #[cfg(fta_cuda)]
        ck(unsafe { sys::fta_memcpy_async(dst.raw(), src.raw() as *const _, src.bytes(), 3, s.raw) }, "copy d2d")?;
        let _ = s;
        Ok(())
    }

    /// Fill bytes (capturable).
    pub fn memset<T: Pod>(&self, s: &Stream, dst: Dev<T>, byte: u8) -> Res<()> {
        if self.is_cpu() {
            unsafe { std::ptr::write_bytes(dst.ptr as *mut u8, byte, dst.bytes()) };
            return Ok(());
        }
        #[cfg(fta_cuda)]
        ck(unsafe { sys::fta_memset_async(dst.raw(), byte as i32, dst.bytes(), s.raw) }, "memset")?;
        let _ = s;
        Ok(())
    }

    /// Fill 32-bit words with `v` (capturable; used for NaN sentinels).
    pub fn fill_u32<T: Pod>(&self, s: &Stream, dst: Dev<T>, v: u32) -> Res<()> {
        let w = dst.bytes() / 4;
        if self.is_cpu() {
            let p = unsafe { std::slice::from_raw_parts_mut(dst.ptr as *mut u32, w) };
            p.fill(v);
            return Ok(());
        }
        #[cfg(fta_cuda)]
        ck(unsafe { sys::fta_fill_u32(dst.raw(), v, w, s.raw) }, "fill_u32")?;
        let _ = s;
        Ok(())
    }

    /// Whole-device sync (setup/teardown only; trapped inside a step).
    #[track_caller]
    pub fn sync(&self) -> Res<()> {
        guard::note(Kind::Sync);
        #[cfg(fta_cuda)]
        if self.is_cuda() {
            ck(unsafe { sys::fta_device_sync() }, "cudaDeviceSynchronize")?;
        }
        Ok(())
    }
}

pub struct Stream {
    pub(crate) raw: *mut std::ffi::c_void,
    cpu: bool,
    pub name: String,
    borrowed: bool,
}
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Non-owning view of a stream handle (slot launch wrappers receive the raw `cudaStream_t`;
    /// this lets them call fta-core parts on it). Never destroys the handle.
    ///
    /// # Safety
    /// `raw` must be a live stream (or null = legacy default) for the view's lifetime.
    pub unsafe fn borrow_raw(raw: *mut std::ffi::c_void) -> Stream {
        Stream { raw, cpu: false, name: "borrowed".into(), borrowed: true }
    }
    pub fn raw(&self) -> *mut std::ffi::c_void {
        self.raw
    }
    pub fn is_cpu(&self) -> bool {
        self.cpu
    }
    /// Record a new event on this stream.
    pub fn record(&self) -> Res<Event> {
        let e = Event::new(false, self.cpu)?;
        self.record_into(&e)?;
        Ok(e)
    }
    /// Re-record an existing event (no allocation; capturable).
    pub fn record_into(&self, e: &Event) -> Res<()> {
        #[cfg(fta_cuda)]
        if !self.cpu {
            ck(unsafe { sys::fta_event_record(e.raw, self.raw) }, "cudaEventRecord")?;
        }
        let _ = e;
        Ok(())
    }
    /// Make this stream wait for `e` on the device (no host wait).
    pub fn wait(&self, e: &Event) -> Res<()> {
        #[cfg(fta_cuda)]
        if !self.cpu {
            ck(unsafe { sys::fta_stream_wait_event(self.raw, e.raw) }, "cudaStreamWaitEvent")?;
        }
        let _ = e;
        Ok(())
    }
    /// Host waits for all work on this stream (trapped inside a step scope).
    #[track_caller]
    pub fn sync(&self) -> Res<()> {
        guard::note(Kind::Sync);
        #[cfg(fta_cuda)]
        if !self.cpu {
            ck(unsafe { sys::fta_stream_sync(self.raw) }, &format!("sync stream {}", self.name))?;
        }
        Ok(())
    }
    pub fn capturing(&self) -> bool {
        #[cfg(fta_cuda)]
        if !self.cpu {
            let mut on = 0;
            unsafe { sys::fta_stream_capturing(self.raw, &mut on) };
            return on != 0;
        }
        false
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        #[cfg(fta_cuda)]
        if !self.raw.is_null() && !self.borrowed {
            unsafe { sys::fta_stream_destroy(self.raw) };
        }
    }
}

pub struct Event {
    pub(crate) raw: *mut std::ffi::c_void,
}
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
impl Event {
    /// `timing` = usable with [`Event::elapsed_ms`].
    pub fn new(timing: bool, cpu: bool) -> Res<Event> {
        let mut raw = std::ptr::null_mut();
        #[cfg(fta_cuda)]
        if !cpu {
            ck(unsafe { sys::fta_event_create(&mut raw, timing as i32) }, "cudaEventCreate")?;
        }
        let _ = (timing, cpu);
        Ok(Event { raw })
    }
    /// Host waits for the event (blocking-sync: sleeps; trapped inside a step scope).
    #[track_caller]
    pub fn sync(&self) -> Res<()> {
        guard::note(Kind::Sync);
        #[cfg(fta_cuda)]
        if !self.raw.is_null() {
            ck(unsafe { sys::fta_event_sync(self.raw) }, "cudaEventSynchronize")?;
        }
        Ok(())
    }
    /// Non-blocking completion check.
    pub fn done(&self) -> bool {
        #[cfg(fta_cuda)]
        if !self.raw.is_null() {
            return unsafe { sys::fta_event_query(self.raw) } == 0;
        }
        true
    }
    pub fn elapsed_ms(&self, later: &Event) -> Res<f32> {
        let mut ms = 0.0;
        #[cfg(fta_cuda)]
        if !self.raw.is_null() {
            ck(unsafe { sys::fta_event_elapsed(&mut ms, self.raw, later.raw) }, "cudaEventElapsedTime")?;
        }
        let _ = later;
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        #[cfg(fta_cuda)]
        if !self.raw.is_null() {
            unsafe { sys::fta_event_destroy(self.raw) };
        }
    }
}

/// NVTX range push/pop (no-op on CPU builds).
pub fn nvtx_push(name: &str) {
    #[cfg(fta_cuda)]
    {
        let c = std::ffi::CString::new(name).unwrap_or_default();
        unsafe { sys::fta_nvtx_push(c.as_ptr()) };
    }
    let _ = name;
}
pub fn nvtx_pop() {
    #[cfg(fta_cuda)]
    unsafe {
        sys::fta_nvtx_pop()
    };
}

/// Pinned (page-locked) host buffer, allocated once (async_io staging, checkpoints). CPU mode:
/// ordinary host memory.
pub struct Pinned {
    ptr: *mut u8,
    len: usize,
    cuda: bool,
}
unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}
impl Pinned {
    #[track_caller]
    pub fn new(ctx: &Ctx, bytes: usize) -> Res<Pinned> {
        guard::note(Kind::Alloc);
        let bytes = bytes.max(1);
        #[cfg(fta_cuda)]
        if ctx.is_cuda() {
            let mut p = std::ptr::null_mut();
            ck(unsafe { sys::fta_host_alloc(&mut p, bytes) }, &format!("cudaHostAlloc {bytes} B"))?;
            return Ok(Pinned { ptr: p as *mut u8, len: bytes, cuda: true });
        }
        let _ = ctx;
        let v = vec![0u8; bytes].into_boxed_slice();
        Ok(Pinned { ptr: Box::into_raw(v) as *mut u8, len: bytes, cuda: false })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn as_mut_slice(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    /// Async D2H of `src` into this buffer at byte offset `at` (sanctioned in-step path).
    pub fn d2h_async<T: Pod>(&self, s: &Stream, at: usize, src: Dev<T>) -> Res<()> {
        assert!(at + src.bytes() <= self.len, "pinned d2h overflow");
        guard::note(Kind::D2hAsync);
        if !self.cuda {
            unsafe { std::ptr::copy_nonoverlapping(src.ptr as *const u8, self.ptr.add(at), src.bytes()) };
            return Ok(());
        }
        #[cfg(fta_cuda)]
        ck(unsafe { sys::fta_memcpy_async(self.ptr.add(at) as *mut _, src.raw() as *const _, src.bytes(), 2, s.raw) }, "pinned d2h")?;
        let _ = s;
        Ok(())
    }
    /// Async H2D from this buffer.
    pub fn h2d_async<T: Pod>(&self, s: &Stream, at: usize, dst: Dev<T>) -> Res<()> {
        assert!(at + dst.bytes() <= self.len, "pinned h2d overflow");
        guard::note(Kind::H2d);
        if !self.cuda {
            unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(at), dst.ptr as *mut u8, dst.bytes()) };
            return Ok(());
        }
        #[cfg(fta_cuda)]
        ck(unsafe { sys::fta_memcpy_async(dst.raw(), self.ptr.add(at) as *const _, dst.bytes(), 1, s.raw) }, "pinned h2d")?;
        let _ = s;
        Ok(())
    }
}
impl Drop for Pinned {
    fn drop(&mut self) {
        if self.cuda {
            #[cfg(fta_cuda)]
            unsafe {
                sys::fta_host_free(self.ptr as *mut _)
            };
        } else {
            unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr, self.len))) };
        }
    }
}
