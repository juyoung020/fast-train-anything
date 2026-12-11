//! The few CUDA runtime calls the L1 slot tests need (cudart is linked by fta-core).
//! Not used on the training path: the runner allocates through the fta-core arena.
#[cfg(fta_cuda)]
mod ffi {
    use std::ffi::{c_char, c_void};
    extern "C" {
        pub fn cudaMalloc(p: *mut *mut c_void, n: usize) -> i32;
        pub fn cudaFree(p: *mut c_void) -> i32;
        pub fn cudaMemcpy(d: *mut c_void, s: *const c_void, n: usize, kind: i32) -> i32;
        pub fn cudaDeviceSynchronize() -> i32;
        pub fn cudaGetLastError() -> i32;
        pub fn cudaGetErrorString(e: i32) -> *const c_char;
        pub fn cudaGetDeviceCount(n: *mut i32) -> i32;
    }
}

#[cfg(fta_cuda)]
pub fn err_str(e: i32) -> String {
    unsafe { std::ffi::CStr::from_ptr(ffi::cudaGetErrorString(e)).to_string_lossy().into_owned() }
}
#[cfg(not(fta_cuda))]
pub fn err_str(e: i32) -> String {
    format!("cuda error {e}")
}

fn ck(e: i32, what: &str) -> Result<(), String> {
    if e == 0 {
        Ok(())
    } else {
        Err(format!("{what}: {} ({e})", err_str(e)))
    }
}

/// One device allocation, freed on drop.
pub struct DevMem {
    pub ptr: *mut u8,
    pub len: usize,
}

impl DevMem {
    pub fn new(len: usize) -> Result<DevMem, String> {
        #[cfg(fta_cuda)]
        unsafe {
            let mut n = 0;
            ck(ffi::cudaGetDeviceCount(&mut n), "cudaGetDeviceCount")?;
            if n == 0 {
                return Err("no CUDA device".into());
            }
            let mut p = std::ptr::null_mut();
            ck(ffi::cudaMalloc(&mut p, len.max(1)), "cudaMalloc")?;
            return Ok(DevMem { ptr: p as *mut u8, len });
        }
        #[allow(unreachable_code)]
        {
            let _ = (len, ck as fn(i32, &str) -> Result<(), String>);
            Err("built without CUDA (no toolkit or FTA_NO_CUDA=1): slots are CUDA kernels".into())
        }
    }
    pub fn upload(&self, off: usize, data: &[u8]) -> Result<(), String> {
        assert!(off + data.len() <= self.len);
        #[cfg(fta_cuda)]
        unsafe {
            return ck(ffi::cudaMemcpy(self.ptr.add(off) as _, data.as_ptr() as _, data.len(), 1), "cudaMemcpy H2D");
        }
        #[allow(unreachable_code)]
        Err("no CUDA".into())
    }
    pub fn download(&self, off: usize, n: usize) -> Result<Vec<u8>, String> {
        assert!(off + n <= self.len);
        let mut v = vec![0u8; n];
        #[cfg(fta_cuda)]
        unsafe {
            ck(ffi::cudaMemcpy(v.as_mut_ptr() as _, self.ptr.add(off) as _, n, 2), "cudaMemcpy D2H")?;
        }
        Ok(v)
    }
}

impl Drop for DevMem {
    fn drop(&mut self) {
        #[cfg(fta_cuda)]
        unsafe {
            ffi::cudaFree(self.ptr as _);
        }
    }
}

/// Wait for the device and surface any launch or kernel error.
pub fn sync() -> Result<(), String> {
    #[cfg(fta_cuda)]
    unsafe {
        ck(ffi::cudaDeviceSynchronize(), "kernel")?;
        return ck(ffi::cudaGetLastError(), "launch");
    }
    #[allow(unreachable_code)]
    Ok(())
}
