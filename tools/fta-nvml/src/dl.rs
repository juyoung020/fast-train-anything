//! Tiny cross-platform dynamic loader (no external crates).

use std::ffi::{c_void, CString};

pub struct Lib(*mut c_void);
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryA(name: *const i8) -> *mut c_void;
        pub fn GetProcAddress(h: *mut c_void, name: *const i8) -> *mut c_void;
    }
}
#[cfg(unix)]
mod sys {
    use std::ffi::c_void;
    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        pub fn dlopen(name: *const i8, flags: i32) -> *mut c_void;
        pub fn dlsym(h: *mut c_void, name: *const i8) -> *mut c_void;
    }
}

impl Lib {
    pub fn open(name: &str) -> Option<Lib> {
        let c = CString::new(name).ok()?;
        #[cfg(windows)]
        let h = unsafe { sys::LoadLibraryA(c.as_ptr()) };
        #[cfg(unix)]
        let h = unsafe { sys::dlopen(c.as_ptr(), 2 /* RTLD_NOW */) };
        if h.is_null() { None } else { Some(Lib(h)) }
    }
    pub fn sym(&self, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        #[cfg(windows)]
        let p = unsafe { sys::GetProcAddress(self.0, c.as_ptr()) };
        #[cfg(unix)]
        let p = unsafe { sys::dlsym(self.0, c.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }
}
