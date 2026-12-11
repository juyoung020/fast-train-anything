//! Frame categories (python / interpreter / cuda-api / native) and wait-reason attribution.

use crate::symbols::FrameTable;
use fta_prof_model as model;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    /// A recovered Python frame.
    Python,
    /// Native frame inside the CPython interpreter (python3xx.dll / libpython).
    Interpreter,
    /// CUDA driver/runtime/library API (nvcuda, cudart, cublas, cudnn, …).
    CudaApi,
    /// OS plumbing (ntdll, kernel32, libc …) — transparent for categorisation.
    System,
    Native,
}

impl Category {
    pub fn as_str(self) -> &'static str {
        match self {
            Category::Python => "python",
            Category::Interpreter => "interpreter",
            Category::CudaApi => "cuda-api",
            Category::System => "system",
            Category::Native => "native",
        }
    }
}

fn lower_base(module: &str) -> String {
    module.rsplit(['/', '\\']).next().unwrap_or(module).to_ascii_lowercase()
}

pub fn is_interpreter_module(module: &str) -> bool {
    let m = lower_base(module);
    (m.starts_with("python3") && (m.ends_with(".dll") || m.len() <= 10)) || m.starts_with("libpython3") || m == "python" || m == "python.exe" || m == "pythonw.exe"
        || m.starts_with("python3.") // linux exe "python3.12"
}

pub fn is_cuda_module(module: &str) -> bool {
    let m = lower_base(module);
    ["nvcuda", "libcuda", "cudart", "libcudart", "cublas", "libcublas", "cudnn", "libcudnn", "nccl", "libnccl", "cufft", "cusparse", "curand", "cusolver", "nvrtc", "torch_cuda", "libtorch_cuda", "c10_cuda", "libc10_cuda", "cupti"]
        .iter().any(|p| m.starts_with(p))
}

pub fn is_system_module(module: &str) -> bool {
    let m = lower_base(module);
    ["ntdll", "kernel32", "kernelbase", "ucrtbase", "vcruntime", "msvcp", "win32u", "libc.so", "libc-", "libpthread", "ld-linux", "[vdso]", "[kernel", "libstdc++", "libgcc"]
        .iter().any(|p| m.starts_with(p))
}

pub fn frame_category(module: &str, func: &str, lang: model::Lang) -> Category {
    if lang == model::Lang::Python { return Category::Python; }
    if is_cuda_module(module) || func.starts_with("cu") && is_cuda_api_name(func) { return Category::CudaApi; }
    if is_interpreter_module(module) { return Category::Interpreter; }
    if is_system_module(module) { return Category::System; }
    Category::Native
}

fn is_cuda_api_name(f: &str) -> bool {
    f.starts_with("cuda") || f.starts_with("cuStream") || f.starts_with("cuCtx") || f.starts_with("cuEvent") || f.starts_with("cuMem") || f.starts_with("cuLaunch")
}

/// Category of a running sample: the first non-system frame from the leaf decides.
pub fn sample_category(frames_leaf_first: &[u32], t: &FrameTable) -> Category {
    for &id in frames_leaf_first {
        match t.info(id).cat {
            Category::System => continue,
            c => return c,
        }
    }
    if frames_leaf_first.is_empty() { Category::Native } else { Category::System }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitReason {
    GpuSync = 1,
    Lock = 2,
    Gil = 3,
    Io = 4,
    Sleep = 5,
    Sync = 6,
    PageFault = 7,
    Queue = 8,
    Suspended = 9,
    Other = 10,
}

impl WaitReason {
    pub fn as_str(self) -> &'static str {
        match self {
            WaitReason::GpuSync => "gpu-sync",
            WaitReason::Lock => "lock",
            WaitReason::Gil => "gil",
            WaitReason::Io => "io",
            WaitReason::Sleep => "sleep",
            WaitReason::Sync => "sync",
            WaitReason::PageFault => "page-fault",
            WaitReason::Queue => "queue",
            WaitReason::Suspended => "suspended",
            WaitReason::Other => "other",
        }
    }
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => WaitReason::GpuSync,
            2 => WaitReason::Lock,
            3 => WaitReason::Gil,
            4 => WaitReason::Io,
            5 => WaitReason::Sleep,
            6 => WaitReason::Sync,
            7 => WaitReason::PageFault,
            8 => WaitReason::Queue,
            9 => WaitReason::Suspended,
            _ => WaitReason::Other,
        }
    }
}

const GPU_SYNC: &[&str] = &[
    "cuStreamSynchronize", "cuCtxSynchronize", "cuEventSynchronize", "cuStreamWaitEvent", "cuMemcpyDtoH", "cuMemcpy2D", "cuMemcpy",
    "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy", "cudaStreamWaitEvent",
    "synchronize", "py:item (", "py:cpu (", "py:tolist (",
];
const GIL: &[&str] = &["take_gil", "PyEval_RestoreThread", "PyEval_AcquireThread", "_PyEval_AcquireLock", "PyGILState_Ensure"];
const LOCK: &[&str] = &[
    "lock_contended", "RtlAcquireSRWLock", "RtlEnterCriticalSection", "RtlpWaitOnCriticalSection", "RtlpWaitOnAddress", "AcquireSRWLock",
    "EnterCriticalSection", "pthread_mutex_lock", "__lll_lock_wait", "futex_lock", "Mutex", "mutex", "PyThread_acquire_lock", "parking_lot",
    "py:acquire (", "py:__enter__ (threading",
];
const IO: &[&str] = &[
    "NtReadFile", "NtWriteFile", "NtDeviceIoControlFile", "ReadFile", "WriteFile", "NtFlushBuffersFile", "recv", "WSARecv", "send", "select",
    "NtWaitForWorkViaWorkerFactory_io", "read", "pread", "write", "poll", "epoll_wait", "NtCreateFile", "NtQueryDirectoryFile", "py:readinto (", "py:read (",
];
const SLEEP: &[&str] = &["::sleep", "pysleep", "NtDelayExecution", "SleepEx", "Sleep", "nanosleep", "clock_nanosleep", "usleep", "py:sleep ("];

fn any_match(labels: &[&str], pats: &[&str], whole_func: bool) -> bool {
    labels.iter().any(|l| {
        let func = l.split_once('!').map(|x| x.1).unwrap_or(l);
        pats.iter().any(|p| if whole_func && !p.starts_with("py:") && !p.contains("::") { func == *p || func.starts_with(&format!("{p}<")) } else { l.contains(p) })
    })
}

/// OS-level hint about why a thread is blocked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OsWait {
    Unknown = 0,
    Sleep,
    PageIn,
    Suspended,
    Queue,
    /// generic object wait (event / mutex / futex)
    Object,
    Io,
}

impl OsWait {
    pub fn to_u8(self) -> u8 { self as u8 }
    pub fn from_u8(v: u8) -> Self {
        match v { 1 => OsWait::Sleep, 2 => OsWait::PageIn, 3 => OsWait::Suspended, 4 => OsWait::Queue, 5 => OsWait::Object, 6 => OsWait::Io, _ => OsWait::Unknown }
    }
}

/// Attribute a wait: stack evidence first (gpu-sync > gil > lock > io > sleep), then OS hint.
pub fn classify_wait(os: OsWait, frames_leaf_first: &[u32], t: &FrameTable) -> WaitReason {
    // only look at the top ~24 frames (closest to the block point) for lock/io/sleep, whole stack for gpu-sync
    let labels: Vec<&str> = frames_leaf_first.iter().map(|&i| t.label_ref(i)).collect();
    if any_match(&labels, GPU_SYNC, false) { return WaitReason::GpuSync; }
    let top = &labels[..labels.len().min(24)];
    if any_match(top, GIL, false) { return WaitReason::Gil; }
    if any_match(top, LOCK, false) { return WaitReason::Lock; }
    if os == OsWait::Sleep || any_match(top, SLEEP, true) { return WaitReason::Sleep; }
    if any_match(top, IO, true) { return WaitReason::Io; }
    match os {
        OsWait::PageIn => WaitReason::PageFault,
        OsWait::Suspended => WaitReason::Suspended,
        OsWait::Queue => WaitReason::Queue,
        OsWait::Io => WaitReason::Io,
        OsWait::Object => WaitReason::Sync,
        _ => if labels.is_empty() { WaitReason::Other } else { WaitReason::Sync },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols::FrameInfo;
    fn table(names: &[(&str, &str)]) -> (FrameTable, Vec<u32>) {
        let mut t = FrameTable::new();
        let ids = names.iter().enumerate().map(|(i, (m, f))| t.native_id(i as u64, |_| FrameInfo::new(m.to_string(), f.to_string(), None, None, model::Lang::Native))).collect();
        (t, ids)
    }
    #[test]
    fn gpu_sync_beats_everything() {
        let (t, ids) = table(&[("ntdll.dll", "NtWaitForSingleObject"), ("nvcuda64.dll", "cuStreamSynchronize"), ("app.exe", "main")]);
        assert_eq!(classify_wait(OsWait::Object, &ids, &t), WaitReason::GpuSync);
    }
    #[test]
    fn rust_mutex_is_lock() {
        let (t, ids) = table(&[("ntdll.dll", "NtWaitForAlertByThreadId"), ("app.exe", "std::sys::sync::mutex::futex::Mutex::lock_contended"), ("app.exe", "main")]);
        assert_eq!(classify_wait(OsWait::Object, &ids, &t), WaitReason::Lock);
    }
    #[test]
    fn sleep_and_categories() {
        let (t, ids) = table(&[("ntdll.dll", "NtDelayExecution"), ("KERNELBASE.dll", "SleepEx"), ("app.exe", "main")]);
        assert_eq!(classify_wait(OsWait::Unknown, &ids, &t), WaitReason::Sleep);
        assert_eq!(sample_category(&ids, &t), Category::Native);
        let (t, ids) = table(&[("ntdll.dll", "x"), ("python314.dll", "_PyEval_EvalFrameDefault")]);
        assert_eq!(sample_category(&ids, &t), Category::Interpreter);
        let (t, ids) = table(&[("cudart64_13.dll", "cudaLaunchKernel")]);
        assert_eq!(sample_category(&ids, &t), Category::CudaApi);
    }
}
