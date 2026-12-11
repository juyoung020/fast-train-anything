//! fta-nvml — NVML device telemetry, loaded at runtime (nvml.dll / libnvidia-ml.so.1).
//!
//! All calls are read-only queries; nothing here launches GPU work. The sampler thread
//! costs a few NVML ioctls per tick (~tens of µs) — except PCIe throughput, which NVML
//! measures over a ~20 ms window inside the call; it therefore runs on the sampler thread
//! only every `pcie_every` ticks (0 = never) and never blocks the profiled process.

mod dl;

use fta_prof_model::{DeviceSample, Meta};
use serde::{Deserialize, Serialize};
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Ret = c_int;
type Dev = *mut c_void;
const NVML_SUCCESS: Ret = 0;
const NVML_ERROR_INSUFFICIENT_SIZE: Ret = 7;
const NVML_VALUE_NOT_AVAILABLE: u64 = u64::MAX;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Utilization { gpu: c_uint, memory: c_uint }
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Memory { total: u64, free: u64, used: u64 }
/// v2/v3 layout: pid, usedGpuMemory, gpuInstanceId, computeInstanceId
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct ProcInfoV2 { pid: c_uint, used: u64, gi: c_uint, ci: c_uint }
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct ProcInfoV1 { pid: c_uint, used: u64 }

macro_rules! fns {
    ($($field:ident : fn($($a:ty),*) = [$($sym:literal),+];)*) => {
        #[allow(non_snake_case)]
        struct Fns { $($field: Option<unsafe extern "C" fn($($a),*) -> Ret>,)* }
        impl Fns {
            fn load(l: &dl::Lib) -> Fns {
                Fns { $($field: [$($sym),+].iter().find_map(|s| l.sym(s)).map(|p| unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($a),*) -> Ret>(p) }),)* }
            }
        }
    };
}

fns! {
    init: fn() = ["nvmlInit_v2", "nvmlInit"];
    shutdown: fn() = ["nvmlShutdown"];
    count: fn(*mut c_uint) = ["nvmlDeviceGetCount_v2", "nvmlDeviceGetCount"];
    handle: fn(c_uint, *mut Dev) = ["nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex"];
    name: fn(Dev, *mut c_char, c_uint) = ["nvmlDeviceGetName"];
    uuid: fn(Dev, *mut c_char, c_uint) = ["nvmlDeviceGetUUID"];
    driver: fn(*mut c_char, c_uint) = ["nvmlSystemGetDriverVersion"];
    cuda: fn(*mut c_int) = ["nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"];
    cc: fn(Dev, *mut c_int, *mut c_int) = ["nvmlDeviceGetCudaComputeCapability"];
    clock: fn(Dev, c_int, *mut c_uint) = ["nvmlDeviceGetClockInfo"];
    max_clock: fn(Dev, c_int, *mut c_uint) = ["nvmlDeviceGetMaxClockInfo"];
    reasons: fn(Dev, *mut u64) = ["nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"];
    power: fn(Dev, *mut c_uint) = ["nvmlDeviceGetPowerUsage"];
    power_limit: fn(Dev, *mut c_uint) = ["nvmlDeviceGetEnforcedPowerLimit"];
    temp: fn(Dev, c_int, *mut c_uint) = ["nvmlDeviceGetTemperature"];
    util: fn(Dev, *mut Utilization) = ["nvmlDeviceGetUtilizationRates"];
    pcie: fn(Dev, c_int, *mut c_uint) = ["nvmlDeviceGetPcieThroughput"];
    mem: fn(Dev, *mut Memory) = ["nvmlDeviceGetMemoryInfo"];
    pstate: fn(Dev, *mut c_int) = ["nvmlDeviceGetPerformanceState"];
    fan: fn(Dev, *mut c_uint) = ["nvmlDeviceGetFanSpeed"];
    sm_count: fn(Dev, *mut c_uint) = ["nvmlDeviceGetNumGpuCores"];
    bus_width: fn(Dev, *mut c_uint) = ["nvmlDeviceGetMemoryBusWidth"];
    pcie_gen: fn(Dev, *mut c_uint) = ["nvmlDeviceGetCurrPcieLinkGeneration"];
    pcie_width: fn(Dev, *mut c_uint) = ["nvmlDeviceGetCurrPcieLinkWidth"];
    compute_v3: fn(Dev, *mut c_uint, *mut ProcInfoV2) = ["nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2"];
    compute_v1: fn(Dev, *mut c_uint, *mut ProcInfoV1) = ["nvmlDeviceGetComputeRunningProcesses"];
    graphics_v3: fn(Dev, *mut c_uint, *mut ProcInfoV2) = ["nvmlDeviceGetGraphicsRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses_v2"];
    graphics_v1: fn(Dev, *mut c_uint, *mut ProcInfoV1) = ["nvmlDeviceGetGraphicsRunningProcesses"];
    proc_name: fn(c_uint, *mut c_char, c_uint) = ["nvmlSystemGetProcessName"];
}

pub struct Nvml { f: Fns, _lib: dl::Lib }
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

#[derive(Debug, Clone, Copy)]
pub struct Device(Dev);
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub index: u32,
    pub name: String,
    pub uuid: String,
    pub sm: (u32, u32),
    pub driver: String,
    /// CUDA driver API version, e.g. "13.4"
    pub cuda: String,
    pub max_sm_clock_mhz: u32,
    pub max_mem_clock_mhz: u32,
    pub mem_total_b: u64,
    pub power_limit_w: f64,
    pub cuda_cores: u32,
    pub mem_bus_width: u32,
    pub pcie_gen: u32,
    pub pcie_width: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuProcess {
    pub pid: u32,
    pub name: String,
    /// "compute" | "graphics" | "compute+graphics"
    pub kind: String,
    /// None when the driver does not expose it (Windows WDDM)
    pub used_mem_b: Option<u64>,
}

/// Superset of the model's `DeviceSample` (convert with `to_model`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub ts_ns: u64,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub max_sm_clock_mhz: u32,
    pub max_mem_clock_mhz: u32,
    pub throttle_mask: u64,
    pub throttle: Vec<String>,
    pub power_w: f64,
    pub power_limit_w: f64,
    pub temp_c: u32,
    pub util_gpu: u32,
    pub util_mem: u32,
    pub pcie_rx_kbs: Option<u64>,
    pub pcie_tx_kbs: Option<u64>,
    pub mem_used_b: u64,
    pub mem_total_b: u64,
    pub pstate: Option<i32>,
    pub fan_pct: Option<u32>,
}

impl Sample {
    pub fn to_model(&self) -> DeviceSample {
        DeviceSample {
            ts_ns: self.ts_ns,
            sm_clock_mhz: self.sm_clock_mhz,
            mem_clock_mhz: self.mem_clock_mhz,
            power_w: self.power_w,
            temp_c: self.temp_c,
            throttle: self.throttle.clone(),
            util_gpu: self.util_gpu,
            util_mem: self.util_mem,
            pcie_rx_kbs: self.pcie_rx_kbs.unwrap_or(0),
            pcie_tx_kbs: self.pcie_tx_kbs.unwrap_or(0),
        }
    }
}

/// NVML clocks-event (throttle) reason bits.
pub fn decode_throttle(mask: u64) -> Vec<String> {
    const R: [(u64, &str); 9] = [
        (0x1, "gpu_idle"),
        (0x2, "applications_clocks_setting"),
        (0x4, "sw_power_cap"),
        (0x8, "hw_slowdown"),
        (0x10, "sync_boost"),
        (0x20, "sw_thermal_slowdown"),
        (0x40, "hw_thermal_slowdown"),
        (0x80, "hw_power_brake_slowdown"),
        (0x100, "display_clock_setting"),
    ];
    let mut v: Vec<String> = R.iter().filter(|(b, _)| mask & b != 0).map(|(_, n)| n.to_string()).collect();
    let known: u64 = R.iter().map(|(b, _)| b).sum();
    if mask & !known != 0 { v.push(format!("other_{:#x}", mask & !known)); }
    v
}

pub fn unix_ns() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

fn cbuf_to_string(b: &[c_char]) -> String {
    let bytes: Vec<u8> = b.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

macro_rules! call {
    ($self:ident . $f:ident ( $($a:expr),* )) => {
        match $self.f.$f { Some(f) => unsafe { f($($a),*) }, None => -1 }
    };
}

impl Nvml {
    /// Load and initialise NVML. Errors if the library or a GPU driver is missing.
    pub fn load() -> Result<Nvml, String> {
        let names: &[&str] = if cfg!(windows) {
            &["nvml.dll", "C:\\Windows\\System32\\nvml.dll", "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll"]
        } else {
            &["libnvidia-ml.so.1", "libnvidia-ml.so", "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1", "/usr/lib/wsl/lib/libnvidia-ml.so.1"]
        };
        let lib = names.iter().find_map(|n| dl::Lib::open(n)).ok_or("NVML library not found")?;
        let f = Fns::load(&lib);
        let n = Nvml { f, _lib: lib };
        let r = call!(n.init());
        if r != NVML_SUCCESS { return Err(format!("nvmlInit failed: {r}")); }
        Ok(n)
    }

    pub fn device_count(&self) -> u32 {
        let mut c = 0; if call!(self.count(&mut c)) == NVML_SUCCESS { c } else { 0 }
    }

    pub fn device(&self, i: u32) -> Result<Device, String> {
        let mut d: Dev = std::ptr::null_mut();
        let r = call!(self.handle(i, &mut d));
        if r == NVML_SUCCESS { Ok(Device(d)) } else { Err(format!("nvmlDeviceGetHandleByIndex({i}) = {r}")) }
    }

    fn u32q(&self, f: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> Ret>, d: Device) -> Option<u32> {
        let mut v = 0; let f = f?; if unsafe { f(d.0, &mut v) } == NVML_SUCCESS { Some(v) } else { None }
    }

    pub fn info(&self, index: u32) -> Result<DeviceInfo, String> {
        let d = self.device(index)?;
        let mut buf = [0 as c_char; 256];
        let mut info = DeviceInfo { index, ..Default::default() };
        if call!(self.name(d.0, buf.as_mut_ptr(), 256)) == NVML_SUCCESS { info.name = cbuf_to_string(&buf); }
        if call!(self.uuid(d.0, buf.as_mut_ptr(), 256)) == NVML_SUCCESS { info.uuid = cbuf_to_string(&buf); }
        if call!(self.driver(buf.as_mut_ptr(), 256)) == NVML_SUCCESS { info.driver = cbuf_to_string(&buf); }
        let mut v: c_int = 0;
        if call!(self.cuda(&mut v)) == NVML_SUCCESS { info.cuda = format!("{}.{}", v / 1000, (v % 1000) / 10); }
        let (mut ma, mut mi) = (0, 0);
        if call!(self.cc(d.0, &mut ma, &mut mi)) == NVML_SUCCESS { info.sm = (ma as u32, mi as u32); }
        let mut c = 0;
        if call!(self.max_clock(d.0, 1, &mut c)) == NVML_SUCCESS { info.max_sm_clock_mhz = c; }
        if call!(self.max_clock(d.0, 2, &mut c)) == NVML_SUCCESS { info.max_mem_clock_mhz = c; }
        let mut m = Memory::default();
        if call!(self.mem(d.0, &mut m)) == NVML_SUCCESS { info.mem_total_b = m.total; }
        info.power_limit_w = self.u32q(self.f.power_limit, d).map(|v| v as f64 / 1000.0).unwrap_or(0.0);
        info.cuda_cores = self.u32q(self.f.sm_count, d).unwrap_or(0);
        info.mem_bus_width = self.u32q(self.f.bus_width, d).unwrap_or(0);
        info.pcie_gen = self.u32q(self.f.pcie_gen, d).unwrap_or(0);
        info.pcie_width = self.u32q(self.f.pcie_width, d).unwrap_or(0);
        Ok(info)
    }

    /// Fill the session `Meta` device fields.
    pub fn fill_meta(&self, index: u32, meta: &mut Meta) -> Result<DeviceInfo, String> {
        let i = self.info(index)?;
        meta.gpu_name = i.name.clone();
        meta.sm = i.sm;
        meta.driver = i.driver.clone();
        meta.cuda = i.cuda.clone();
        Ok(i)
    }

    /// One sample. `with_pcie` adds ~20 ms of (sleeping) latency inside NVML.
    pub fn sample(&self, d: Device, ts_ns: u64, with_pcie: bool) -> Sample {
        let mut s = Sample { ts_ns, ..Default::default() };
        let mut c = 0;
        if call!(self.clock(d.0, 1, &mut c)) == NVML_SUCCESS { s.sm_clock_mhz = c; }
        if call!(self.clock(d.0, 2, &mut c)) == NVML_SUCCESS { s.mem_clock_mhz = c; }
        if call!(self.max_clock(d.0, 1, &mut c)) == NVML_SUCCESS { s.max_sm_clock_mhz = c; }
        if call!(self.max_clock(d.0, 2, &mut c)) == NVML_SUCCESS { s.max_mem_clock_mhz = c; }
        let mut mask = 0u64;
        if call!(self.reasons(d.0, &mut mask)) == NVML_SUCCESS { s.throttle_mask = mask; s.throttle = decode_throttle(mask); }
        s.power_w = self.u32q(self.f.power, d).map(|v| v as f64 / 1000.0).unwrap_or(0.0);
        s.power_limit_w = self.u32q(self.f.power_limit, d).map(|v| v as f64 / 1000.0).unwrap_or(0.0);
        if call!(self.temp(d.0, 0, &mut c)) == NVML_SUCCESS { s.temp_c = c; }
        let mut u = Utilization::default();
        if call!(self.util(d.0, &mut u)) == NVML_SUCCESS { s.util_gpu = u.gpu; s.util_mem = u.memory; }
        let mut m = Memory::default();
        if call!(self.mem(d.0, &mut m)) == NVML_SUCCESS { s.mem_used_b = m.used; s.mem_total_b = m.total; }
        let mut p: c_int = 0;
        if call!(self.pstate(d.0, &mut p)) == NVML_SUCCESS { s.pstate = Some(p); }
        // fan speed is ~170 us per query (vs ~0.1 us for others): only via `fan_pct()`
        if with_pcie {
            if call!(self.pcie(d.0, 0, &mut c)) == NVML_SUCCESS { s.pcie_tx_kbs = Some(c as u64); }
            if call!(self.pcie(d.0, 1, &mut c)) == NVML_SUCCESS { s.pcie_rx_kbs = Some(c as u64); }
        }
        s
    }

    fn procs_v3(&self, f: Option<unsafe extern "C" fn(Dev, *mut c_uint, *mut ProcInfoV2) -> Ret>, d: Device) -> Option<Vec<(u32, Option<u64>)>> {
        let f = f?;
        let mut n: c_uint = 64;
        for _ in 0..4 {
            let mut buf = vec![ProcInfoV2::default(); n as usize];
            let r = unsafe { f(d.0, &mut n, buf.as_mut_ptr()) };
            if r == NVML_SUCCESS {
                return Some(buf[..n as usize].iter().map(|p| (p.pid, (p.used != NVML_VALUE_NOT_AVAILABLE).then_some(p.used))).collect());
            }
            if r != NVML_ERROR_INSUFFICIENT_SIZE { return None; }
            n += 16;
        }
        None
    }
    fn procs_v1(&self, f: Option<unsafe extern "C" fn(Dev, *mut c_uint, *mut ProcInfoV1) -> Ret>, d: Device) -> Option<Vec<(u32, Option<u64>)>> {
        let f = f?;
        let mut n: c_uint = 64;
        let mut buf = vec![ProcInfoV1::default(); 256];
        n = n.max(256);
        let r = unsafe { f(d.0, &mut n, buf.as_mut_ptr()) };
        if r != NVML_SUCCESS { return None; }
        Some(buf[..n as usize].iter().map(|p| (p.pid, (p.used != NVML_VALUE_NOT_AVAILABLE).then_some(p.used))).collect())
    }

    /// Processes with a context on the device (compute and graphics), with names.
    pub fn processes(&self, d: Device) -> Vec<GpuProcess> {
        let mut out: Vec<GpuProcess> = Vec::new();
        let lists = [
            ("compute", self.procs_v3(self.f.compute_v3, d).or_else(|| self.procs_v1(self.f.compute_v1, d))),
            ("graphics", self.procs_v3(self.f.graphics_v3, d).or_else(|| self.procs_v1(self.f.graphics_v1, d))),
        ];
        for (kind, l) in lists {
            for (pid, used) in l.unwrap_or_default() {
                if let Some(p) = out.iter_mut().find(|p| p.pid == pid) {
                    if !p.kind.contains(kind) { p.kind.push('+'); p.kind.push_str(kind); }
                    if p.used_mem_b.is_none() { p.used_mem_b = used; }
                    continue;
                }
                out.push(GpuProcess { pid, name: self.process_name(pid), kind: kind.into(), used_mem_b: used });
            }
        }
        out
    }

    /// Fan speed %, slow (~170 us); kept out of the per-tick sample.
    pub fn fan_pct(&self, d: Device) -> Option<u32> { self.u32q(self.f.fan, d) }

    pub fn process_name(&self, pid: u32) -> String {
        let mut buf = [0 as c_char; 1024];
        let s = if call!(self.proc_name(pid, buf.as_mut_ptr(), 1024)) == NVML_SUCCESS { cbuf_to_string(&buf) } else { String::new() };
        let s = if s.is_empty() { os_process_name(pid).unwrap_or_default() } else { s };
        // basename
        s.rsplit(['/', '\\']).next().unwrap_or(&s).to_string()
    }
}

impl Drop for Nvml {
    fn drop(&mut self) { let _ = call!(self.shutdown()); }
}

#[cfg(target_os = "linux")]
fn os_process_name(pid: u32) -> Option<String> {
    std::fs::read_link(format!("/proc/{pid}/exe")).ok().map(|p| p.display().to_string())
        .or_else(|| std::fs::read_to_string(format!("/proc/{pid}/comm")).ok().map(|s| s.trim().to_string()))
}
#[cfg(windows)]
fn os_process_name(pid: u32) -> Option<String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn QueryFullProcessImageNameW(h: *mut c_void, flags: u32, buf: *mut u16, len: *mut u32) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }
    unsafe {
        let h = OpenProcess(0x1000, 0, pid);
        if h.is_null() { return None; }
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut len);
        CloseHandle(h);
        if ok == 0 { None } else { Some(String::from_utf16_lossy(&buf[..len as usize])) }
    }
}
#[cfg(not(any(windows, target_os = "linux")))]
fn os_process_name(_pid: u32) -> Option<String> { None }

// ---------------------------------------------------------------- sampler

#[derive(Debug, Clone)]
pub struct Cfg {
    pub device: u32,
    pub interval: Duration,
    /// sample PCIe throughput every N ticks (0 = never). Each costs ~20 ms of sampler-thread sleep.
    pub pcie_every: u32,
    /// snapshot the process list every N ticks (0 = never)
    pub procs_every: u32,
    /// timestamp source; must match the session clock (default: UNIX ns)
    pub clock: fn() -> u64,
}
impl Default for Cfg {
    fn default() -> Self {
        Cfg { device: 0, interval: Duration::from_millis(100), pcie_every: 1, procs_every: 10, clock: unix_ns }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Collected {
    pub info: DeviceInfo,
    pub samples: Vec<Sample>,
    /// (ts_ns, processes)
    pub processes: Vec<(u64, Vec<GpuProcess>)>,
    /// time spent inside NVML calls on the sampler thread (excludes PCIe windows)
    pub sampler_busy_ns: u64,
}

pub struct Sampler {
    stop: Arc<AtomicBool>,
    data: Arc<Mutex<Collected>>,
    th: Option<std::thread::JoinHandle<()>>,
}

impl Sampler {
    pub fn start(cfg: Cfg) -> Result<Sampler, String> {
        let nvml = Nvml::load()?;
        let dev = nvml.device(cfg.device)?;
        let info = nvml.info(cfg.device)?;
        let stop = Arc::new(AtomicBool::new(false));
        let data = Arc::new(Mutex::new(Collected { info, ..Default::default() }));
        let (s2, d2) = (stop.clone(), data.clone());
        let th = std::thread::Builder::new().name("fta-nvml-sampler".into()).spawn(move || {
            let mut tick: u64 = 0;
            let mut next = Instant::now();
            let mut local: Vec<Sample> = Vec::with_capacity(1024);
            let mut busy = 0u64;
            while !s2.load(Ordering::Relaxed) {
                let t = Instant::now();
                let pcie = cfg.pcie_every > 0 && tick % cfg.pcie_every as u64 == 0;
                let ts = (cfg.clock)();
                let s = nvml.sample(dev, ts, false);
                busy += t.elapsed().as_nanos() as u64;
                let mut s = s;
                if pcie {
                    let mut c = 0;
                    if call!(nvml.pcie(dev.0, 0, &mut c)) == NVML_SUCCESS { s.pcie_tx_kbs = Some(c as u64); }
                    if call!(nvml.pcie(dev.0, 1, &mut c)) == NVML_SUCCESS { s.pcie_rx_kbs = Some(c as u64); }
                }
                local.push(s);
                if cfg.procs_every > 0 && tick % cfg.procs_every as u64 == 0 {
                    let t = Instant::now();
                    let p = nvml.processes(dev);
                    busy += t.elapsed().as_nanos() as u64;
                    d2.lock().unwrap().processes.push((ts, p));
                }
                if local.len() >= 64 {
                    let mut g = d2.lock().unwrap();
                    g.samples.append(&mut local);
                    g.sampler_busy_ns = busy;
                }
                tick += 1;
                next += cfg.interval;
                let now = Instant::now();
                if next > now { std::thread::sleep(next - now); } else { next = now; }
            }
            let mut g = d2.lock().unwrap();
            g.samples.append(&mut local);
            g.sampler_busy_ns = busy;
        }).map_err(|e| e.to_string())?;
        Ok(Sampler { stop, data, th: Some(th) })
    }

    pub fn stop(mut self) -> Collected {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.th.take() { let _ = t.join(); }
        std::mem::take(&mut *self.data.lock().unwrap())
    }

    /// Stop and write into a session (device samples + meta).
    pub fn finish_into(self, sink: &mut fta_prof_model::Session) -> Collected {
        let c = self.stop();
        sink.meta.gpu_name = c.info.name.clone();
        sink.meta.sm = c.info.sm;
        sink.meta.driver = c.info.driver.clone();
        sink.meta.cuda = c.info.cuda.clone();
        sink.device.extend(c.samples.iter().map(Sample::to_model));
        c
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.th.take() { let _ = t.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn throttle_bits() {
        assert_eq!(decode_throttle(0), Vec::<String>::new());
        assert_eq!(decode_throttle(0x1 | 0x4), vec!["gpu_idle", "sw_power_cap"]);
        assert_eq!(decode_throttle(0x40 | 0x1000), vec!["hw_thermal_slowdown".to_string(), "other_0x1000".to_string()]);
    }
    #[test]
    fn struct_layout() {
        assert_eq!(std::mem::size_of::<ProcInfoV2>(), 24);
        assert_eq!(std::mem::size_of::<ProcInfoV1>(), 16);
        assert_eq!(std::mem::size_of::<Memory>(), 24);
    }
}

/// Per-query latency breakdown (µs) — diagnostic only.
pub fn debug_call_costs(n: &Nvml, d: Device) {
    macro_rules! t { ($name:literal, $e:expr) => {{
        let t = Instant::now(); for _ in 0..20 { let _ = $e; }
        println!("  {:<12} {:>8.1} us", $name, t.elapsed().as_secs_f64() * 1e6 / 20.0);
    }}}
    let mut c = 0; let mut m64 = 0u64; let mut u = Utilization::default(); let mut m = Memory::default(); let mut p: c_int = 0;
    t!("clock_sm", call!(n.clock(d.0, 1, &mut c)));
    t!("clock_mem", call!(n.clock(d.0, 2, &mut c)));
    t!("max_clock", call!(n.max_clock(d.0, 1, &mut c)));
    t!("reasons", call!(n.reasons(d.0, &mut m64)));
    t!("power", call!(n.power(d.0, &mut c)));
    t!("power_limit", call!(n.power_limit(d.0, &mut c)));
    t!("temp", call!(n.temp(d.0, 0, &mut c)));
    t!("util", call!(n.util(d.0, &mut u)));
    t!("mem", call!(n.mem(d.0, &mut m)));
    t!("pstate", call!(n.pstate(d.0, &mut p)));
    t!("fan", call!(n.fan(d.0, &mut c)));
}
