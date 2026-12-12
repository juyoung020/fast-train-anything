//! SASS metrics (cupti_sass_metrics.h): per-instruction counters via binary patching (no replay).
//! Aggregated per kernel into `KernelStat.metrics["sass__<metric>"]` (sum over instructions / instances).

use crate::ffi::{self, ccall, cstr};
use fta_prof_model::KernelStat;
use std::collections::BTreeMap;
use std::ffi::{c_void, CString};

extern "C" { fn free(p: *mut c_void); }


pub const DEFAULT: &[&str] = &["smsp__sass_inst_executed", "smsp__sass_thread_inst_executed"];

/// SASS metrics available for a chip (host only).
pub fn list(chip: &str) -> Result<Vec<(String, String)>, String> {
    let c = ffi::cupti()?;
    let chip_c = CString::new(chip).unwrap();
    let mut n = ffi::Sass_GetNumOfMetrics_Params::new();
    n.pChipName = chip_c.as_ptr();
    ccall!(c, cuptiSassMetricsGetNumOfMetrics, &mut n).map_err(|e| e.to_string())?;
    let mut v = vec![ffi::SassMetricDetails { metricId: 0, pMetricName: std::ptr::null(), pMetricDescription: std::ptr::null() }; n.numOfMetrics];
    let mut g = ffi::Sass_GetMetrics_Params::new();
    g.pChipName = chip_c.as_ptr();
    g.numOfMetrics = v.len();
    g.pMetricsList = v.as_mut_ptr();
    ccall!(c, cuptiSassMetricsGetMetrics, &mut g).map_err(|e| e.to_string())?;
    Ok(v.iter().map(|d| (cstr(d.pMetricName), cstr(d.pMetricDescription))).collect())
}

/// Per-kernel accumulator (pure, unit-tested): (kernel, metric) -> sum.
#[derive(Default, Debug, Clone)]
pub struct SassAgg {
    pub sums: BTreeMap<String, BTreeMap<String, u64>>,
    /// Instruction level: kernel -> (cubin CRC, PC offset) -> metric -> value.
    pub pcs: BTreeMap<String, BTreeMap<(u32, u32), BTreeMap<String, u64>>>,
}
impl SassAgg {
    pub fn add(&mut self, kernel: &str, metric: &str, v: u64) {
        let k = match self.sums.get_mut(kernel) { Some(k) => k, None => self.sums.entry(kernel.to_string()).or_default() };
        match k.get_mut(metric) { Some(x) => *x += v, None => { k.insert(metric.to_string(), v); } }
    }
    pub fn add_pc(&mut self, kernel: &str, crc: u32, pc: u32, metric: &str, v: u64) {
        self.add(kernel, metric, v);
        *self.pcs.entry(kernel.to_string()).or_default().entry((crc, pc)).or_default().entry(metric.to_string()).or_insert(0) += v;
    }
    pub fn fill(&self, kernels: &mut Vec<KernelStat>) {
        for (name, ms) in &self.sums {
            let idx = match kernels.iter().position(|k| &k.name == name) {
                Some(i) => i,
                None => { kernels.push(KernelStat { name: name.clone(), ..Default::default() }); kernels.len() - 1 }
            };
            for (m, v) in ms { kernels[idx].metrics.insert(format!("sass__{m}"), *v as f64); }
        }
    }
}

pub struct SassCollector { ctx: ffi::CUcontext, device_index: u32, ids: Vec<(u64, String)>, pub agg: SassAgg }
// The context handle is only used on CUDA threads that have it current (deep mode: launch callbacks).
unsafe impl Send for SassCollector {}

impl SassCollector {
    pub fn enable(ctx: ffi::CUcontext, device_index: u32, metrics: &[&str]) -> Result<Self, String> {
        let c = ffi::cupti()?;
        crate::range::profiler_init()?; // SASS metrics API returns NOT_INITIALIZED without it
        let chip = crate::range::chip_name(device_index as usize)?;
        let chip_c = CString::new(chip).unwrap();
        let mut ids = Vec::new();
        let mut cfgs = Vec::new();
        for m in metrics {
            let mc = CString::new(*m).unwrap();
            let mut p = ffi::Sass_GetProperties_Params::new();
            p.pChipName = chip_c.as_ptr();
            p.pMetricName = mc.as_ptr();
            ccall!(c, cuptiSassMetricsGetProperties, &mut p).map_err(|e| format!("{m}: {e}"))?;
            ids.push((p.metric.metricId, m.to_string()));
            cfgs.push(ffi::SassMetricsConfig { metricId: p.metric.metricId, outputGranularity: 0 /* GPU */ });
        }
        let mut sc = ffi::Sass_SetConfig_Params::new();
        sc.numOfMetricConfig = cfgs.len();
        sc.pConfigs = cfgs.as_mut_ptr();
        sc.deviceIndex = device_index;
        ccall!(c, cuptiSassMetricsSetConfig, &mut sc).map_err(|e| e.to_string())?;
        let mut en = ffi::Sass_Enable_Params::new();
        en.ctx = ctx;
        en.enableLazyPatching = 1;
        ccall!(c, cuptiSassMetricsEnable, &mut en).map_err(|e| e.to_string())?;
        Ok(Self { ctx, device_index, ids, agg: SassAgg::default() })
    }

    pub fn flush(&mut self) -> Result<(), String> {
        let c = ffi::cupti()?;
        let mut dp = ffi::Sass_GetDataProperties_Params::new();
        dp.ctx = self.ctx;
        ccall!(c, cuptiSassMetricsGetDataProperties, &mut dp).map_err(|e| e.to_string())?;
        let (nrec, ninst) = (dp.numOfPatchedInstructionRecords, dp.numOfInstances);
        if nrec == 0 || ninst == 0 { return Ok(()); }
        let mut vals = vec![ffi::SassInstanceValue { metricId: 0, value: 0 }; nrec * ninst];
        let mut recs: Vec<ffi::SassMetricsData> = (0..nrec).map(|i| { let mut d = ffi::SassMetricsData::new(); d.pInstanceValues = unsafe { vals.as_mut_ptr().add(i * ninst) }; d }).collect();
        let mut f = ffi::Sass_FlushData_Params::new();
        f.ctx = self.ctx;
        f.numOfPatchedInstructionRecords = nrec;
        f.numOfInstances = ninst;
        f.pMetricsData = recs.as_mut_ptr();
        ccall!(c, cuptiSassMetricsFlushData, &mut f).map_err(|e| e.to_string())?;
        let mut names = std::collections::HashSet::new();
        for (i, r) in recs.iter().enumerate() {
            let name = cstr(r.functionName);
            for v in &vals[i * ninst..(i + 1) * ninst] {
                if let Some((_, m)) = self.ids.iter().find(|(id, _)| *id == v.metricId) { self.agg.add_pc(&name, r.cubinCrc, r.pcOffset, m, v.value); }
            }
            if !r.functionName.is_null() { names.insert(r.functionName as usize); }
        }
        // The CUPTI sample frees every record's functionName; free each distinct pointer once (PC sampling
        // hands out one shared pointer per function, so a per-record free would double-free there).
        for p in names { unsafe { free(p as *mut c_void) }; }
        Ok(())
    }

    pub fn disable(mut self) -> Result<SassAgg, String> {
        self.flush()?;
        let c = ffi::cupti()?;
        let mut d = ffi::Sass_Disable_Params::new();
        d.ctx = self.ctx;
        let _ = ccall!(c, cuptiSassMetricsDisable, &mut d);
        let mut u = ffi::Sass_UnsetConfig_Params::new();
        u.deviceIndex = self.device_index;
        let _ = ccall!(c, cuptiSassMetricsUnsetConfig, &mut u);
        Ok(std::mem::take(&mut self.agg))
    }
}
