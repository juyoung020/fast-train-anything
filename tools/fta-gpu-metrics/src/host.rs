//! CUPTI profiler *host* API: metric enumeration, config images, pass counts, evaluation.
//! Host-only (no GPU needed) when constructed from a chip name without a counter-availability image.

use crate::ffi::{self, ccall, cstr, Cupti, CuptiError};
use std::ffi::{c_char, CString};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfilerKind { Range, PmSampling }
impl ProfilerKind {
    fn raw(self) -> u32 { match self { Self::Range => ffi::CUPTI_PROFILER_TYPE_RANGE_PROFILER, Self::PmSampling => ffi::CUPTI_PROFILER_TYPE_PM_SAMPLING } }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MetricType { Counter, Ratio, Throughput }

#[derive(Debug, Clone, PartialEq)]
pub struct MetricInfo { pub name: String, pub kind: MetricType, pub description: String, pub hw_unit: String, pub dim_unit: String }

pub struct Host { c: &'static Cupti, obj: *mut std::ffi::c_void, _chip: CString, _avail: Vec<u8> }
unsafe impl Send for Host {}

impl Host {
    /// `avail` = counter availability image (empty for pure host-side use).
    pub fn new(chip: &str, kind: ProfilerKind, avail: Vec<u8>) -> Result<Self, String> {
        let c = ffi::cupti()?;
        let chip_c = CString::new(chip).map_err(|e| e.to_string())?;
        let mut p = ffi::Host_Initialize_Params::new();
        p.profilerType = kind.raw();
        p.pChipName = chip_c.as_ptr();
        p.pCounterAvailabilityImage = if avail.is_empty() { std::ptr::null() } else { avail.as_ptr() };
        ccall!(c, cuptiProfilerHostInitialize, &mut p).map_err(|e| e.to_string())?;
        Ok(Host { c, obj: p.pHostObject, _chip: chip_c, _avail: avail })
    }

    pub fn base_metrics(&self, t: MetricType) -> Result<Vec<String>, CuptiError> {
        let mut p = ffi::Host_GetBaseMetrics_Params::new();
        p.pHostObject = self.obj;
        p.metricType = match t { MetricType::Counter => 0, MetricType::Ratio => 1, MetricType::Throughput => 2 };
        ccall!(self.c, cuptiProfilerHostGetBaseMetrics, &mut p)?;
        Ok((0..p.numMetrics).map(|i| cstr(unsafe { *p.ppMetricNames.add(i) })).collect())
    }

    pub fn sub_metrics(&self, base: &str, t: MetricType) -> Result<Vec<String>, CuptiError> {
        let n = CString::new(base).unwrap();
        let mut p = ffi::Host_GetSubMetrics_Params::new();
        p.pHostObject = self.obj;
        p.metricType = t as u32;
        p.pMetricName = n.as_ptr();
        ccall!(self.c, cuptiProfilerHostGetSubMetrics, &mut p)?;
        Ok((0..p.numOfSubmetrics).map(|i| cstr(unsafe { *p.ppSubMetrics.add(i) })).collect())
    }

    pub fn properties(&self, base: &str) -> Result<MetricInfo, CuptiError> {
        let n = CString::new(base).unwrap();
        let mut p = ffi::Host_GetMetricProperties_Params::new();
        p.pHostObject = self.obj;
        p.pMetricName = n.as_ptr();
        ccall!(self.c, cuptiProfilerHostGetMetricProperties, &mut p)?;
        let kind = match p.metricType { 0 => MetricType::Counter, 1 => MetricType::Ratio, _ => MetricType::Throughput };
        Ok(MetricInfo { name: base.into(), kind, description: cstr(p.pDescription), hw_unit: cstr(p.pHwUnit), dim_unit: cstr(p.pDimUnit) })
    }

    /// Add metrics and produce a config image. A host object accumulates metrics; use a fresh Host per config.
    pub fn config_image(&self, metrics: &[CString]) -> Result<Vec<u8>, CuptiError> {
        let ptrs: Vec<*const c_char> = metrics.iter().map(|m| m.as_ptr()).collect();
        let mut a = ffi::Host_ConfigAddMetrics_Params::new();
        a.pHostObject = self.obj;
        a.ppMetricNames = ptrs.as_ptr();
        a.numMetrics = ptrs.len();
        ccall!(self.c, cuptiProfilerHostConfigAddMetrics, &mut a)?;
        let mut s = ffi::Host_GetConfigImageSize_Params::new();
        s.pHostObject = self.obj;
        ccall!(self.c, cuptiProfilerHostGetConfigImageSize, &mut s)?;
        let mut img = vec![0u8; s.configImageSize];
        let mut g = ffi::Host_GetConfigImage_Params::new();
        g.pHostObject = self.obj;
        g.configImageSize = img.len();
        g.pConfigImage = img.as_mut_ptr();
        ccall!(self.c, cuptiProfilerHostGetConfigImage, &mut g)?;
        Ok(img)
    }

    pub fn num_passes(&self, config: &mut [u8]) -> Result<u32, CuptiError> {
        let mut p = ffi::Host_GetNumOfPasses_Params::new();
        p.configImageSize = config.len();
        p.pConfigImage = config.as_mut_ptr();
        ccall!(self.c, cuptiProfilerHostGetNumOfPasses, &mut p)?;
        Ok(p.numOfPasses as u32)
    }

    /// Evaluate `metrics` for one range/sample of a counter-data image into `out` (no allocation).
    pub fn evaluate(&self, counter_data: &[u8], range: usize, metric_ptrs: &[*const c_char], out: &mut [f64]) -> Result<(), CuptiError> {
        debug_assert_eq!(metric_ptrs.len(), out.len());
        let mut p = ffi::Host_EvaluateToGpuValues_Params::new();
        p.pHostObject = self.obj;
        p.pCounterDataImage = counter_data.as_ptr();
        p.counterDataImageSize = counter_data.len();
        p.rangeIndex = range;
        p.ppMetricNames = metric_ptrs.as_ptr();
        p.numMetrics = metric_ptrs.len();
        p.pMetricValues = out.as_mut_ptr();
        ccall!(self.c, cuptiProfilerHostEvaluateToGpuValues, &mut p)
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let mut p = ffi::Host_Deinitialize_Params::new();
        p.pHostObject = self.obj;
        let _ = ccall!(self.c, cuptiProfilerHostDeinitialize, &mut p);
    }
}

/// Chips the installed CUPTI can evaluate metrics for (host only).
pub fn supported_chips() -> Result<Vec<String>, String> {
    let c = ffi::cupti()?;
    let mut p = ffi::Host_GetSupportedChips_Params::new();
    ccall!(c, cuptiProfilerHostGetSupportedChips, &mut p).map_err(|e| e.to_string())?;
    Ok((0..p.numChips).map(|i| cstr(unsafe { *p.ppChipNames.add(i) })).collect())
}

/// All base metrics CUPTI enumerates for `chip` (host only, no GPU), sorted, with type.
pub fn list_metrics(chip: &str) -> Result<Vec<(String, MetricType)>, String> {
    let h = Host::new(chip, ProfilerKind::Range, Vec::new())?;
    let mut v = Vec::new();
    for t in [MetricType::Counter, MetricType::Ratio, MetricType::Throughput] {
        for n in h.base_metrics(t).map_err(|e| e.to_string())? { v.push((n, t)); }
    }
    v.sort();
    Ok(v)
}

/// Split metrics into (accepted, rejected) by trying each on a scratch host object (host only).
pub fn validate_metrics(chip: &str, kind: ProfilerKind, metrics: &[&str]) -> Result<(Vec<String>, Vec<String>), String> {
    let (mut ok, mut bad) = (Vec::new(), Vec::new());
    for m in metrics {
        let h = Host::new(chip, kind, Vec::new())?;
        let c = CString::new(*m).unwrap();
        match h.config_image(std::slice::from_ref(&c)) { Ok(_) => ok.push(m.to_string()), Err(_) => bad.push(m.to_string()) }
    }
    Ok((ok, bad))
}

/// Number of replay passes the range profiler needs for `metrics` on `chip` (host only).
pub fn estimate_passes(chip: &str, metrics: &[&str]) -> Result<u32, String> {
    let h = Host::new(chip, ProfilerKind::Range, Vec::new())?;
    let cs: Vec<CString> = metrics.iter().map(|m| CString::new(*m).unwrap()).collect();
    let mut img = h.config_image(&cs).map_err(|e| e.to_string())?;
    h.num_passes(&mut img).map_err(|e| e.to_string())
}
