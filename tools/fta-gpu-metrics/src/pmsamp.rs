//! PM sampling (cupti_pmsampling.h): device-wide hardware counters as a time series, no replay.
//! A background thread decodes the hardware buffer every `decode_period` and evaluates samples into a
//! flat, column-per-metric [`PmSeries`] (one `Vec<f64>` push per metric per sample, no maps).

use crate::ffi::{self, ccall, Cupti};
use crate::host::{Host, ProfilerKind};
use std::ffi::{c_char, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PmSeries {
    pub metrics: Vec<String>,
    pub start_ns: Vec<u64>,
    pub end_ns: Vec<u64>,
    /// values[m][i] = metric m at sample i
    pub values: Vec<Vec<f64>>,
    pub overflow: bool,
}

impl PmSeries {
    pub fn len(&self) -> usize { self.start_ns.len() }
    pub fn is_empty(&self) -> bool { self.start_ns.is_empty() }
    pub fn column(&self, metric: &str) -> Option<&[f64]> { self.metrics.iter().position(|m| m == metric).map(|i| self.values[i].as_slice()) }
    /// Time-weighted mean of `metric` over samples overlapping [t0, t1) (e.g. a kernel's span).
    pub fn mean_over(&self, metric: &str, t0: u64, t1: u64) -> Option<f64> {
        let col = self.column(metric)?;
        let (mut wsum, mut w) = (0.0, 0.0);
        for i in 0..self.len() {
            let (a, b) = (self.start_ns[i].max(t0), self.end_ns[i].min(t1));
            if b > a { let d = (b - a) as f64; wsum += col[i] * d; w += d; }
        }
        (w > 0.0).then(|| wsum / w)
    }
}

#[derive(Debug, Clone)]
pub struct PmCfg { pub device_index: usize, pub interval_ns: u64, pub hw_buffer: usize, pub max_samples: u32, pub decode_period: Duration }
impl Default for PmCfg {
    fn default() -> Self { Self { device_index: 0, interval_ns: 100_000, hw_buffer: 64 << 20, max_samples: 20_000, decode_period: Duration::from_millis(100) } }
}

struct Inner {
    c: &'static Cupti,
    obj: *mut std::ffi::c_void,
    host: Host,
    metric_ptrs: Vec<*const c_char>,
    _metrics: Vec<CString>,
    counter_data: Vec<u8>,
    /// CUPTI keeps pointing at the config image after SetConfig; it must outlive sampling.
    _config: Vec<u8>,
    series: Arc<Mutex<PmSeries>>,
    buf: Vec<f64>,
}
unsafe impl Send for Inner {}

impl Inner {
    fn reset(&mut self) -> Result<(), String> {
        let mut i = ffi::PM_CounterDataImageInit_Params::new();
        i.pPmSamplingObject = self.obj;
        i.counterDataSize = self.counter_data.len();
        i.pCounterData = self.counter_data.as_mut_ptr();
        ccall!(self.c, cuptiPmSamplingCounterDataImageInitialize, &mut i).map_err(|e| e.to_string())
    }
    fn decode(&mut self) -> Result<(), String> {
        let mut d = ffi::PM_DecodeData_Params::new();
        d.pPmSamplingObject = self.obj;
        d.pCounterDataImage = self.counter_data.as_mut_ptr();
        d.counterDataImageSize = self.counter_data.len();
        ccall!(self.c, cuptiPmSamplingDecodeData, &mut d).map_err(|e| e.to_string())?;
        let series_arc = self.series.clone();
        let mut series = series_arc.lock().unwrap_or_else(|p| p.into_inner());
        series.overflow |= d.overflow != 0;
        let mut info = ffi::PM_GetCounterDataInfo_Params::new();
        info.pCounterDataImage = self.counter_data.as_ptr();
        info.counterDataImageSize = self.counter_data.len();
        ccall!(self.c, cuptiPmSamplingGetCounterDataInfo, &mut info).map_err(|e| e.to_string())?;
        for s in 0..info.numCompletedSamples {
            let mut si = ffi::PM_GetSampleInfo_Params::new();
            si.pPmSamplingObject = self.obj;
            si.pCounterDataImage = self.counter_data.as_ptr();
            si.counterDataImageSize = self.counter_data.len();
            si.sampleIndex = s;
            ccall!(self.c, cuptiPmSamplingCounterDataGetSampleInfo, &mut si).map_err(|e| e.to_string())?;
            self.host.evaluate(&self.counter_data, s, &self.metric_ptrs, &mut self.buf).map_err(|e| e.to_string())?;
            // the first sample after start can carry an uninitialised start timestamp (seen: 2.1e18 > end)
            if si.startTimestamp > si.endTimestamp { continue; }
            series.start_ns.push(si.startTimestamp);
            series.end_ns.push(si.endTimestamp);
            for (col, v) in series.values.iter_mut().zip(&self.buf) { col.push(*v); }
        }
        drop(series);
        if info.numCompletedSamples > 0 { self.reset()?; }
        Ok(())
    }
}

pub struct PmSampler { inner: Option<Inner>, stop: Arc<AtomicBool>, thread: Option<JoinHandle<(Inner, Option<String>)>>, series: Arc<Mutex<PmSeries>> }

impl PmSampler {
    /// Enable + configure + start sampling on `cfg.device_index`. A CUDA context must exist on the device.
    pub fn start(metrics: &[&str], cfg: &PmCfg) -> Result<Self, String> {
        let c = ffi::cupti()?;
        crate::range::profiler_init()?;
        let chip = crate::range::chip_name(cfg.device_index)?;
        let mut av = ffi::PM_GetCounterAvailability_Params::new();
        av.deviceIndex = cfg.device_index;
        ccall!(c, cuptiPmSamplingGetCounterAvailability, &mut av).map_err(|e| e.to_string())?;
        let mut avail = vec![0u8; av.counterAvailabilityImageSize];
        av.pCounterAvailabilityImage = avail.as_mut_ptr();
        ccall!(c, cuptiPmSamplingGetCounterAvailability, &mut av).map_err(|e| e.to_string())?;
        let host = Host::new(&chip, ProfilerKind::PmSampling, avail)?;
        let cm: Vec<CString> = metrics.iter().map(|m| CString::new(*m).unwrap()).collect();
        let config = host.config_image(&cm).map_err(|e| e.to_string())?;

        let mut en = ffi::PM_Enable_Params::new();
        en.deviceIndex = cfg.device_index;
        ccall!(c, cuptiPmSamplingEnable, &mut en).map_err(|e| e.to_string())?;
        let obj = en.pPmSamplingObject;
        let mut sc = ffi::PM_SetConfig_Params::new();
        sc.pPmSamplingObject = obj;
        sc.configSize = config.len();
        sc.pConfig = config.as_ptr();
        sc.hardwareBufferSize = cfg.hw_buffer;
        sc.samplingInterval = cfg.interval_ns;
        sc.triggerMode = ffi::PM_TRIGGER_GPU_TIME_INTERVAL;
        if ccall!(c, cuptiPmSamplingSetConfig, &mut sc).is_err() {
            // Some GPUs only support sysclk-interval triggering: convert ns -> cycles at ~2 GHz.
            sc.triggerMode = ffi::PM_TRIGGER_GPU_SYSCLK_INTERVAL;
            sc.samplingInterval = cfg.interval_ns * 2;
            ccall!(c, cuptiPmSamplingSetConfig, &mut sc).map_err(|e| e.to_string())?;
        }
        let ptrs: Vec<*const c_char> = cm.iter().map(|m| m.as_ptr()).collect();
        let mut sz = ffi::PM_GetCounterDataSize_Params::new();
        sz.pPmSamplingObject = obj;
        sz.pMetricNames = ptrs.as_ptr();
        sz.numMetrics = ptrs.len();
        sz.maxSamples = cfg.max_samples;
        ccall!(c, cuptiPmSamplingGetCounterDataSize, &mut sz).map_err(|e| e.to_string())?;
        let n = metrics.len();
        let series = Arc::new(Mutex::new(PmSeries { metrics: metrics.iter().map(|s| s.to_string()).collect(), values: vec![Vec::new(); n], ..Default::default() }));
        let mut inner = Inner {
            c, obj, host, metric_ptrs: ptrs, _metrics: cm, counter_data: vec![0u8; sz.counterDataSize], _config: config,
            series: series.clone(),
            buf: vec![0.0; n],
        };
        inner.reset()?;
        let mut st = ffi::PM_Obj_Params::new();
        st.pPmSamplingObject = obj;
        ccall!(c, cuptiPmSamplingStart, &mut st).map_err(|e| e.to_string())?;

        let stop = Arc::new(AtomicBool::new(false));
        let s2 = stop.clone();
        let period = cfg.decode_period;
        let thread = std::thread::Builder::new().name("fta-pm-decode".into()).spawn(move || {
            let mut err = None;
            while !s2.load(Ordering::Relaxed) {
                std::thread::sleep(period);
                if let Err(e) = inner.decode() { err = Some(e); break; }
            }
            (inner, err)
        }).map_err(|e| e.to_string())?;
        Ok(PmSampler { inner: None, stop, thread: Some(thread), series })
    }

    /// Samples decoded so far (the decode thread appends every `decode_period`).
    pub fn snapshot(&self) -> PmSeries { self.series.lock().unwrap_or_else(|p| p.into_inner()).clone() }

    /// Stop, drain, disable; returns the series.
    pub fn stop(mut self) -> Result<PmSeries, String> {
        self.stop.store(true, Ordering::Relaxed);
        let (mut inner, err) = self.thread.take().unwrap().join().map_err(|_| "pm decode thread panicked".to_string())?;
        let c = inner.c;
        let mut st = ffi::PM_Obj_Params::new();
        st.pPmSamplingObject = inner.obj;
        let _ = ccall!(c, cuptiPmSamplingStop, &mut st);
        let r = inner.decode();
        let mut d = ffi::PM_Obj_Params::new();
        d.pPmSamplingObject = inner.obj;
        let _ = ccall!(c, cuptiPmSamplingDisable, &mut d);
        if let Some(e) = err { return Err(e); }
        r?;
        self.inner = None;
        let s = std::mem::take(&mut *inner.series.lock().unwrap_or_else(|p| p.into_inner()));
        Ok(s)
    }
}

/// Every exit path that did not call `stop` (error, panic unwind) still stops and disables PM sampling,
/// so device-wide sampling is never left running for the driver to clean up.
impl Drop for PmSampler {
    fn drop(&mut self) {
        let Some(t) = self.thread.take() else { return };
        self.stop.store(true, Ordering::Relaxed);
        if let Ok((inner, _)) = t.join() {
            let c = inner.c;
            let mut st = ffi::PM_Obj_Params::new();
            st.pPmSamplingObject = inner.obj;
            let _ = ccall!(c, cuptiPmSamplingStop, &mut st);
            let mut d = ffi::PM_Obj_Params::new();
            d.pPmSamplingObject = inner.obj;
            let _ = ccall!(c, cuptiPmSamplingDisable, &mut d);
        }
    }
}
