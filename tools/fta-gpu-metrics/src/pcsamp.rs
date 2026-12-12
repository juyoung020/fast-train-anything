//! Continuous PC sampling (cupti_pcsampling.h): no replay; per-kernel and per-PC stall histograms.
//!
//! Hot path ([`PcAgg::ingest`]) does no allocation once a kernel / PC has been seen: kernel names are
//! interned in a hash map looked up by `&str`, stall reasons are mapped to dense slots through a
//! direct-index table, and per-PC counters live in a flat `Vec<u32>` (row = PC, column = reason).

use crate::ffi::{self, ccall, cstr, CUcontext, Cupti, PCSamplingConfigurationInfo as Cfg};
use fta_prof_model::KernelStat;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_void};

extern "C" { fn free(p: *mut c_void); }

/// Normalise CUPTI stall names (`smsp__pcsamp_warps_issue_stalled_long_scoreboard`) to `long_scoreboard`.
pub fn short_reason(name: &str) -> &str {
    let n = name.strip_prefix("smsp__pcsamp_warps_issue_stalled_").or_else(|| name.strip_prefix("smsp__pcsamp_")).unwrap_or(name);
    n.strip_suffix("_not_issued").unwrap_or(n)
}

/// Aggregator. Independent of CUPTI so it can be unit-tested with synthetic records.
#[derive(Default, Debug, Clone)]
pub struct PcAgg {
    pub reasons: Vec<String>,          // dense slot -> short name
    slot_of: Vec<u32>,                 // CUPTI reason index -> slot (u32::MAX = unknown)
    kernel_idx: HashMap<Box<str>, u32>,
    pub kernels: Vec<String>,
    pub kernel_counts: Vec<u64>,       // kernels.len() * reasons.len()
    pc_idx: HashMap<(u64, u64, u32), u32>, // (cubinCrc, pcOffset, kernel) -> row
    pub pcs: Vec<(u64, u64, u32)>,
    pub pc_counts: Vec<u32>,           // pcs.len() * reasons.len()
    pub total_samples: u64,
    pub dropped_samples: u64,
}

impl PcAgg {
    pub fn new(reason_indices: &[u32], reason_names: &[String]) -> Self {
        let mut a = PcAgg::default();
        let max = reason_indices.iter().copied().max().unwrap_or(0) as usize;
        a.slot_of = vec![u32::MAX; max + 1];
        // CUPTI reports every reason twice: `..._stalled_X` (all samples of that warp state) and
        // `..._stalled_X_not_issued` (the subset where no instruction issued). Counting both doubles the
        // total, and both map to the same short name; keep only the full counter (ncu's "Warp State").
        for (&i, n) in reason_indices.iter().zip(reason_names) {
            if n.ends_with("_not_issued") { continue; }
            a.slot_of[i as usize] = a.reasons.len() as u32;
            a.reasons.push(short_reason(n).to_string());
        }
        a
    }

    #[inline]
    fn kernel(&mut self, name: &str) -> u32 {
        if let Some(&i) = self.kernel_idx.get(name) { return i; }
        let i = self.kernels.len() as u32;
        self.kernel_idx.insert(name.into(), i);
        self.kernels.push(name.to_string());
        self.kernel_counts.resize(self.kernel_counts.len() + self.reasons.len(), 0);
        i
    }

    /// Ingest one PC record: `(reason_index, samples)` pairs.
    #[inline]
    pub fn ingest(&mut self, kernel: &str, cubin_crc: u64, pc_offset: u64, stalls: impl Iterator<Item = (u32, u32)>) {
        let k = self.kernel(kernel);
        let nr = self.reasons.len();
        let row = match self.pc_idx.get(&(cubin_crc, pc_offset, k)) {
            Some(&r) => r as usize,
            None => {
                let r = self.pcs.len();
                self.pc_idx.insert((cubin_crc, pc_offset, k), r as u32);
                self.pcs.push((cubin_crc, pc_offset, k));
                self.pc_counts.resize(self.pc_counts.len() + nr, 0);
                r
            }
        };
        for (ri, n) in stalls {
            let slot = self.slot_of.get(ri as usize).copied().unwrap_or(u32::MAX);
            if slot == u32::MAX { continue; }
            self.kernel_counts[k as usize * nr + slot as usize] += n as u64;
            self.pc_counts[row * nr + slot as usize] += n;
        }
    }

    /// Per-kernel histogram `reason -> fraction of that kernel's samples`, plus `fta__pc_samples` metric.
    pub fn fill(&self, kernels: &mut Vec<KernelStat>) {
        let nr = self.reasons.len();
        for (ki, name) in self.kernels.iter().enumerate() {
            let row = &self.kernel_counts[ki * nr..(ki + 1) * nr];
            let tot: u64 = row.iter().sum();
            if tot == 0 { continue; }
            let idx = match kernels.iter().position(|k| &k.name == name) {
                Some(i) => i,
                None => { kernels.push(KernelStat { name: name.clone(), ..Default::default() }); kernels.len() - 1 }
            };
            let k = &mut kernels[idx];
            k.stall.clear();
            for (s, &c) in row.iter().enumerate() { if c > 0 { k.stall.insert(self.reasons[s].clone(), c as f64 / tot as f64); } }
            k.metrics.insert("fta__pc_samples".into(), tot as f64);
        }
    }

    /// Top-N PCs of a kernel by sample count: (cubinCrc, pcOffset, total, histogram).
    pub fn hot_pcs(&self, kernel: &str, n: usize) -> Vec<(u64, u64, u64, BTreeMap<String, u32>)> {
        let Some(&k) = self.kernel_idx.get(kernel) else { return Vec::new() };
        let nr = self.reasons.len();
        let mut v: Vec<_> = self.pcs.iter().enumerate().filter(|(_, p)| p.2 == k).map(|(r, p)| {
            let row = &self.pc_counts[r * nr..(r + 1) * nr];
            let h = row.iter().enumerate().filter(|(_, &c)| c > 0).map(|(s, &c)| (self.reasons[s].clone(), c)).collect();
            (p.0, p.1, row.iter().map(|&c| c as u64).sum::<u64>(), h)
        }).collect();
        v.sort_by(|a, b| b.2.cmp(&a.2));
        v.truncate(n);
        v
    }
}

#[derive(Debug, Clone)]
pub struct PcCfg { pub sampling_period: u32, pub max_pcs: usize, pub scratch_buf: usize, pub hw_buf: usize }
/// period is log2(cycles), valid 5..=31. 2^14 cycles keeps overhead ~1-3 %.
impl Default for PcCfg { fn default() -> Self { Self { sampling_period: 14, max_pcs: 10_000, scratch_buf: 32 << 20, hw_buf: 64 << 20 } } }

/// Per-context continuous PC sampler. Create from the context-created callback (context current).
pub struct PcSampler {
    c: &'static Cupti,
    ctx: CUcontext,
    pub agg: PcAgg,
    reason_idx: Vec<u32>,
    pcdata: Vec<ffi::PCSamplingPCData>,
    stall_bufs: Vec<ffi::PCSamplingStallReason>,
    data: Box<ffi::PCSamplingData>,
    nreasons: usize,
}
unsafe impl Send for PcSampler {}

impl PcSampler {
    pub fn enable(ctx: CUcontext, cfg: &PcCfg) -> Result<Self, String> {
        let c = ffi::cupti()?;
        let e = |r: Result<(), ffi::CuptiError>| r.map_err(|e| e.to_string());
        let mut en = ffi::PCS_Ctx_Params::new();
        en.ctx = ctx;
        e(ccall!(c, cuptiPCSamplingEnable, &mut en))?;

        let mut n: usize = 0;
        let mut np = ffi::PCS_GetNumStallReasons_Params::new();
        np.ctx = ctx;
        np.numStallReasons = &mut n;
        e(ccall!(c, cuptiPCSamplingGetNumStallReasons, &mut np))?;
        let mut idx = vec![0u32; n];
        let mut name_bufs: Vec<Vec<c_char>> = (0..n).map(|_| vec![0; ffi::CUPTI_STALL_REASON_STRING_SIZE]).collect();
        let mut name_ptrs: Vec<*mut c_char> = name_bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let mut sp = ffi::PCS_GetStallReasons_Params::new();
        sp.ctx = ctx;
        sp.numStallReasons = n;
        sp.stallReasonIndex = idx.as_mut_ptr();
        sp.stallReasons = name_ptrs.as_mut_ptr();
        e(ccall!(c, cuptiPCSamplingGetStallReasons, &mut sp))?;
        let names: Vec<String> = name_ptrs.iter().map(|&p| cstr(p)).collect();

        let mut s = PcSampler {
            c, ctx, agg: PcAgg::new(&idx, &names), reason_idx: idx, pcdata: Vec::new(), stall_bufs: vec![ffi::PCSamplingStallReason { pcSamplingStallReasonIndex: 0, samples: 0 }; n * cfg.max_pcs],
            data: Box::new(unsafe { std::mem::zeroed() }), nreasons: n,
        };
        s.pcdata = (0..cfg.max_pcs).map(|i| {
            let mut d: ffi::PCSamplingPCData = unsafe { std::mem::zeroed() };
            d.struct_size = std::mem::size_of::<ffi::PCSamplingPCData>();
            d.stallReason = unsafe { s.stall_bufs.as_mut_ptr().add(i * n) };
            d
        }).collect();
        s.data.struct_size = std::mem::size_of::<ffi::PCSamplingData>();
        s.data.collectNumPcs = cfg.max_pcs;
        s.data.pPcData = s.pcdata.as_mut_ptr();

        let mut attrs = [
            Cfg::u32v(ffi::PCS_ATTR_SAMPLING_PERIOD, cfg.sampling_period),
            Cfg::stall(n, s.reason_idx.as_mut_ptr()),
            Cfg::usize_v(ffi::PCS_ATTR_SCRATCH_BUFFER_SIZE, cfg.scratch_buf),
            Cfg::usize_v(ffi::PCS_ATTR_HARDWARE_BUFFER_SIZE, cfg.hw_buf),
            Cfg::u32v(ffi::PCS_ATTR_COLLECTION_MODE, ffi::PCS_COLLECTION_MODE_CONTINUOUS),
            Cfg::u32v(ffi::PCS_ATTR_ENABLE_START_STOP_CONTROL, 0),
            Cfg::u32v(ffi::PCS_ATTR_OUTPUT_DATA_FORMAT, ffi::PCS_OUTPUT_PARSED),
            Cfg::ptr(ffi::PCS_ATTR_SAMPLING_DATA_BUFFER, &mut *s.data as *mut _ as *mut c_void),
        ];
        let mut cp = ffi::PCS_ConfigInfo_Params::new();
        cp.ctx = ctx;
        cp.numAttributes = attrs.len();
        cp.pPCSamplingConfigurationInfo = attrs.as_mut_ptr();
        e(ccall!(c, cuptiPCSamplingSetConfigurationAttribute, &mut cp))?;
        Ok(s)
    }

    fn consume(&mut self) {
        let d = &*self.data;
        self.agg.total_samples += d.totalSamples;
        self.agg.dropped_samples += d.droppedSamples;
        for i in 0..d.totalNumPcs.min(self.pcdata.len()) {
            let pc = &mut self.pcdata[i];
            let name = if pc.functionName.is_null() { "<unknown>" } else { unsafe { std::ffi::CStr::from_ptr(pc.functionName) }.to_str().unwrap_or("<non-utf8>") };
            let sr = unsafe { std::slice::from_raw_parts(pc.stallReason, pc.stallReasonCount.min(self.nreasons)) };
            self.agg.ingest(name, pc.cubinCrc, pc.pcOffset, sr.iter().map(|s| (s.pcSamplingStallReasonIndex, s.samples)));
            // Not freed: the header says "free()", but with CUPTI 2026.3 on Windows freeing it corrupts the
            // heap (0xC0000374 after a few polls; CUPTI hands out the same pointer for every record of a
            // function). A few bytes per distinct name per poll, and PC sampling runs for seconds only.
            pc.functionName = std::ptr::null_mut();
        }
    }

    /// Drain CUPTI's buffers (call periodically, at sync points, and before context destroy).
    pub fn poll(&mut self) -> Result<(), String> {
        // Data configured via SAMPLING_DATA_BUFFER is filled on GetData too; also drain the remainder.
        loop {
            let mut g = ffi::PCS_GetData_Params::new();
            g.ctx = self.ctx;
            g.pcSamplingData = &mut *self.data as *mut _ as *mut c_void;
            let r = ccall!(self.c, cuptiPCSamplingGetData, &mut g);
            if let Err(e) = r {
                // OUT_OF_MEMORY / no data are normal termination conditions.
                if self.data.totalNumPcs == 0 { let _ = e; break; }
            }
            self.consume();
            let more = self.data.remainingNumPcs > 0;
            self.data.totalNumPcs = 0;
            if !more { break; }
        }
        Ok(())
    }

    pub fn disable(mut self) -> Result<PcAgg, String> {
        self.poll()?;
        let mut d = ffi::PCS_Ctx_Params::new();
        d.ctx = self.ctx;
        ccall!(self.c, cuptiPCSamplingDisable, &mut d).map_err(|e| e.to_string())?;
        // Disable flushes the remaining records into the configured buffer.
        self.consume();
        self.ctx = std::ptr::null_mut(); // disabled: nothing left for Drop
        Ok(std::mem::take(&mut self.agg))
    }
}

/// Every exit path (error, panic unwind, early return) disables PC sampling on the context.
impl Drop for PcSampler {
    fn drop(&mut self) {
        if self.ctx.is_null() { return; }
        let mut d = ffi::PCS_Ctx_Params::new();
        d.ctx = self.ctx;
        let _ = ccall!(self.c, cuptiPCSamplingDisable, &mut d);
    }
}

/// SASS PC → source file:line via `cuptiGetSassToSourceCorrelation` (needs the cubin; see `CubinStore`).
pub fn sass_to_source(cubin: &[u8], function: &str, pc_offset: u64) -> Option<(String, u32)> {
    let c = ffi::cupti().ok()?;
    let f = std::ffi::CString::new(function).ok()?;
    let mut p = ffi::SassToSource_Params::new();
    p.cubin = cubin.as_ptr() as *const c_void;
    p.cubinSize = cubin.len();
    p.functionName = f.as_ptr();
    p.pcOffset = pc_offset;
    ccall!(c, cuptiGetSassToSourceCorrelation, &mut p).ok()?;
    let file = format!("{}/{}", cstr(p.dirName), cstr(p.fileName));
    unsafe { free(p.fileName as *mut c_void); free(p.dirName as *mut c_void); }
    Some((file, p.lineNumber))
}

pub fn cubin_crc(cubin: &[u8]) -> Option<u64> {
    let c = ffi::cupti().ok()?;
    let mut p = ffi::GetCubinCrc_Params::new();
    p.cubin = cubin.as_ptr() as *const c_void;
    p.cubinSize = cubin.len();
    ccall!(c, cuptiGetCubinCrc, &mut p).ok()?;
    Some(p.cubinCrc)
}

/// Cubins captured from MODULE_LOADED callbacks, keyed by CUPTI cubin CRC.
#[derive(Default)]
pub struct CubinStore { pub by_crc: HashMap<u64, Vec<u8>> }
impl CubinStore {
    pub fn add(&mut self, cubin: &[u8]) { if let Some(crc) = cubin_crc(cubin) { self.by_crc.entry(crc).or_insert_with(|| cubin.to_vec()); } }
    /// Per-source-line histogram for a kernel: "file:line" -> (reason -> samples).
    pub fn source_lines(&self, agg: &PcAgg, kernel: &str, top: usize) -> BTreeMap<String, BTreeMap<String, u32>> {
        let mut out: BTreeMap<String, BTreeMap<String, u32>> = BTreeMap::new();
        for (crc, off, _, h) in agg.hot_pcs(kernel, top) {
            let key = self.by_crc.get(&crc).and_then(|cb| sass_to_source(cb, kernel, off)).map(|(f, l)| format!("{f}:{l}")).unwrap_or_else(|| format!("pc+0x{off:x}"));
            let e = out.entry(key).or_default();
            for (r, n) in h { *e.entry(r).or_insert(0) += n; }
        }
        out
    }
}
