//! fta-prof common data model (contract between collector crates).
//! See docs/superpowers/specs/2026-12-12-fta-prof-design.md.
pub mod demangle;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Session {
    pub meta: Meta,
    pub gpu: Vec<GpuEvent>,
    pub cpu: Vec<CpuSample>,
    pub kernels: Vec<KernelStat>,
    pub device: Vec<DeviceSample>,
    pub findings: Vec<Finding>,
    /// Host instrumentation zones (fta-instr zone API), session timebase.
    pub zones: Vec<Zone>,
    /// Timed regions inside GPU kernels (fta_region.cuh, %globaltimer), session timebase.
    pub regions: Vec<RegionEvent>,
    /// Framework ops (fta_op_begin/end) linked to CUDA work through CUPTI external correlation.
    pub ops: Vec<OpEvent>,
    /// CUDA graph topology (resource callbacks) and graph launches.
    pub graphs: CudaGraphs,
    /// Device memory allocator events and live-segment snapshots (OOM, window end).
    pub memory: MemTrace,
    /// Clock calibration between TSC, host (CUPTI) time and GPU %globaltimer.
    pub clock: ClockSync,
}

/// One instrumented host zone (begin/end on one thread).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Zone {
    pub name: String,
    pub file: String,
    pub line: u32,
    pub thread: u64,
    pub start_ns: u64,
    pub end_ns: u64,
    /// Nesting depth on its thread (0 = outermost).
    pub depth: u16,
}

/// One timed region inside a GPU kernel, recorded by thread 0 of a (sampled) block.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegionEvent {
    pub region: String,
    pub block: u32,
    pub sm: u32,
    pub warp: u32,
    pub start_ns: u64,
    pub end_ns: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TensorShape {
    pub dtype: String,
    pub dims: Vec<i64>,
}

/// A framework op (e.g. one PyTorch operator call) with its caller stack and input shapes.
/// `corr_ids` are the CUPTI correlation ids of the CUDA API calls made inside the op, which link
/// the op to its kernels/memcpys (`GpuEvent.corr_id`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OpEvent {
    pub id: u64,
    pub name: String,
    pub thread: u64,
    pub start_ns: u64,
    pub end_ns: u64,
    /// root .. leaf (caller frames, e.g. Python file:line)
    pub stack: Vec<Frame>,
    pub shapes: Vec<TensorShape>,
    pub corr_ids: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CudaGraphs {
    pub graphs: Vec<GraphInfo>,
    pub launches: Vec<GraphLaunch>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphInfo {
    pub id: u32,
    pub created_ns: u64,
    /// Created by stream capture (cudaStreamBeginCapture .. EndCapture) rather than explicit node APIs.
    pub captured: bool,
    /// Graph this one was cloned from (cudaGraphClone / instantiation clone), if any.
    pub cloned_from: Option<u32>,
    pub nodes: Vec<GraphNode>,
    /// Dependency edges (from node id, to node id).
    pub edges: Vec<(u64, u64)>,
    /// Executable graphs instantiated from this graph.
    pub execs: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphNode {
    pub id: u64,
    /// kernel, memcpy, memset, host, graph, empty, wait_event, record_event, mem_alloc, mem_free, ...
    pub kind: String,
    /// Original node when this node is a clone (instantiation clones every node).
    pub original: Option<u64>,
}

/// One cudaGraphLaunch: host API call plus the span of the device work it produced.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphLaunch {
    pub corr_id: u32,
    pub exec_id: u32,
    pub graph_id: u32,
    pub thread: u64,
    pub api_start_ns: u64,
    pub api_end_ns: u64,
    /// First device op start .. last device op end (0 when the device work was not traced).
    pub start_ns: u64,
    pub end_ns: u64,
    pub stream: u32,
    pub kernels: u32,
    pub memops: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum MemOp {
    #[default]
    Alloc,
    Free,
    /// Allocation request that failed (out of memory).
    Failed,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemEvent {
    pub ts_ns: u64,
    pub op: MemOp,
    pub addr: u64,
    pub bytes: u64,
    pub api: String,
    pub corr_id: u32,
    pub thread: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemSegment {
    pub addr: u64,
    pub bytes: u64,
    pub alloc_ns: u64,
}

/// Live device allocations at one instant (segment map). `reason`: `oom`, `window-end`, `request`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemSnapshot {
    pub ts_ns: u64,
    pub reason: String,
    /// Bytes of the failed request (oom), else 0.
    pub requested: u64,
    pub live_bytes: u64,
    pub live_count: u64,
    pub peak_bytes: u64,
    /// Largest live segments first (capped).
    pub segments: Vec<MemSegment>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemTrace {
    pub events: Vec<MemEvent>,
    pub snapshots: Vec<MemSnapshot>,
}

/// Clock calibration. Session timestamps are host ns (the CUPTI clock).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClockSync {
    /// TSC ticks per second fitted against the host clock (0 = no TSC calibration).
    pub tsc_hz: f64,
    /// Max residual of the TSC -> host fit over the calibration pairs (ns).
    pub tsc_resid_ns: f64,
    pub tsc_pairs: u32,
    /// CUPTI timestamp minus host clock (ns), measured in the traced process.
    pub cupti_minus_host_ns: Option<f64>,
    /// host ns = %globaltimer + gpu_offset_ns
    pub gpu_offset_ns: Option<f64>,
    /// Half-width of the GPU offset bracket (ns).
    pub gpu_uncert_ns: Option<f64>,
    pub gpu_pairs: u32,
    /// Wall time spent calibrating at start (us).
    pub calib_us: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Meta {
    pub cmd: Vec<String>,
    pub start_ns: u64,
    pub host: String,
    pub gpu_name: String,
    pub sm: (u32, u32),
    pub driver: String,
    pub cuda: String,
    pub overhead_pct: Option<f64>,
    /// Number of SMs (0 = unknown). Filled from the CUPTI DEVICE record or NVML.
    pub sm_count: u32,
    /// Measured roofline ceilings for this device (name -> value), e.g. `dram_gbs`, `l2_gbs`,
    /// `fp32_tflops`; empty when not measured. Units are in the key suffix.
    pub ceilings: BTreeMap<String, f64>,
    /// Distributed rank of this process (RANK / OMPI_COMM_WORLD_RANK / --rank) and world size.
    pub rank: Option<u32>,
    pub world_size: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GpuEventKind {
    Kernel { name: String, grid: [u32; 3], block: [u32; 3], smem_dyn: u32, regs: u32, graph_node: Option<u64> },
    Memcpy { kind: String, bytes: u64 },
    Memset { bytes: u64 },
    Sync { kind: String },
    Api { name: String },
    Nvtx { name: String },
    Overhead { kind: String },
}

impl Default for GpuEventKind {
    fn default() -> Self { GpuEventKind::Api { name: String::new() } }
}

impl GpuEventKind {
    pub fn name(&self) -> String {
        match self {
            GpuEventKind::Kernel { name, .. } | GpuEventKind::Api { name } | GpuEventKind::Nvtx { name } => name.clone(),
            GpuEventKind::Memcpy { kind, .. } => format!("Memcpy {kind}"),
            GpuEventKind::Memset { .. } => "Memset".into(),
            GpuEventKind::Sync { kind } => format!("Sync {kind}"),
            GpuEventKind::Overhead { kind } => format!("Overhead {kind}"),
        }
    }
    pub fn category(&self) -> &'static str {
        match self {
            GpuEventKind::Kernel { .. } => "kernel",
            GpuEventKind::Memcpy { .. } => "memcpy",
            GpuEventKind::Memset { .. } => "memset",
            GpuEventKind::Sync { .. } => "sync",
            GpuEventKind::Api { .. } => "api",
            GpuEventKind::Nvtx { .. } => "nvtx",
            GpuEventKind::Overhead { .. } => "overhead",
        }
    }
    /// Events that execute on the GPU (as opposed to host-side API/NVTX/overhead records).
    pub fn is_device_work(&self) -> bool {
        matches!(self, GpuEventKind::Kernel { .. } | GpuEventKind::Memcpy { .. } | GpuEventKind::Memset { .. })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuEvent {
    pub kind: GpuEventKind,
    pub start_ns: u64,
    pub end_ns: u64,
    pub stream: u32,
    pub ctx: u32,
    pub corr_id: u32,
    pub thread: Option<u64>,
}

impl GpuEvent {
    pub fn dur_ns(&self) -> u64 { self.end_ns.saturating_sub(self.start_ns) }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum CpuState {
    #[default]
    Running,
    Waiting { reason: String },
    Ready,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuSample {
    pub ts_ns: u64,
    pub thread: u64,
    pub state: CpuState,
    pub stack: Vec<Frame>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Lang {
    #[default]
    Native,
    Python,
    Rust,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Frame {
    pub module: String,
    pub func: String,
    pub file: Option<String>,
    pub line: Option<u32>,
    pub lang: Lang,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KernelStat {
    pub name: String,
    pub calls: u64,
    pub total_ns: u64,
    pub metrics: BTreeMap<String, f64>,
    pub static_info: Option<StaticInfo>,
    pub stall: BTreeMap<String, f64>,
    pub sol: Option<Sol>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StaticInfo {
    pub regs: u32,
    pub spill_load_b: u32,
    pub spill_store_b: u32,
    pub smem_static_b: u32,
    pub cmem_b: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sol {
    pub bytes: f64,
    pub flops: f64,
    pub achieved_bw_pct: f64,
    pub achieved_flops_pct: f64,
    pub bound: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceSample {
    pub ts_ns: u64,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub power_w: f64,
    pub temp_c: u32,
    pub throttle: Vec<String>,
    pub util_gpu: u32,
    pub util_mem: u32,
    pub pcie_rx_kbs: u64,
    pub pcie_tx_kbs: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Finding {
    pub id: String,
    pub severity: f64,
    pub where_: String,
    pub evidence: String,
    pub techniques: Vec<String>,
    /// 0..1: how sure the diagnosis is (counter/trace based > sampled > heuristic). 0 = not rated.
    pub confidence: f64,
    /// Upper-bound fraction of step time removable by fixing it (0..1).
    pub expected_gain: f64,
    /// What to change.
    pub action: String,
}

impl Finding {
    /// Step-time speedup if `expected_gain` is fully realised.
    pub fn expected_speedup(&self) -> f64 { 1.0 / (1.0 - self.expected_gain.clamp(0.0, 0.99)) }
}

fn us(ns: u64, base: u64) -> f64 { ns.saturating_sub(base) as f64 / 1000.0 }

impl Session {
    /// Earliest timestamp across all events (used as trace origin).
    pub fn t0(&self) -> u64 {
        let mut t = u64::MAX;
        for e in &self.gpu { t = t.min(e.start_ns); }
        for c in &self.cpu { t = t.min(c.ts_ns); }
        for d in &self.device { t = t.min(d.ts_ns); }
        if t == u64::MAX { self.meta.start_ns } else { t.min(if self.meta.start_ns == 0 { t } else { self.meta.start_ns }) }
    }

    /// Aggregate kernel events into KernelStat (name, calls, total_ns), sorted by total time desc.
    pub fn kernel_totals(&self) -> Vec<KernelStat> {
        let mut m: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        for e in &self.gpu {
            if let GpuEventKind::Kernel { name, .. } = &e.kind {
                let x = m.entry(name.clone()).or_default();
                x.0 += 1;
                x.1 += e.dur_ns();
            }
        }
        let mut v: Vec<KernelStat> = m.into_iter().map(|(name, (calls, total_ns))| KernelStat { name, calls, total_ns, ..Default::default() }).collect();
        v.sort_by(|a, b| b.total_ns.cmp(&a.total_ns));
        v
    }

    /// Chrome trace-event JSON (Perfetto-compatible). pid 1 = host threads (API/NVTX/CPU samples),
    /// pid 2 = GPU (tid = stream), pid 3 = device counters.
    pub fn to_chrome_trace(&self) -> Value {
        let t0 = self.t0();
        let mut ev: Vec<Value> = Vec::new();
        ev.push(json!({"ph":"M","pid":1,"name":"process_name","args":{"name":"Host"}}));
        ev.push(json!({"ph":"M","pid":2,"name":"process_name","args":{"name": format!("GPU {}", self.meta.gpu_name)}}));
        ev.push(json!({"ph":"M","pid":3,"name":"process_name","args":{"name":"Device counters"}}));
        let mut streams = std::collections::BTreeSet::new();
        for e in &self.gpu {
            let cat = e.kind.category();
            let (pid, tid) = if e.kind.is_device_work() {
                streams.insert(e.stream);
                (2u64, e.stream as u64)
            } else {
                (1u64, e.thread.unwrap_or(0))
            };
            let mut args = json!({"corr_id": e.corr_id, "ctx": e.ctx, "stream": e.stream});
            match &e.kind {
                GpuEventKind::Kernel { grid, block, smem_dyn, regs, graph_node, .. } => {
                    args["grid"] = json!(grid); args["block"] = json!(block);
                    args["smem_dyn"] = json!(smem_dyn); args["regs"] = json!(regs);
                    if let Some(g) = graph_node { args["graph_node"] = json!(g); }
                }
                GpuEventKind::Memcpy { bytes, kind } => { args["bytes"] = json!(bytes); args["kind"] = json!(kind); }
                GpuEventKind::Memset { bytes } => { args["bytes"] = json!(bytes); }
                _ => {}
            }
            ev.push(json!({"ph":"X","name":e.kind.name(),"cat":cat,"pid":pid,"tid":tid,
                "ts":us(e.start_ns,t0),"dur":e.dur_ns() as f64/1000.0,"args":args}));
            // flow arrow API -> GPU work, keyed by correlation id
            if e.corr_id != 0 {
                if matches!(e.kind, GpuEventKind::Api { .. }) {
                    ev.push(json!({"ph":"s","id":e.corr_id,"name":"launch","cat":"flow","pid":pid,"tid":tid,"ts":us(e.start_ns,t0)}));
                } else if e.kind.is_device_work() {
                    ev.push(json!({"ph":"f","bp":"e","id":e.corr_id,"name":"launch","cat":"flow","pid":pid,"tid":tid,"ts":us(e.start_ns,t0)}));
                }
            }
        }
        for s in streams {
            ev.push(json!({"ph":"M","pid":2,"tid":s,"name":"thread_name","args":{"name":format!("Stream {s}")}}));
        }
        for c in &self.cpu {
            // stacks are root .. leaf: name the sample by its leaf frame
            let name = c.stack.last().map(|f| f.func.clone()).unwrap_or_else(|| "sample".into());
            let state = match &c.state { CpuState::Running => "Running".to_string(), CpuState::Ready => "Ready".into(), CpuState::Waiting { reason } => format!("Waiting:{reason}") };
            let stack: Vec<String> = c.stack.iter().map(|f| format!("{}!{}", f.module, f.func)).collect();
            ev.push(json!({"ph":"i","s":"t","name":name,"cat":"cpu","pid":1,"tid":c.thread,"ts":us(c.ts_ns,t0),"args":{"state":state,"stack":stack}}));
        }
        for z in &self.zones {
            ev.push(json!({"ph":"X","name":z.name,"cat":"zone","pid":1,"tid":z.thread,"ts":us(z.start_ns,t0),"dur":z.end_ns.saturating_sub(z.start_ns) as f64/1000.0,"args":{"file":z.file,"line":z.line}}));
        }
        for o in &self.ops {
            let shapes: Vec<String> = o.shapes.iter().map(|s| format!("{}{:?}", s.dtype, s.dims)).collect();
            let at = o.stack.last().map(|f| format!("{}:{}", f.file.clone().unwrap_or_default(), f.line.unwrap_or(0))).unwrap_or_default();
            ev.push(json!({"ph":"X","name":o.name,"cat":"op","pid":1,"tid":o.thread,"ts":us(o.start_ns,t0),"dur":o.end_ns.saturating_sub(o.start_ns) as f64/1000.0,"args":{"op_id":o.id,"shapes":shapes,"at":at,"corr_ids":o.corr_ids}}));
        }
        if !self.regions.is_empty() { ev.push(json!({"ph":"M","pid":5,"name":"process_name","args":{"name":"GPU kernel regions (tid = SM)"}})); }
        for r in &self.regions {
            ev.push(json!({"ph":"X","name":r.region,"cat":"region","pid":5,"tid":r.sm,"ts":us(r.start_ns,t0),"dur":r.end_ns.saturating_sub(r.start_ns) as f64/1000.0,"args":{"block":r.block,"warp":r.warp}}));
        }
        for g in self.graphs.launches.iter().filter(|g| g.end_ns > g.start_ns) {
            ev.push(json!({"ph":"X","name":format!("graph {} (exec {})", g.graph_id, g.exec_id),"cat":"graph","pid":2,"tid":1_000_000u64 + g.stream as u64,"ts":us(g.start_ns,t0),"dur":(g.end_ns-g.start_ns) as f64/1000.0,"args":{"kernels":g.kernels,"memops":g.memops,"corr_id":g.corr_id}}));
        }
        for d in &self.device {
            ev.push(json!({"ph":"C","name":"clocks","pid":3,"ts":us(d.ts_ns,t0),"args":{"sm_mhz":d.sm_clock_mhz,"mem_mhz":d.mem_clock_mhz}}));
            ev.push(json!({"ph":"C","name":"power_w","pid":3,"ts":us(d.ts_ns,t0),"args":{"power_w":d.power_w}}));
            ev.push(json!({"ph":"C","name":"util","pid":3,"ts":us(d.ts_ns,t0),"args":{"gpu":d.util_gpu,"mem":d.util_mem}}));
            ev.push(json!({"ph":"C","name":"temp_c","pid":3,"ts":us(d.ts_ns,t0),"args":{"temp_c":d.temp_c}}));
        }
        json!({"traceEvents": ev, "displayTimeUnit": "ns", "otherData": {"cmd": self.meta.cmd, "host": self.meta.host, "gpu": self.meta.gpu_name}})
    }

    /// Compact JSON summary for agents; guaranteed (best effort, shrinking lists) to serialize to <= max_bytes.
    pub fn summary(&self, max_bytes: usize) -> Value {
        let mut kernels = if self.kernels.is_empty() { self.kernel_totals() } else { let mut k = self.kernels.clone(); k.sort_by(|a,b| b.total_ns.cmp(&a.total_ns)); k };
        let mut findings = self.findings.clone();
        findings.sort_by(|a, b| b.severity.partial_cmp(&a.severity).unwrap_or(std::cmp::Ordering::Equal));
        let (mut gmin, mut gmax, mut busy) = (u64::MAX, 0u64, 0u64);
        let mut counts: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
        let mut ivs: Vec<(u64, u64)> = Vec::new();
        for e in &self.gpu {
            let c = counts.entry(e.kind.category()).or_default();
            c.0 += 1; c.1 += e.dur_ns();
            if e.kind.is_device_work() { gmin = gmin.min(e.start_ns); gmax = gmax.max(e.end_ns); ivs.push((e.start_ns, e.end_ns)); }
        }
        ivs.sort();
        let mut cur: Option<(u64, u64)> = None;
        for (s, e) in ivs {
            match cur { Some((cs, ce)) if s <= ce => cur = Some((cs, ce.max(e))), Some((cs, ce)) => { busy += ce - cs; cur = Some((s, e)); } None => cur = Some((s, e)) }
        }
        if let Some((cs, ce)) = cur { busy += ce - cs; }
        let span = if gmax > gmin { gmax - gmin } else { 0 };
        let cats: BTreeMap<&str, Value> = counts.iter().map(|(k, (n, t))| (*k, json!({"n":n,"total_us":*t as f64/1000.0}))).collect();
        let total_k: u64 = kernels.iter().map(|k| k.total_ns).sum();
        let build = |kn: usize, fnn: usize, kernels: &[KernelStat], findings: &[Finding], ev_len: usize| -> Value {
            let ks: Vec<Value> = kernels.iter().take(kn).map(|k| {
                let mut v = json!({"name": trunc(&k.name, 120), "calls": k.calls, "total_us": k.total_ns as f64/1000.0,
                    "pct": if total_k>0 { 100.0*k.total_ns as f64/total_k as f64 } else {0.0}});
                if let Some(s) = &k.sol { v["sol"] = json!({"bound": s.bound, "bw_pct": s.achieved_bw_pct, "flops_pct": s.achieved_flops_pct}); }
                if !k.stall.is_empty() {
                    let mut st: Vec<_> = k.stall.iter().collect();
                    st.sort_by(|a,b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
                    v["top_stall"] = json!(st.iter().take(3).map(|(k,v)| json!([k,v])).collect::<Vec<_>>());
                }
                v
            }).collect();
            let fs: Vec<Value> = findings.iter().take(fnn).map(|f| {
                let mut v = json!({"id": f.id, "severity": f.severity, "where": trunc(&f.where_, 160), "evidence": trunc(&f.evidence, ev_len), "techniques": f.techniques});
                if f.confidence > 0.0 || f.expected_gain > 0.0 || !f.action.is_empty() {
                    v["confidence"] = json!(f.confidence);
                    v["expected_gain_pct"] = json!((f.expected_gain * 1000.0).round() / 10.0);
                    v["expected_speedup"] = json!((f.expected_speedup() * 100.0).round() / 100.0);
                    v["action"] = json!(trunc(&f.action, ev_len.min(200)));
                }
                v
            }).collect();
            json!({
                "meta": {"cmd": self.meta.cmd.iter().map(|s| trunc(s,80)).collect::<Vec<_>>(), "gpu": self.meta.gpu_name, "sm": [self.meta.sm.0, self.meta.sm.1], "sm_count": self.meta.sm_count, "driver": self.meta.driver, "cuda": self.meta.cuda, "overhead_pct": self.meta.overhead_pct},
                "gpu": {"span_us": span as f64/1000.0, "busy_us": busy as f64/1000.0, "busy_pct": if span>0 {100.0*busy as f64/span as f64} else {0.0}, "by_kind": cats},
                "kernels_total": kernels.len(), "top_kernels": ks,
                "findings_total": findings.len(), "findings": fs,
                "cpu_samples": self.cpu.len(), "device_samples": self.device.len(),
            })
        };
        let (mut kn, mut fnn, mut evl) = (20usize, 20usize, 400usize);
        loop {
            let v = build(kn, fnn, &kernels, &findings, evl);
            let len = serde_json::to_vec(&v).map(|b| b.len()).unwrap_or(0);
            if len <= max_bytes || (kn == 0 && fnn == 0 && evl <= 40) {
                if len > max_bytes { return json!({"truncated": true}); }
                return v;
            }
            if evl > 120 { evl = evl * 2 / 3; } else if kn > 3 { kn -= 1; } else if fnn > 3 { fnn -= 1; } else if kn > 0 { kn -= 1; } else if fnn > 0 { fnn -= 1; } else { evl = 40; kernels.clear(); findings.clear(); }
        }
    }
}

fn trunc(s: &str, n: usize) -> String {
    if s.len() <= n { return s.to_string(); }
    let mut i = n;
    while !s.is_char_boundary(i) { i -= 1; }
    format!("{}…", &s[..i])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Session {
        let mut s = Session::default();
        s.meta.gpu_name = "RTX".into();
        s.gpu.push(GpuEvent { kind: GpuEventKind::Api { name: "cudaLaunchKernel".into() }, start_ns: 1000, end_ns: 2000, corr_id: 7, thread: Some(42), ..Default::default() });
        s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: "k".into(), grid: [1,1,1], block: [32,1,1], smem_dyn: 0, regs: 16, graph_node: None }, start_ns: 3000, end_ns: 5000, stream: 7, corr_id: 7, ..Default::default() });
        s.gpu.push(GpuEvent { kind: GpuEventKind::Memcpy { kind: "HtoD".into(), bytes: 4096 }, start_ns: 6000, end_ns: 7000, stream: 7, ..Default::default() });
        s.cpu.push(CpuSample { ts_ns: 1500, thread: 42, state: CpuState::Running, stack: vec![Frame { func: "RtlUserThreadStart".into(), ..Default::default() }, Frame { func: "leaf_fn".into(), ..Default::default() }] });
        s.findings.push(Finding { id: "gpu-idle".into(), severity: 0.3, where_: "x".into(), evidence: "e".repeat(5000), techniques: vec!["t".into()], confidence: 0.9, expected_gain: 0.25, action: "feed the GPU".into() });
        s
    }
    #[test]
    fn roundtrip() {
        let s = sample();
        let j = serde_json::to_string(&s).unwrap();
        let b: Session = serde_json::from_str(&j).unwrap();
        assert_eq!(s, b);
        let empty: Session = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, Session::default());
    }
    #[test]
    fn chrome() {
        let t = sample().to_chrome_trace();
        let evs = t["traceEvents"].as_array().unwrap();
        let k = evs.iter().find(|e| e["name"] == "k").unwrap();
        assert_eq!(k["pid"], 2); assert_eq!(k["tid"], 7); assert_eq!(k["ts"], 2.0); assert_eq!(k["dur"], 2.0);
        assert!(evs.iter().any(|e| e["ph"] == "s" && e["id"] == 7));
        assert!(evs.iter().any(|e| e["ph"] == "f" && e["id"] == 7));
        // CPU samples are named by their leaf frame (stack is root .. leaf)
        assert!(evs.iter().any(|e| e["cat"] == "cpu" && e["name"] == "leaf_fn"));
        assert!(!evs.iter().any(|e| e["cat"] == "cpu" && e["name"] == "RtlUserThreadStart"));
    }
    #[test]
    fn old_files_load_with_new_fields_defaulted() {
        let f: Finding = serde_json::from_str(r#"{"id":"gpu-idle","severity":0.2,"where_":"w","evidence":"e","techniques":[]}"#).unwrap();
        assert_eq!((f.confidence, f.expected_gain, f.action.as_str()), (0.0, 0.0, ""));
        let m: Meta = serde_json::from_str(r#"{"gpu_name":"x","sm":[12,0]}"#).unwrap();
        assert_eq!((m.sm_count, m.ceilings.len()), (0, 0));
        let v = sample().summary(8192);
        assert_eq!(v["findings"][0]["expected_gain_pct"], 25.0);
        assert_eq!(v["findings"][0]["action"], "feed the GPU");
    }
    #[test]
    fn summary_bounded() {
        let mut s = sample();
        for i in 0..500 { s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: format!("kernel_with_long_name_{i}_{}", "x".repeat(100)), grid:[1;3], block:[1;3], smem_dyn:0, regs:0, graph_node:None }, start_ns: 10000+i*10, end_ns: 10005+i*10, ..Default::default() }); }
        for _ in 0..100 { s.findings.push(s.findings[0].clone()); }
        let v = s.summary(8192);
        assert!(serde_json::to_vec(&v).unwrap().len() <= 8192);
        assert_eq!(v["kernels_total"], 501);
        let v = sample().summary(8192);
        assert_eq!(v["gpu"]["busy_us"], 3.0);
    }
}
