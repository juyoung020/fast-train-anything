//! CPU+GPU dependency DAG over the measured steps, critical path, and Daydream-style what-if replay.
//!
//! Nodes (all from the trace, restricted to the step window):
//! - host CPU segment: time on a thread between two CUDA API calls (what the host computed)
//! - host API call (`cudaLaunchKernel`, `cudaMemcpy`, `cudaStreamSynchronize`, ...)
//! - device op on a stream (kernel / memcpy / memset)
//!
//! Edges:
//! - thread order: CPU segment -> API -> next CPU segment (end -> start)
//! - stream order: previous op on the same stream -> op (end -> start)
//! - launch: API -> device op with the same correlation id (start -> start + launch latency)
//! - wait: device op -> blocking API (end -> end): a sync API cannot return before the work it
//!   waits on has finished (sync memcpy: its own copy; *Synchronize: everything this thread
//!   launched before it)
//! - device ops without a launching API keep their measured gap to the previous op on the stream.
//!
//! Replay = longest-path evaluation in topological order (Kahn). With no change the replay
//! reproduces the measured window (the error is reported); a change (kernel x0.5, no syncs, ...)
//! is applied to node durations / edges and the window is replayed again (Daydream, ATC'20).
//! The critical path is walked back from the last node through the binding constraints.
use fta_prof_model::{CpuSample, GpuEventKind, Session};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind { Cpu, Api, Kernel, Memcpy, Memset }

#[derive(Debug, Clone, Copy)]
struct Edge { from: usize, from_start: bool, lag: f64, launch: bool }

#[derive(Debug, Clone)]
pub struct Node {
    pub kind: Kind,
    pub name: String,
    /// thread (host nodes) or stream (device nodes)
    pub lane: u64,
    pub ms: f64,
    pub me: f64,
    /// duration not explained by a wait (for a blocking API: the part after the waited work ended)
    dur: f64,
    /// constraints on the start (end->start or start->start + lag)
    spreds: Vec<Edge>,
    /// constraints on the end (waited work end + post)
    epreds: Vec<usize>,
    /// fixed earliest start (offset from the window start) for chain heads / unlinked ops
    anchor: f64,
}

pub struct Dag {
    pub nodes: Vec<Node>,
    pub w0: u64,
    pub w1: u64,
    pub steps: usize,
    pub linked_ops: usize,
    pub unlinked_ops: usize,
}

/// A change to replay.
#[derive(Debug, Clone, Default)]
pub struct Change {
    pub kernel: Option<(regex::Regex, f64)>,
    pub api: Option<(regex::Regex, f64)>,
    pub cpu_scale: Option<f64>,
    pub memcpy_scale: Option<f64>,
    /// device never waits for the host (perfectly fed GPU)
    pub no_launch_wait: bool,
    /// blocking APIs do not wait for device work
    pub no_sync: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PathSeg {
    pub kind: String,
    pub name: String,
    pub us_per_step: f64,
    pub pct: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CriticalPath {
    pub window_us: f64,
    pub replay_us: f64,
    /// |replay - measured| / measured of the unchanged replay (model fidelity)
    pub replay_error_pct: f64,
    pub nodes: usize,
    pub linked_ops: usize,
    pub unlinked_ops: usize,
    /// share of the critical path by category (cpu / api / kernel / memcpy / memset / launch-latency / gap)
    pub by_kind_pct: BTreeMap<String, f64>,
    /// largest contributors, per step
    pub top: Vec<PathSeg>,
}

fn is_blocking(name: &str) -> bool {
    name.contains("Synchronize") || ((name.starts_with("cuda") || name.starts_with("cu")) && name.contains("Memcpy") && !name.contains("Async"))
}
fn waits_all(name: &str) -> bool { name.contains("Synchronize") }

impl Dag {
    pub fn build(s: &Session, steps: &[(u64, u64)]) -> Option<Dag> {
        let (w0, w1) = (steps.first()?.0, steps.iter().map(|r| r.1).max()?);
        if w1 <= w0 { return None; }
        let rel = |t: u64| t.saturating_sub(w0) as f64;
        let inw = |t: u64| t >= w0 && t < w1;
        // host APIs per thread, outermost only (nested driver calls fold their corr ids into the outer call)
        let mut apis: Vec<(u64, u64, u64, &str, u32)> = s.gpu.iter().filter_map(|e| match &e.kind {
            GpuEventKind::Api { name } if inw(e.start_ns) => Some((e.thread.unwrap_or(0), e.start_ns, e.end_ns.max(e.start_ns), name.as_str(), e.corr_id)),
            _ => None,
        }).collect();
        apis.sort_unstable_by_key(|a| (a.0, a.1, std::cmp::Reverse(a.2)));
        let mut nodes: Vec<Node> = Vec::with_capacity(apis.len() * 2 + s.gpu.len());
        let mut corr_api: HashMap<u32, usize> = HashMap::new();
        let mut thread_apis: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut i = 0;
        while i < apis.len() {
            let (th, a, z, name, corr) = apis[i];
            let mut j = i + 1;
            let mut corrs = vec![corr];
            while j < apis.len() && apis[j].0 == th && apis[j].1 < z { corrs.push(apis[j].4); j += 1; }
            let list = thread_apis.entry(th).or_default();
            let prev = list.last().copied();
            // CPU segment before this call
            let cpu = nodes.len();
            let (cs, anchor) = match prev { Some(p) => (nodes[p].me, 0.0), None => (0.0, 0.0) };
            nodes.push(Node { kind: Kind::Cpu, name: String::new(), lane: th, ms: cs, me: rel(a), dur: (rel(a) - cs).max(0.0), spreds: prev.map(|p| vec![Edge { from: p, from_start: false, lag: 0.0, launch: false }]).unwrap_or_default(), epreds: vec![], anchor });
            let api = nodes.len();
            nodes.push(Node { kind: Kind::Api, name: name.to_string(), lane: th, ms: rel(a), me: rel(z), dur: rel(z) - rel(a), spreds: vec![Edge { from: cpu, from_start: false, lag: 0.0, launch: false }], epreds: vec![], anchor: 0.0 });
            for c in corrs { if c != 0 { corr_api.insert(c, api); } }
            list.push(api);
            i = j;
        }
        // device ops per stream
        let mut ops: Vec<(u32, u64, u64, Kind, String, u32)> = s.gpu.iter().filter(|e| e.kind.is_device_work() && inw(e.start_ns)).map(|e| {
            let k = match &e.kind { GpuEventKind::Kernel { .. } => Kind::Kernel, GpuEventKind::Memcpy { .. } => Kind::Memcpy, _ => Kind::Memset };
            (e.stream, e.start_ns, e.end_ns.max(e.start_ns), k, e.kind.name(), e.corr_id)
        }).collect();
        ops.sort_unstable_by_key(|o| (o.0, o.1));
        // launch latency when the op waited for its launch (not for the stream): median of those
        let mut lats: Vec<f64> = vec![];
        let mut prev_end: HashMap<u32, u64> = HashMap::new();
        for o in &ops {
            if let Some(&api) = corr_api.get(&o.5) {
                let pe = prev_end.get(&o.0).copied().unwrap_or(0);
                if o.1 > pe + 1_000 { lats.push((rel(o.1) - nodes[api].ms).max(0.0)); }
            }
            prev_end.insert(o.0, o.2);
        }
        lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let lat_med = lats.get(lats.len() / 2).copied().unwrap_or(3_000.0);
        let (mut linked, mut unlinked) = (0, 0);
        let mut prev: Option<(u32, usize)> = None;
        let mut op_by_api: HashMap<usize, Vec<usize>> = HashMap::new();
        for (stream, a, z, k, name, corr) in ops {
            let id = nodes.len();
            let mut sp = vec![];
            let mut anchor = 0.0;
            let p = prev.filter(|p| p.0 == stream).map(|p| p.1);
            let api = corr_api.get(&corr).copied().filter(|&ap| nodes[ap].ms <= rel(a));
            match api {
                Some(ap) => {
                    linked += 1;
                    let blocked = p.is_some_and(|p| rel(a) <= nodes[p].me + 1_000.0);
                    let lat = if blocked { (rel(a) - nodes[ap].ms).min(lat_med) } else { rel(a) - nodes[ap].ms };
                    sp.push(Edge { from: ap, from_start: true, lag: lat.max(0.0), launch: true });
                    op_by_api.entry(ap).or_default().push(id);
                    if let Some(p) = p { sp.push(Edge { from: p, from_start: false, lag: 0.0, launch: false }); }
                }
                None => {
                    unlinked += 1;
                    match p {
                        Some(p) => sp.push(Edge { from: p, from_start: false, lag: (rel(a) - nodes[p].me).max(0.0), launch: true }),
                        None => anchor = rel(a),
                    }
                }
            }
            nodes.push(Node { kind: k, name, lane: stream as u64, ms: rel(a), me: rel(z), dur: rel(z) - rel(a), spreds: sp, epreds: vec![], anchor });
            prev = Some((stream, id));
        }
        // wait edges for blocking APIs
        let dev_sorted: Vec<usize> = { let mut v: Vec<usize> = (0..nodes.len()).filter(|&n| !matches!(nodes[n].kind, Kind::Cpu | Kind::Api)).collect(); v.sort_by(|a, b| nodes[*a].me.partial_cmp(&nodes[*b].me).unwrap()); v };
        for (_, list) in thread_apis.iter() {
            // latest op launched by this thread so far, per stream
            let mut last: BTreeMap<u64, usize> = BTreeMap::new();
            for &ap in list {
                let name = nodes[ap].name.clone();
                if is_blocking(&name) {
                    let mut w: Vec<usize> = vec![];
                    if waits_all(&name) {
                        w.extend(last.values().copied());
                        if last.is_empty() && linked == 0 {
                            // no correlation available: wait for device work that finished inside the call, per stream
                            let (a, z) = (nodes[ap].ms, nodes[ap].me);
                            let mut per: BTreeMap<u64, usize> = BTreeMap::new();
                            let hi = dev_sorted.partition_point(|&n| nodes[n].me <= z + 1.0);
                            for &n in &dev_sorted[..hi] { if nodes[n].me > a && nodes[n].ms < z { per.insert(nodes[n].lane, n); } }
                            w.extend(per.values().copied());
                        }
                    }
                    if let Some(own) = op_by_api.get(&ap) { w.extend(own.iter().copied()); }
                    w.sort_unstable(); w.dedup();
                    let wait_end = w.iter().map(|&n| nodes[n].me).fold(f64::MIN, f64::max);
                    if !w.is_empty() && wait_end > nodes[ap].ms {
                        nodes[ap].dur = (nodes[ap].me - wait_end).max(0.0);
                        nodes[ap].epreds = w;
                    }
                }
                if let Some(own) = op_by_api.get(&ap) { for &o in own { last.insert(nodes[o].lane, o); } }
            }
        }
        Some(Dag { nodes, w0, w1, steps: steps.len(), linked_ops: linked, unlinked_ops: unlinked })
    }

    fn node_dur(&self, n: &Node, c: &Change) -> f64 {
        let mut d = n.dur;
        match n.kind {
            Kind::Cpu => if let Some(x) = c.cpu_scale { d *= x },
            Kind::Api => if let Some((r, x)) = &c.api { if r.is_match(&n.name) { d *= x } },
            Kind::Kernel => if let Some((r, x)) = &c.kernel { if r.is_match(&n.name) { d *= x } },
            Kind::Memcpy => if let Some(x) = c.memcpy_scale { d *= x },
            Kind::Memset => {}
        }
        d
    }

    /// Replay with a change; returns (start, end, start-binding, end-binding) per node.
    /// Binding: Some(edge index) into spreds / epreds, None = own duration / anchor.
    fn replay(&self, c: &Change) -> (Vec<f64>, Vec<f64>, Vec<Option<usize>>, Vec<Option<usize>>) {
        let n = self.nodes.len();
        let mut succ: Vec<Vec<usize>> = vec![vec![]; n];
        let mut indeg = vec![0u32; n];
        for (i, nd) in self.nodes.iter().enumerate() {
            for e in &nd.spreds { succ[e.from].push(i); indeg[i] += 1; }
            if !c.no_sync { for &p in &nd.epreds { succ[p].push(i); indeg[i] += 1; } }
        }
        let (mut st, mut en) = (vec![f64::NAN; n], vec![f64::NAN; n]);
        let (mut sb, mut eb) = (vec![None; n], vec![None; n]);
        let mut q: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut done = 0;
        let mut by_start: Vec<usize> = (0..n).collect();
        by_start.sort_by(|a, b| self.nodes[*a].ms.partial_cmp(&self.nodes[*b].ms).unwrap());
        let mut cursor = 0;
        loop {
            while let Some(i) = q.pop() {
                if !st[i].is_nan() { continue; }
                let nd = &self.nodes[i];
                let mut s0 = nd.anchor;
                let mut b = None;
                for (k, e) in nd.spreds.iter().enumerate() {
                    let base = if e.from_start { st[e.from] } else { en[e.from] };
                    if base.is_nan() { continue; }
                    let lag = if e.launch && c.no_launch_wait { 0.0 } else { e.lag };
                    // with a perfectly fed GPU the launch edge no longer constrains the op
                    if e.launch && c.no_launch_wait && e.from_start { continue; }
                    if base + lag > s0 || b.is_none() && base + lag >= s0 { s0 = base + lag; b = Some(k); }
                }
                let mut e0 = s0 + self.node_dur(nd, c);
                let mut be = None;
                if !c.no_sync {
                    for (k, &p) in nd.epreds.iter().enumerate() {
                        if en[p].is_nan() { continue; }
                        let post = self.node_dur(nd, c);
                        if en[p] + post > e0 { e0 = en[p] + post; be = Some(k); }
                    }
                }
                st[i] = s0; en[i] = e0; sb[i] = b; eb[i] = be;
                done += 1;
                for &j in &succ[i] { if indeg[j] > 0 { indeg[j] -= 1; if indeg[j] == 0 { q.push(j); } } }
            }
            if done >= n { break; }
            // cycle (inconsistent timestamps): release the earliest unfinished node
            while cursor < n && !st[by_start[cursor]].is_nan() { cursor += 1; }
            if cursor >= n { break; }
            let i = by_start[cursor];
            indeg[i] = 0;
            q.push(i);
        }
        (st, en, sb, eb)
    }

    /// Replayed window length (ns) under a change.
    pub fn span(&self, c: &Change) -> f64 {
        let (_, en, _, _) = self.replay(c);
        en.iter().copied().filter(|x| !x.is_nan()).fold(0.0, f64::max)
    }

    pub fn critical_path(&self, s: &Session, top: usize) -> CriticalPath {
        let c = Change::default();
        let (st, en, sb, eb) = self.replay(&c);
        let replay = en.iter().copied().filter(|x| !x.is_nan()).fold(0.0, f64::max);
        let window = (self.w1 - self.w0) as f64;
        let mut contrib: HashMap<(String, String), f64> = HashMap::new();
        let mut add = |k: &str, n: String, t: f64| if t > 0.0 { *contrib.entry((k.into(), n)).or_default() += t; };
        let last = (0..self.nodes.len()).filter(|&i| !en[i].is_nan()).max_by(|a, b| en[*a].partial_cmp(&en[*b]).unwrap());
        let mut cpu_names: HashMap<usize, String> = HashMap::new();
        let mut cur = last.map(|i| (i, true));
        let mut guard = 0usize;
        while let Some((i, at_end)) = cur {
            guard += 1;
            if guard > 4 * self.nodes.len() + 10 { break; }
            let nd = &self.nodes[i];
            if at_end {
                match eb[i] {
                    Some(k) => { add(kind_str(nd.kind), nd.name.clone(), en[i] - en[nd.epreds[k]]); cur = Some((nd.epreds[k], true)); }
                    None => {
                        let label = if nd.kind == Kind::Cpu { cpu_names.entry(i).or_insert_with(|| cpu_label(s, nd, self.w0)).clone() } else { nd.name.clone() };
                        add(kind_str(nd.kind), label, en[i] - st[i]);
                        cur = Some((i, false));
                    }
                }
            } else {
                match sb[i] {
                    Some(k) => {
                        let e = nd.spreds[k];
                        let base = if e.from_start { st[e.from] } else { en[e.from] };
                        let gap = st[i] - base;
                        if e.launch { add(if e.from_start { "launch-latency" } else { "gap" }, if e.from_start { "launch -> start".into() } else { "unexplained device gap".into() }, gap); }
                        cur = Some((e.from, !e.from_start));
                    }
                    None => { add("gap", "window start offset".into(), st[i]); cur = None; }
                }
            }
        }
        let total: f64 = contrib.values().sum::<f64>().max(1.0);
        let mut by_kind: BTreeMap<String, f64> = BTreeMap::new();
        for ((k, _), t) in &contrib { *by_kind.entry(k.clone()).or_default() += t; }
        let by_kind_pct = by_kind.into_iter().map(|(k, t)| (k, (1000.0 * t / total).round() / 10.0)).collect();
        let mut v: Vec<((String, String), f64)> = contrib.into_iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let steps = self.steps.max(1) as f64;
        let top = v.into_iter().take(top).map(|((k, n), t)| PathSeg { kind: k, name: crate::output::clip(&n, 120), us_per_step: (t / steps / 1e3 * 100.0).round() / 100.0, pct: (1000.0 * t / total).round() / 10.0 }).collect();
        CriticalPath {
            window_us: window / 1e3, replay_us: replay / 1e3, replay_error_pct: ((replay - window).abs() / window.max(1.0) * 1000.0).round() / 10.0,
            nodes: self.nodes.len(), linked_ops: self.linked_ops, unlinked_ops: self.unlinked_ops, by_kind_pct, top,
        }
    }
}

fn kind_str(k: Kind) -> &'static str {
    match k { Kind::Cpu => "cpu", Kind::Api => "api", Kind::Kernel => "kernel", Kind::Memcpy => "memcpy", Kind::Memset => "memset" }
}

/// Name a host CPU segment by what the thread was doing (most frequent leaf / Python frame of its samples).
fn cpu_label(s: &Session, nd: &Node, w0: u64) -> String {
    let (a, z) = (w0 + nd.ms as u64, w0 + nd.me as u64);
    let mut m: HashMap<String, usize> = HashMap::new();
    for c in s.cpu.iter().filter(|c| c.thread == nd.lane && c.ts_ns >= a && c.ts_ns < z) { *m.entry(leaf(c)).or_default() += 1; }
    match m.into_iter().max_by_key(|x| x.1) { Some((n, _)) => format!("thread {}: {n}", nd.lane), None => format!("thread {}: host work between CUDA calls", nd.lane) }
}
fn leaf(c: &CpuSample) -> String {
    let py = c.stack.iter().rev().find(|f| f.lang == fta_prof_model::Lang::Python);
    match (c.stack.last(), py) {
        (_, Some(p)) => p.func.clone(),
        (Some(l), None) => format!("{}!{}", l.module, l.func),
        _ => "?".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fta_prof_model::*;
    fn k(name: &str, a: u64, z: u64, corr: u32) -> GpuEvent { GpuEvent { kind: GpuEventKind::Kernel { name: name.into(), grid: [1; 3], block: [1; 3], smem_dyn: 0, regs: 0, graph_node: None }, start_ns: a, end_ns: z, stream: 7, corr_id: corr, ..Default::default() } }
    fn api(name: &str, a: u64, z: u64, corr: u32) -> GpuEvent { GpuEvent { kind: GpuEventKind::Api { name: name.into() }, start_ns: a, end_ns: z, corr_id: corr, thread: Some(1), ..Default::default() } }
    /// step (1000 us): launch gemm, sync (waits gemm 10..400), host work 400..790, launch relu, relu 800..1000
    pub fn session() -> (Session, Vec<(u64, u64)>) {
        let mut s = Session::default();
        let mut steps = vec![];
        for i in 0..10u64 {
            let t = i * 1_000_000;
            let c = (i * 10) as u32 + 1;
            s.gpu.push(api("cudaLaunchKernel", t, t + 5_000, c));
            s.gpu.push(k("gemm", t + 10_000, t + 400_000, c));
            s.gpu.push(api("cudaDeviceSynchronize", t + 5_000, t + 402_000, c + 1));
            s.gpu.push(api("cudaLaunchKernel", t + 790_000, t + 795_000, c + 2));
            s.gpu.push(k("relu", t + 800_000, t + 1_000_000, c + 2));
            steps.push((t, t + 1_000_000));
        }
        (s, steps)
    }
    #[test]
    fn replay_reproduces_and_changes() {
        let (s, steps) = session();
        let d = Dag::build(&s, &steps).unwrap();
        assert_eq!(d.linked_ops, 20);
        let base = d.span(&Change::default());
        assert!((base - 10_000_000.0).abs() < 1.0, "{base}");
        // gemm x0.5: sync returns 195 us earlier, everything after shifts left
        let c = Change { kernel: Some((regex::Regex::new("gemm").unwrap(), 0.5)), ..Default::default() };
        assert!((d.span(&c) - 10.0 * (1_000_000.0 - 195_000.0)).abs() < 10.0, "{}", d.span(&c));
        // relu x0.5: relu is the tail of each step and the next step's host work waits on nothing -> -100 us/step
        // (the next launch is not blocked by relu, so only the very last relu matters)
        let c = Change { kernel: Some((regex::Regex::new("relu").unwrap(), 0.5)), ..Default::default() };
        assert!((d.span(&c) - (10_000_000.0 - 100_000.0)).abs() < 10.0, "{}", d.span(&c));
        // no syncs: the host does not wait for gemm -> each step shrinks by the 397 us wait
        let c = Change { no_sync: true, ..Default::default() };
        assert!(d.span(&c) < 10.0 * 700_000.0, "{}", d.span(&c));
        // halve host work: per step gemm 390 + sync tail 2 + host 194 + launch->relu 10 + relu 200 = 796 us
        // (the inter-step host work now overlaps relu)
        let c = Change { cpu_scale: Some(0.5), ..Default::default() };
        let sp = d.span(&c);
        assert!(sp > 7_900_000.0 && sp < 8_100_000.0, "{sp}");
    }
    /// Inconsistent timestamps (kernels that "start" before their launch call, overlapping syncs) make the
    /// dependency graph cyclic; the scheduler then releases nodes early and later decrements their in-degree
    /// again. That used to underflow (`dag.rs:267`, debug builds panicked on real CUPTI traces).
    #[test]
    fn cyclic_timestamps_do_not_underflow() {
        let mut s = Session::default();
        let mut steps = vec![];
        for i in 0..5u64 {
            let t = i * 1_000_000;
            let c = (i * 10) as u32 + 1;
            s.gpu.push(api("cudaLaunchKernel", t + 50_000, t + 60_000, c));
            s.gpu.push(k("early", t + 10_000, t + 400_000, c)); // starts before its launch
            s.gpu.push(api("cudaDeviceSynchronize", t, t + 900_000, c + 1)); // wraps the launch
            s.gpu.push(api("cudaLaunchKernel", t + 300_000, t + 310_000, c + 2));
            s.gpu.push(k("late", t + 200_000, t + 950_000, c + 2));
            steps.push((t, t + 1_000_000));
        }
        let d = Dag::build(&s, &steps).unwrap();
        for c in [Change::default(), Change { no_sync: true, ..Default::default() }, Change { cpu_scale: Some(0.5), ..Default::default() }] {
            assert!(d.span(&c).is_finite());
        }
        let _ = d.critical_path(&s, 5);
    }
    #[test]
    fn critical_path_attribution() {
        let (s, steps) = session();
        let d = Dag::build(&s, &steps).unwrap();
        let cp = d.critical_path(&s, 10);
        assert!(cp.replay_error_pct < 0.1);
        // per step: gemm 390, host work 388 + launches, relu 200 on the last step only
        let gemm = cp.top.iter().find(|x| x.name == "gemm").unwrap();
        assert!((gemm.us_per_step - 390.0).abs() < 1.0, "{:?}", cp.top);
        assert!(cp.by_kind_pct["cpu"] > 30.0 && cp.by_kind_pct["kernel"] > 30.0, "{:?}", cp.by_kind_pct);
    }
}
