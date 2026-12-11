//! Linux scheduler, allocation and top-down collection (parity with the ETW backend).
//!
//! * `sched:sched_switch` + `sched:sched_waking` tracepoints, system-wide per CPU, sampled on every
//!   event with the user callchain: exact switch-in/out times of the target's threads (run-queue
//!   latency) and the thread that woke each waiting thread with its stack (waker attribution).
//!   Wake-ups raised in hard/soft IRQ context (timers, I/O completion) are recorded as kernel
//!   wake-ups: the interrupted task is not the waker.
//! * `syscalls:sys_enter_mmap` (anonymous mappings) of the target, sampled at exponential byte
//!   intervals (the Linux counterpart of ETW VirtualAlloc: large malloc chunks, arenas, buffers).
//! * Top-down level 1/2 on AMD Zen 4/5 from raw PMC events (dispatch-slot accounting).
//!
//! All of this needs tracepoint access (root or perf_event_paranoid ≤ -1 with tracefs readable).

use std::collections::HashMap;

use crate::linux::{perf_open, PerfAttr, F_EXCL_CALLCHAIN_KERNEL, F_EXCL_HV, F_EXCL_KERNEL, F_INHERIT, F_USE_CLOCKID, SAMPLE_CALLCHAIN, SAMPLE_REGS_USER, SAMPLE_STACK_USER, SAMPLE_TID, SAMPLE_TIME};

/// user stack bytes copied with each wake-up / mmap sample (frame-pointer-less code is unwound by
/// a call-site-validated scan of this copy, like on-CPU samples)
const STACK_COPY: u32 = 4096;

const SAMPLE_RAW: u64 = 1 << 10;
const TYPE_TRACEPOINT: u32 = 2;
const TYPE_RAW: u32 = 4;
/// mean of the exponential byte interval between allocation samples (same as ETW)
pub const ALLOC_MEAN_BYTES: u64 = 256 * 1024;

/// tracepoint id + field offsets from tracefs
pub struct Tp { id: u64, offs: HashMap<String, usize> }

pub fn tracepoint(cat: &str, name: &str) -> Option<Tp> {
    for root in ["/sys/kernel/tracing", "/sys/kernel/debug/tracing"] {
        let dir = format!("{root}/events/{cat}/{name}");
        let Ok(id) = std::fs::read_to_string(format!("{dir}/id")) else { continue };
        let Ok(fmt) = std::fs::read_to_string(format!("{dir}/format")) else { continue };
        let mut offs = HashMap::new();
        for l in fmt.lines() {
            // "field:pid_t prev_pid;	offset:24;	size:4;	signed:1;"
            let Some(f) = l.trim().strip_prefix("field:") else { continue };
            let Some((decl, rest)) = f.split_once(';') else { continue };
            let fname = decl.split_whitespace().last().unwrap_or("").split('[').next().unwrap_or("").to_string();
            let off = rest.split("offset:").nth(1).and_then(|x| x.split(';').next()).and_then(|x| x.trim().parse().ok());
            if let Some(o) = off { offs.insert(fname, o); }
        }
        return Some(Tp { id: id.trim().parse().ok()?, offs });
    }
    None
}

impl Tp {
    fn off(&self, f: &str) -> usize { *self.offs.get(f).unwrap_or(&usize::MAX) }
}

struct Ring { fd: i32, base: *mut u8, size: usize, data_size: u64 }
impl Ring {
    fn open(tp: &Tp, cpu: i32, callchain: bool, pages: usize) -> Result<Self, i32> {
        let stack = callchain;
        let mut a = PerfAttr { type_: TYPE_TRACEPOINT, size: std::mem::size_of::<PerfAttr>() as u32, config: tp.id, ..Default::default() };
        a.sample = 1;
        a.sample_type = SAMPLE_TID | SAMPLE_TIME | SAMPLE_RAW | if callchain { SAMPLE_CALLCHAIN } else { 0 } | if stack { SAMPLE_REGS_USER | SAMPLE_STACK_USER } else { 0 };
        if stack { a.sample_regs_user = (1 << 7) | (1 << 8); a.sample_stack_user = STACK_COPY; }
        a.flags = F_EXCL_CALLCHAIN_KERNEL | F_USE_CLOCKID;
        a.clockid = libc::CLOCK_MONOTONIC;
        a.sample_max_stack = 127;
        let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, &a as *const PerfAttr, -1i32, cpu, -1i32, 8u64) as i32 };
        if fd < 0 { return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0)); }
        let size = 4096 * (1 + pages);
        let base = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
        if base == libc::MAP_FAILED { unsafe { libc::close(fd) }; return Err(-1); }
        Ok(Ring { fd, base: base as *mut u8, size, data_size: (4096 * pages) as u64 })
    }
    /// (pid, tid, time, user ips leaf-first, raw payload, copied user stack); returns lost-record count
    fn drain(&mut self, ips: &mut Vec<u64>, raw: &mut Vec<u8>, stk: &mut Vec<u8>, callchain: bool, mut f: impl FnMut(u32, u32, u64, &[u64], &[u8], &[u8])) -> u64 {
        let mut lost = 0;
        unsafe {
            let head = std::ptr::read_volatile(self.base.add(1024) as *const u64);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            let tail_p = self.base.add(1032) as *mut u64;
            let mut tail = std::ptr::read_volatile(tail_p);
            let data = self.base.add(4096);
            let ds = self.data_size;
            let rd = |off: u64, buf: &mut [u8]| { for (i, b) in buf.iter_mut().enumerate() { *b = *data.add(((off + i as u64) % ds) as usize); } };
            let r64 = |off: u64| { let mut w = [0u8; 8]; rd(off, &mut w); u64::from_le_bytes(w) };
            while tail < head {
                let mut h = [0u8; 8];
                rd(tail, &mut h);
                let ty = u32::from_le_bytes(h[0..4].try_into().unwrap());
                let sz = u16::from_le_bytes(h[6..8].try_into().unwrap()) as u64;
                if sz == 0 { break; }
                if ty == 2 { lost += r64(tail + 16); }
                if ty == 9 {
                    let pt = r64(tail + 8);
                    let (pid, tid) = (pt as u32, (pt >> 32) as u32);
                    let time = r64(tail + 16);
                    let mut o = tail + 24;
                    ips.clear();
                    if callchain {
                        let nr = r64(o).min(256);
                        for i in 0..nr {
                            let ip = r64(o + 8 + i * 8);
                            if ip >= (-4095i64) as u64 || ip == 0 { continue; }
                            ips.push(if ips.is_empty() { ip } else { ip - 1 });
                        }
                        o += 8 + nr * 8;
                    }
                    let mut w4 = [0u8; 4];
                    rd(o, &mut w4);
                    let rs = (u32::from_le_bytes(w4) as usize).min(4096);
                    raw.resize(rs, 0);
                    rd(o + 4, &mut raw[..]);
                    stk.clear();
                    if callchain {
                        // raw: u32 size + data, padded to 8 bytes in total; then REGS_USER, STACK_USER
                        o += 4 + rs as u64;
                        let abi = r64(o);
                        o += if abi != 0 { 24 } else { 8 };
                        let ssize = r64(o).min(STACK_COPY as u64);
                        if ssize > 0 {
                            let dyn_size = r64(o + 8 + ssize).min(ssize) as usize;
                            stk.resize(dyn_size, 0);
                            rd(o + 8, &mut stk[..]);
                        }
                    }
                    f(pid, tid, time, ips, raw, stk);
                }
                tail += sz;
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            std::ptr::write_volatile(tail_p, tail);
        }
        lost
    }
}
impl Drop for Ring {
    fn drop(&mut self) { unsafe { libc::munmap(self.base as *mut _, self.size); libc::close(self.fd); } }
}

#[derive(Clone, Copy)]
pub enum Ev {
    /// (ts, prev tid, prev state (0 = runnable/preempted), next tid)
    Switch(u64, u32, i64, u32),
    /// (ts, wakee tid, waker pid, waker tid, waker stack index or u32::MAX, from IRQ context)
    Waking(u64, u32, u32, u32, u32, bool),
}

pub struct Alloc { pub ts: u64, pub tid: u32, pub ips: Vec<u64>, pub weight: u32 }

pub struct Sched {
    switch: Vec<Ring>,
    waking: Vec<Ring>,
    mmap: Vec<Ring>,
    sw: Tp,
    wk: Tp,
    mm: Option<Tp>,
    pub events: Vec<Ev>,
    /// user stacks of wakers in the target process (indexed by `Ev::Waking` stack index)
    pub waker_stacks: Vec<Vec<u64>>,
    pub allocs: Vec<Alloc>,
    pub alloc_events: u64,
    pub alloc_bytes: u64,
    alloc_next: f64,
    rng: u64,
    pub lost: u64,
    /// all records read (before filtering): switch, waking, mmap
    pub seen: [u64; 3],
    /// tracepoint payload pids are init-namespace pids; perf sample headers are translated to our
    /// namespace (WSL2 runs each distro in its own pid namespace). sched_switch samples carry both
    /// for the switched-out task: global → local map learned from them.
    ns_map: HashMap<u32, u32>,
    stack_ids: HashMap<Vec<u64>, u32>,
    ips: Vec<u64>,
    raw: Vec<u8>,
    stk: Vec<u8>,
}

fn exp_draw(state: &mut u64, mean: f64) -> f64 {
    *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
    let u = ((state.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    -u.ln() * mean
}

impl Sched {
    pub fn open(cpus: usize) -> Result<Sched, String> {
        let sw = tracepoint("sched", "sched_switch").ok_or("tracefs sched_switch not readable (need root / mounted tracefs)")?;
        let wk = tracepoint("sched", "sched_waking").or_else(|| tracepoint("sched", "sched_wakeup")).ok_or("tracefs sched_waking not readable")?;
        let mm = tracepoint("syscalls", "sys_enter_mmap");
        let (mut switch, mut waking, mut mmap) = (vec![], vec![], vec![]);
        for c in 0..cpus as i32 {
            switch.push(Ring::open(&sw, c, false, 128).map_err(|e| format!("perf_event_open(sched_switch, cpu {c}) errno {e}"))?);
            waking.push(Ring::open(&wk, c, true, 128).map_err(|e| format!("perf_event_open(sched_waking, cpu {c}) errno {e}"))?);
            if let Some(m) = &mm { if let Ok(r) = Ring::open(m, c, true, 32) { mmap.push(r); } }
        }
        let mut rng = 0x9E3779B97F4A7C15u64 ^ (crate::now_ns() | 1);
        let alloc_next = exp_draw(&mut rng, ALLOC_MEAN_BYTES as f64);
        Ok(Sched { switch, waking, mmap, sw, wk, mm, events: Vec::with_capacity(1 << 16), waker_stacks: vec![], allocs: vec![], alloc_events: 0, alloc_bytes: 0, alloc_next, rng, lost: 0, seen: [0; 3], ns_map: HashMap::new(), stack_ids: HashMap::new(), ips: Vec::with_capacity(256), raw: Vec::with_capacity(256), stk: Vec::with_capacity(STACK_COPY as usize) })
    }

    pub fn alloc_supported(&self) -> bool { !self.mmap.is_empty() }

    /// Pull pending events; keep those touching `is_target(tid)` threads of process `pid`.
    /// `unwind(callchain ips, copied stack)` → better user stack (frame-pointer-less code)
    pub fn drain(&mut self, pid: u32, is_target: &dyn Fn(u32) -> bool, unwind: &mut dyn FnMut(&[u64], &[u8]) -> Vec<u64>) {
        let (o_prev, o_state, o_next) = (self.sw.off("prev_pid"), self.sw.off("prev_state"), self.sw.off("next_pid"));
        let o_wpid = self.wk.off("pid");
        let (o_len, o_flags) = self.mm.as_ref().map(|m| (m.off("len"), m.off("flags"))).unwrap_or((usize::MAX, usize::MAX));
        let rd32 = |r: &[u8], o: usize| -> u32 { r.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0) };
        let rd64 = |r: &[u8], o: usize| -> u64 { r.get(o..o + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).unwrap_or(0) };
        let (ips, raw, stkb) = (&mut self.ips, &mut self.raw, &mut self.stk);
        // per-CPU rings deliver out of order across CPUs: learn the namespace map from every
        // switch first, then translate
        let mut sw_raw: Vec<(u64, u32, u32, i64, u32)> = vec![]; // (ts, prev local, prev global, state, next global)
        for r in self.switch.iter_mut() {
            let seen = &mut self.seen;
            let map = &mut self.ns_map;
            self.lost += r.drain(ips, raw, stkb, false, |_, tid, ts, _, d, _| {
                seen[0] += 1;
                let (pg, ng) = (rd32(d, o_prev), rd32(d, o_next));
                if pg != 0 { map.insert(pg, tid); }
                sw_raw.push((ts, tid, pg, rd64(d, o_state) as i64, ng));
            });
        }
        for (ts, pl, pg, st, ng) in sw_raw {
            let nl = if ng == 0 { Some(0) } else { self.ns_map.get(&ng).copied() };
            let pl = if pg == 0 { 0 } else { pl };
            let tgt_n = nl.map(|n| is_target(n)).unwrap_or(false);
            if is_target(pl) || tgt_n {
                self.seen[2] += 1;
                self.events.push(Ev::Switch(ts, pl, st, nl.unwrap_or(u32::MAX)));
            }
        }
        for r in self.waking.iter_mut() {
            let (ev, ws, seen, map, ids) = (&mut self.events, &mut self.waker_stacks, &mut self.seen, &self.ns_map, &mut self.stack_ids);
            self.lost += r.drain(ips, raw, stkb, true, |wp, wt, ts, st, d, sb| {
                seen[1] += 1;
                let Some(&wakee) = map.get(&rd32(d, o_wpid)) else { return };
                if !is_target(wakee) { return; }
                // common_flags: 0x08 hardirq, 0x10 softirq → not woken by the interrupted task
                let irq = d.get(2).map(|f| f & 0x18 != 0).unwrap_or(false);
                let sid = if !irq && wp == pid && !st.is_empty() {
                    let st = unwind(st, sb);
                    *ids.entry(st.clone()).or_insert_with(|| { ws.push(st); (ws.len() - 1) as u32 })
                } else { u32::MAX };
                ev.push(Ev::Waking(ts, wakee, if irq { 0 } else { wp }, if irq { 0 } else { wt }, sid, irq));
            });
        }
        for r in self.mmap.iter_mut() {
            let (allocs, ae, ab, next, rng) = (&mut self.allocs, &mut self.alloc_events, &mut self.alloc_bytes, &mut self.alloc_next, &mut self.rng);
            self.lost += r.drain(ips, raw, stkb, true, |sp, st, ts, ipv, d, sb| {
                if sp != pid { return; }
                // anonymous, private mappings only (MAP_ANONYMOUS = 0x20): memory, not files
                if rd64(d, o_flags) & 0x20 == 0 { return; }
                let len = rd64(d, o_len);
                *ae += 1;
                *ab += len;
                let mut n = 0u32;
                while *ab as f64 >= *next { n += 1; *next += exp_draw(rng, ALLOC_MEAN_BYTES as f64); }
                if n > 0 { allocs.push(Alloc { ts, tid: st, ips: unwind(ipv, sb), weight: n }); }
            });
        }
    }
}

// ---------------- top-down (AMD Zen 4 / Zen 5) ----------------

/// AMD raw config: event[7:0] | umask << 8 | cmask << 24 | event[11:8] << 32
const fn amd(ev: u64, umask: u64, cmask: u64) -> u64 { (ev & 0xff) | (umask << 8) | (cmask << 24) | (((ev >> 8) & 0xf) << 32) }

/// (name, raw config); names follow the AMD PPR / perf `amdzen5` event names
pub const ZEN_TOPDOWN: [(&str, u64); 11] = [
    ("ls_not_halted_cyc", amd(0x76, 0, 0)),
    ("ex_ret_ops", amd(0xc1, 0, 0)),
    ("de_src_op_disp.all", amd(0xaa, 0x07, 0)),
    ("de_no_dispatch_per_slot.no_ops_from_frontend", amd(0x1a0, 0x01, 0)),
    ("de_no_dispatch_per_slot.no_ops_from_frontend.cmask_width", 0), // filled with cmask = width
    ("de_no_dispatch_per_slot.backend_stalls", amd(0x1a0, 0x1e, 0)),
    ("de_no_dispatch_per_slot.smt_contention", amd(0x1a0, 0x60, 0)),
    ("ex_ret_brn_misp", amd(0xc3, 0, 0)),
    ("resyncs_or_nc_redirects", amd(0x96, 0, 0)),
    ("ex_no_retire.not_complete", amd(0xd6, 0x02, 0)),
    ("ex_no_retire.load_not_complete", amd(0xd6, 0xa2, 0)),
];

/// AMD family 0x19 (Zen 3/4: 6 dispatch slots) or 0x1a (Zen 5: 8 slots); None = not AMD Zen 4+
pub fn zen_width() -> Option<(u64, String)> {
    let c = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let get = |k: &str| c.lines().find(|l| l.starts_with(k)).and_then(|l| l.split(':').nth(1)).map(|s| s.trim().to_string());
    if get("vendor_id")? != "AuthenticAMD" { return None; }
    let fam: u32 = get("cpu family")?.parse().ok()?;
    let model = get("model name").unwrap_or_default();
    match fam { 0x1a => Some((8, model)), 0x19 => Some((6, model)), _ => None }
}

pub struct TopDown { width: u64, fds: Vec<Vec<i32>> }

impl TopDown {
    pub fn new(width: u64) -> Self { TopDown { width, fds: vec![] } }
    /// open the event set on one thread (inherit: threads it creates are counted too)
    pub fn add_thread(&mut self, tid: i32) {
        let mut v = vec![];
        for (i, (_, cfg)) in ZEN_TOPDOWN.iter().enumerate() {
            let cfg = if i == 4 { amd(0x1a0, 0x01, self.width) } else { *cfg };
            let mut a = PerfAttr { type_: TYPE_RAW, size: std::mem::size_of::<PerfAttr>() as u32, config: cfg, flags: F_EXCL_KERNEL | F_EXCL_HV | F_INHERIT, ..Default::default() };
            a.read_format = 1 | 2; // TOTAL_TIME_ENABLED | TOTAL_TIME_RUNNING (multiplexing scale)
            v.push(perf_open(&a, tid));
        }
        self.fds.push(v);
    }
    /// summed, multiplex-scaled counts per event; None when no counter opened
    pub fn read(&self) -> Option<Vec<f64>> {
        let mut tot = vec![0f64; ZEN_TOPDOWN.len()];
        let mut any = false;
        for v in &self.fds {
            for (i, &fd) in v.iter().enumerate() {
                if fd < 0 { continue; }
                let mut b = [0u64; 3];
                if unsafe { libc::read(fd, b.as_mut_ptr() as *mut _, 24) } == 24 && b[2] > 0 {
                    tot[i] += b[0] as f64 * b[1] as f64 / b[2] as f64;
                    any = true;
                }
            }
        }
        any.then_some(tot)
    }
    /// level 1 + level 2 fractions of dispatch slots (AMD pipeline-utilization method)
    pub fn metrics(&self, c: &[f64]) -> Vec<(String, f64)> {
        let slots = self.width as f64 * c[0];
        if slots <= 0.0 { return vec![]; }
        let retiring = c[1] / slots;
        let frontend = c[3] / slots;
        let backend = c[5] / slots;
        let smt = c[6] / slots;
        let bad_spec = ((c[2] - c[1]) / slots).max(0.0);
        let fe_latency = (self.width as f64 * c[4] / slots).min(frontend);
        let misp_share = if c[7] + c[8] > 0.0 { c[7] / (c[7] + c[8]) } else { 0.0 };
        let mem_share = if c[9] > 0.0 { (c[10] / c[9]).min(1.0) } else { 0.0 };
        vec![
            ("l1.retiring".into(), retiring),
            ("l1.frontend_bound".into(), frontend),
            ("l1.backend_bound".into(), backend),
            ("l1.bad_speculation".into(), bad_spec),
            ("l1.smt_contention".into(), smt),
            ("l2.frontend_latency".into(), fe_latency),
            ("l2.frontend_bandwidth".into(), frontend - fe_latency),
            ("l2.bad_speculation_mispredicts".into(), bad_spec * misp_share),
            ("l2.bad_speculation_pipeline_restarts".into(), bad_spec * (1.0 - misp_share)),
            ("l2.backend_memory".into(), backend * mem_share),
            ("l2.backend_cpu".into(), backend * (1.0 - mem_share)),
        ]
    }
}
impl Drop for TopDown {
    fn drop(&mut self) { for v in &self.fds { for &fd in v { if fd >= 0 { unsafe { libc::close(fd) }; } } } }
}
