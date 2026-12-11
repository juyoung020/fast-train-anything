//! Linux backend.
//!
//! * On-CPU stacks: `perf_event_open(PERF_COUNT_SW_CPU_CLOCK, freq=hz, PERF_SAMPLE_TID|TIME|CALLCHAIN,
//!   exclude_kernel)` per thread, read from our own mmap ring parser (works at perf_event_paranoid ≤ 2
//!   for our own children / same-uid processes).
//! * Off-CPU stacks: `PERF_COUNT_SW_CONTEXT_SWITCHES` (period 1) per thread — the user callchain at the
//!   moment the thread blocked, reused for every tick it stays blocked.
//! * Thread states each tick from `/proc/<pid>/task/<tid>/stat` (+ `syscall` number → wait hint);
//!   page faults from minflt/majflt; voluntary/involuntary switches from `status`.
//! * PMU: counting perf events (cycles, instructions, cache-misses, branch-misses) → IPC.
//! * Fallback without perf: /proc states + Python frames only (stacks of native code unavailable).
//! * Symbols: our own ELF .symtab/.dynsym reader; CPython runtime via the `_PyRuntime` symbol.

use crate::classify::{is_interpreter_module, OsWait};
use crate::pyframes::{Mem, PyReader};
use crate::ring::{self, SampleRing};
use crate::symbols::{FrameInfo, FrameTable};
use crate::{should_stop, AllocInfo, Backend, Cfg, Collected, CpuReport, PmuCounters, PythonInfo, Target, WakerInfo};
use crate::linux_sched::{Ev, Sched, TopDown};
use std::collections::{BTreeMap, HashSet};
use fta_prof_model as model;
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub struct ProcMem(pub i32);
impl Mem for ProcMem {
    fn read(&self, addr: u64, buf: &mut [u8]) -> bool {
        let local = libc::iovec { iov_base: buf.as_mut_ptr() as *mut _, iov_len: buf.len() };
        let remote = libc::iovec { iov_base: addr as *mut _, iov_len: buf.len() };
        unsafe { libc::process_vm_readv(self.0, &local, 1, &remote, 1, 0) == buf.len() as isize }
    }
}

// ---------------- perf_event_open ----------------
#[repr(C)]
#[derive(Default)]
pub(crate) struct PerfAttr {
    pub(crate) type_: u32,
    pub(crate) size: u32,
    pub(crate) config: u64,
    pub(crate) sample: u64,
    pub(crate) sample_type: u64,
    pub(crate) read_format: u64,
    pub(crate) flags: u64,
    pub(crate) wakeup: u32,
    pub(crate) bp_type: u32,
    pub(crate) config1: u64,
    pub(crate) config2: u64,
    pub(crate) branch_sample_type: u64,
    pub(crate) sample_regs_user: u64,
    pub(crate) sample_stack_user: u32,
    pub(crate) clockid: i32,
    pub(crate) sample_regs_intr: u64,
    pub(crate) aux_watermark: u32,
    pub(crate) sample_max_stack: u16,
    pub(crate) reserved: u16,
}
pub(crate) const F_DISABLED: u64 = 1 << 0;
pub(crate) const F_INHERIT: u64 = 1 << 1;
pub(crate) const F_EXCL_KERNEL: u64 = 1 << 5;
pub(crate) const F_EXCL_HV: u64 = 1 << 6;
pub(crate) const F_FREQ: u64 = 1 << 10;
pub(crate) const F_EXCL_CALLCHAIN_KERNEL: u64 = 1 << 21;
pub(crate) const F_USE_CLOCKID: u64 = 1 << 25;
pub(crate) const SAMPLE_TID: u64 = 1 << 1;
pub(crate) const SAMPLE_TIME: u64 = 1 << 2;
pub(crate) const SAMPLE_CALLCHAIN: u64 = 1 << 5;
pub(crate) const SAMPLE_REGS_USER: u64 = 1 << 12;
pub(crate) const SAMPLE_STACK_USER: u64 = 1 << 13;
/// bytes of user stack copied per on-CPU sample (for frame-pointer-less code)
const STACK_COPY: usize = 8192;

pub(crate) fn perf_open(a: &PerfAttr, tid: i32) -> i32 {
    unsafe { libc::syscall(libc::SYS_perf_event_open, a as *const PerfAttr, tid, -1i32, -1i32, 8u64 /* PERF_FLAG_FD_CLOEXEC */) as i32 }
}

struct PerfRing { fd: i32, base: *mut u8, size: usize, data_size: u64 }
impl PerfRing {
    fn open(tid: i32, cfg_sw: u64, freq: Option<u64>, pages: usize) -> Option<Self> {
        let mut a = PerfAttr { type_: 1 /*SOFTWARE*/, size: std::mem::size_of::<PerfAttr>() as u32, config: cfg_sw, ..Default::default() };
        a.sample_type = SAMPLE_TID | SAMPLE_TIME | SAMPLE_CALLCHAIN | SAMPLE_REGS_USER | SAMPLE_STACK_USER;
        a.sample_regs_user = (1 << 7) | (1 << 8); // x86-64 SP, IP
        a.sample_stack_user = STACK_COPY as u32;
        a.flags = F_EXCL_KERNEL | F_EXCL_HV | F_EXCL_CALLCHAIN_KERNEL | F_USE_CLOCKID;
        a.clockid = libc::CLOCK_MONOTONIC;
        match freq { Some(f) => { a.flags |= F_FREQ; a.sample = f; } None => a.sample = 1 }
        a.sample_max_stack = 127;
        let fd = perf_open(&a, tid);
        if fd < 0 { return None; }
        let page = 4096usize;
        let size = page * (1 + pages);
        let base = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
        if base == libc::MAP_FAILED { unsafe { libc::close(fd) }; return None; }
        Some(PerfRing { fd, base: base as *mut u8, size, data_size: (page * pages) as u64 })
    }
    /// Visit every SAMPLE record: (tid, time, user ips leaf-first).
    /// Visit every SAMPLE record: (tid, time, user ips leaf-first, copied user stack, user sp).
    fn drain(&mut self, scratch: &mut Vec<u64>, stack: &mut Vec<u8>, mut f: impl FnMut(u32, u64, &[u64], &[u8], u64)) {
        unsafe {
            let head_p = self.base.add(1024) as *const u64;
            let tail_p = self.base.add(1032) as *mut u64;
            let head = std::ptr::read_volatile(head_p);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            let mut tail = std::ptr::read_volatile(tail_p);
            let data = self.base.add(4096);
            let rd = |off: u64, buf: &mut [u8]| {
                for (i, b) in buf.iter_mut().enumerate() { *b = *data.add(((off + i as u64) % self.data_size) as usize); }
            };
            while tail < head {
                let mut h = [0u8; 8];
                rd(tail, &mut h);
                let ty = u32::from_le_bytes(h[0..4].try_into().unwrap());
                let sz = u16::from_le_bytes(h[6..8].try_into().unwrap()) as u64;
                if sz == 0 { break; }
                if ty == 9 && sz >= 8 + 24 {
                    let mut b = [0u8; 24];
                    rd(tail + 8, &mut b);
                    let tid = u32::from_le_bytes(b[4..8].try_into().unwrap());
                    let time = u64::from_le_bytes(b[8..16].try_into().unwrap());
                    let nr = (u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize).min(256);
                    scratch.clear();
                    let mut w = [0u8; 8];
                    for i in 0..nr {
                        rd(tail + 32 + i as u64 * 8, &mut w);
                        let ip = u64::from_le_bytes(w);
                        if ip >= (-4095i64) as u64 || ip == 0 { continue; } // PERF_CONTEXT_* markers
                        scratch.push(if scratch.is_empty() { ip } else { ip - 1 });
                    }
                    // REGS_USER: abi, sp, ip (mask bit order) ; STACK_USER: size, data[size], dyn_size
                    let mut o = tail + 32 + nr as u64 * 8;
                    let mut r = [0u8; 24];
                    rd(o, &mut r);
                    let abi = u64::from_le_bytes(r[0..8].try_into().unwrap());
                    let mut sp = 0;
                    if abi != 0 { sp = u64::from_le_bytes(r[8..16].try_into().unwrap()); o += 24; } else { o += 8; }
                    let mut w8 = [0u8; 8];
                    rd(o, &mut w8);
                    let ssize = u64::from_le_bytes(w8).min(STACK_COPY as u64) as usize;
                    stack.clear();
                    if ssize > 0 {
                        let mut d = [0u8; 8];
                        rd(o + 8 + ssize as u64, &mut d);
                        let dyn_size = (u64::from_le_bytes(d) as usize).min(ssize);
                        stack.resize(dyn_size, 0);
                        rd(o + 8, &mut stack[..]);
                    }
                    f(tid, time, scratch, stack, sp);
                }
                tail += sz;
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            std::ptr::write_volatile(tail_p, tail);
        }
    }
}
impl Drop for PerfRing {
    fn drop(&mut self) { unsafe { libc::munmap(self.base as *mut _, self.size); libc::close(self.fd); } }
}

fn pmu_counter(tid: i32, ty: u32, config: u64) -> i32 {
    let a = PerfAttr { type_: ty, size: std::mem::size_of::<PerfAttr>() as u32, config, flags: F_EXCL_KERNEL | F_EXCL_HV | F_INHERIT, ..Default::default() };
    let _ = F_DISABLED;
    perf_open(&a, tid)
}

// ---------------- ELF symbols ----------------
struct ElfSyms { loads: Vec<(u64, u64, u64)>, syms: Vec<(u64, u64, String)> } // (p_offset, p_vaddr, p_filesz)

fn elf_load(path: &str) -> Option<ElfSyms> {
    let d = std::fs::read(path).ok()?;
    if d.len() < 64 || &d[..4] != b"\x7fELF" || d[4] != 2 { return None; }
    let u16a = |o: usize| u16::from_le_bytes(d[o..o + 2].try_into().unwrap());
    let u32a = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    let u64a = |o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
    let (phoff, shoff) = (u64a(32) as usize, u64a(40) as usize);
    let (phnum, shentsize, shnum) = (u16a(56) as usize, u16a(58) as usize, u16a(60) as usize);
    let mut loads = vec![];
    for i in 0..phnum {
        let o = phoff + i * 56;
        if o + 56 > d.len() { break; }
        if u32a(o) == 1 { loads.push((u64a(o + 8), u64a(o + 16), u64a(o + 32))); }
    }
    let mut syms = vec![];
    for i in 0..shnum {
        let o = shoff + i * shentsize;
        if o + 64 > d.len() { break; }
        let ty = u32a(o + 4);
        if ty != 2 && ty != 11 { continue; } // SYMTAB / DYNSYM
        let (off, size, link, ent) = (u64a(o + 24) as usize, u64a(o + 32) as usize, u32a(o + 40) as usize, u64a(o + 56) as usize);
        let so = shoff + link * shentsize;
        if so + 64 > d.len() || ent == 0 { continue; }
        let stroff = u64a(so + 24) as usize;
        for k in 0..size / ent {
            let e = off + k * ent;
            if e + 24 > d.len() { break; }
            let name_off = u32a(e) as usize;
            let info = d[e + 4];
            let value = u64a(e + 8);
            let sz = u64a(e + 16);
            if info & 0xf != 2 && !(info & 0xf == 1 && sz > 0) || value == 0 { continue; } // FUNC (or sized OBJECT, e.g. _PyRuntime)
            let s = &d[(stroff + name_off).min(d.len())..];
            let n = s.iter().position(|&b| b == 0).unwrap_or(0);
            syms.push((value, sz, crate::pdb::demangle(&String::from_utf8_lossy(&s[..n]))));
        }
    }
    syms.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    syms.dedup_by_key(|s| s.0);
    Some(ElfSyms { loads, syms })
}

struct Map { start: u64, end: u64, off: u64, path: String, is_interp: bool }
struct Modules { maps: Vec<Map>, elf: HashMap<String, Option<ElfSyms>> }

impl Modules {
    fn refresh(&mut self, pid: u32) {
        // keep the previous snapshot if the process is gone (symbolisation after exit)
        let Ok(s) = std::fs::read_to_string(format!("/proc/{pid}/maps")) else { return };
        if s.is_empty() { return; }
        self.maps.clear();
        for l in s.lines() {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.len() < 6 || !f[1].contains('x') { continue; }
            let (a, b) = f[0].split_once('-').unwrap();
            let path = f[5..].join(" ");
            let short = path.rsplit('/').next().unwrap_or(&path).to_string();
            self.maps.push(Map { start: u64::from_str_radix(a, 16).unwrap_or(0), end: u64::from_str_radix(b, 16).unwrap_or(0), off: u64::from_str_radix(f[2], 16).unwrap_or(0), is_interp: is_interpreter_module(&short), path });
        }
        self.maps.sort_by_key(|m| m.start);
    }
    fn find(&self, a: u64) -> Option<&Map> {
        let i = self.maps.partition_point(|m| m.start <= a);
        if i == 0 { return None; }
        let m = &self.maps[i - 1];
        if a < m.end { Some(m) } else { None }
    }
    fn symbolize(&mut self, a: u64) -> FrameInfo {
        let Some(m) = self.find(a) else { return FrameInfo::new("?".into(), format!("{a:#x}"), None, None, model::Lang::Native) };
        let (path, file_off) = (m.path.clone(), a - m.start + m.off);
        let short = path.rsplit('/').next().unwrap_or(&path).to_string();
        let e = self.elf.entry(path.clone()).or_insert_with(|| elf_load(&path));
        let vaddr = e.as_ref().and_then(|e| e.loads.iter().find(|(po, _, fs)| file_off >= *po && file_off < po + fs).map(|(po, pv, _)| file_off - po + pv));
        let func = e.as_ref().and_then(|e| {
            let (po, pv, _) = e.loads.iter().find(|(po, _, fs)| file_off >= *po && file_off < po + fs)?;
            let v = file_off - po + pv;
            let i = e.syms.partition_point(|s| s.0 <= v);
            if i == 0 { return None; }
            let s = &e.syms[i - 1];
            if s.1 == 0 || v < s.0 + s.1 { Some(s.2.clone()) } else { None }
        }).unwrap_or_else(|| format!("+{file_off:#x}"));
        let lang = if func.contains("::") { model::Lang::Rust } else { model::Lang::Native };
        FrameInfo::new(short, func, None, None, lang).with_image(path, vaddr.unwrap_or(file_off))
    }
    /// Runtime address of an ELF symbol in a mapped module.
    fn symbol_addr(&mut self, path: &str, name: &str) -> Option<u64> {
        let e = self.elf.entry(path.to_string()).or_insert_with(|| elf_load(path)).as_ref()?;
        let v = e.syms.iter().find(|s| s.2 == name)?.0;
        // load bias from any executable mapping of the file: its file offset lies in one PT_LOAD
        // whose p_vaddr↔p_offset delta gives the bias (p_vaddr - p_offset differs between segments
        // with -z separate-code / static binaries)
        let m = self.maps.iter().filter(|m| m.path == path).min_by_key(|m| m.start)?;
        let (po, pv, _) = *e.loads.iter().find(|(po, _, fs)| m.off >= *po && m.off < po + fs.max(&1))?;
        let bias = m.start.wrapping_sub(m.off - po + pv);
        Some(bias.wrapping_add(v))
    }
}

fn wait_hint(state: u8, syscall_nr: i64) -> OsWait {
    if state == b'D' { return OsWait::Io; }
    match syscall_nr {
        35 | 230 => OsWait::Sleep,               // nanosleep / clock_nanosleep
        202 => OsWait::Object,                   // futex
        0 | 7 | 17 | 19 | 23 | 45 | 47 | 232 | 270 | 271 | 281 | 288 | 43 => OsWait::Io, // read/poll/pread/readv/select/recv*/epoll/pselect/ppoll/accept
        _ => OsWait::Unknown,
    }
}

struct Thr { cpu_ring: Option<PerfRing>, last_sc: (i64, u64), cs: u64, blocked: Vec<u32>, last_ran_tick: u64, name: String }

pub fn collect(cfg: &Cfg) -> Result<Collected, String> {
    let mut child = None;
    let pid = match &cfg.target {
        Target::Attach(p) => *p,
        Target::Spawn(cmd) => {
            if cmd.is_empty() { return Err("empty command".into()); }
            let mut c = std::process::Command::new(&cmd[0]);
            c.args(&cmd[1..]);
            for (k, v) in &cfg.env { c.env(k, v); }
            let ch = c.spawn().map_err(|e| format!("spawn: {e}"))?;
            let p = ch.id();
            child = Some(ch);
            p
        }
    };
    let mem = ProcMem(pid as i32);
    let hz = cfg.hz.clamp(10, 4000);
    let period = Duration::from_nanos(1_000_000_000 / hz as u64);
    let cores = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
    let paranoid = std::fs::read_to_string("/proc/sys/kernel/perf_event_paranoid").unwrap_or_default().trim().to_string();
    let mut rep = CpuReport { pid, cores, hz_requested: hz, ..Default::default() };
    let mut ring = SampleRing::new(cfg.max_samples, cfg.max_frames);
    let mut frames = FrameTable::new();
    let mut mods = Modules { maps: vec![], elf: HashMap::new() };
    let mut threads: HashMap<u32, Thr> = HashMap::new();
    let mut thread_names = HashMap::new();
    let mut thread_cswitch: HashMap<u32, u64> = HashMap::new();
    let mut perf_ok = None::<bool>;
    let mut pmu_fds: Vec<(u32, i32)> = vec![];
    let mut py: Option<PyReader> = None;
    let mut pyinfo = PythonInfo { reason: "no CPython interpreter module seen".into(), ..Default::default() };
    let mut py_tried = Instant::now() - Duration::from_secs(1);
    let mut scratch = Vec::with_capacity(256);
    let mut scanned: Vec<u64> = Vec::with_capacity(256);
    let mut stackbuf: Vec<u8> = Vec::with_capacity(STACK_COPY);
    let mut call_cache: HashMap<u64, bool> = HashMap::new();
    let mut ids: Vec<u32> = Vec::with_capacity(cfg.max_frames);
    let mut pyst = Vec::with_capacity(cfg.max_frames);
    let mut tids: Vec<u32> = Vec::with_capacity(256);
    let mut statbuf = String::with_capacity(1024);
    // best effort: keep the sampler ahead of an oversubscribed target (needs CAP_SYS_NICE / root)
    unsafe { libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as u32, -10) };
    let t0 = Instant::now();
    let t0_ns = crate::now_ns();
    let (mut first_flt, mut last_flt) = (HashMap::<u32, u64>::new(), HashMap::<u32, u64>::new());
    let (mut runnable_sum, mut tick) = (0u64, 0u64);
    let mut sampler_ns = 0u64;
    let mut next = Instant::now();
    let mut last_maps = Instant::now() - Duration::from_secs(1);
    // scheduler / allocation tracepoints (system-wide per CPU; root)
    let mut sched = match Sched::open(cores as usize) { Ok(s) => Some(s), Err(e) => { rep.offcpu.reason = format!("sched tracepoints unavailable: {e}"); None } };
    let mut topdown = match (cfg.pmu, crate::linux_sched::zen_width()) {
        (true, Some((w, _))) => Some(TopDown::new(w)),
        _ => None,
    };
    let mut tidset: HashSet<u32> = HashSet::new();
    let mut alloc_done = 0usize;
    let mut alloc_stacks: HashMap<Vec<u32>, u64> = HashMap::new();
    let mut py_tids: HashSet<u32> = HashSet::new();

    loop {
        if should_stop(cfg) { break; }
        if let Some(d) = cfg.duration { if t0.elapsed() >= d { break; } }
        if let Some(ch) = child.as_mut() { if let Ok(Some(_)) = ch.try_wait() { break; } }
        next += period;
        let now = Instant::now();
        if next > now { std::thread::sleep(next - now); } else if now - next > period * 50 { next = now; }
        let ts_start = Instant::now();
        // threads
        tids.clear();
        let Ok(rd) = std::fs::read_dir(format!("/proc/{pid}/task")) else { break };
        for e in rd.flatten() { if let Ok(t) = e.file_name().to_string_lossy().parse::<u32>() { tids.push(t); } }
        if tids.is_empty() { break; }
        if last_maps.elapsed() > Duration::from_millis(if py.is_none() { 100 } else { 1000 }) { mods.refresh(pid); last_maps = Instant::now(); }
        if cfg.python && py.is_none() && py_tried.elapsed() > Duration::from_millis(100) {
            py_tried = Instant::now();
            let cands: Vec<String> = mods.maps.iter().filter(|m| m.is_interp).map(|m| m.path.clone()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
            for p in cands {
                pyinfo.detected = true;
                match mods.symbol_addr(&p, "_PyRuntime") {
                    Some(a) => match PyReader::new(&mem, a) {
                        Ok(r) => { pyinfo.version = r.version(); pyinfo.frames_recovered = true; pyinfo.reason = format!("_Py_DebugOffsets via _PyRuntime in {p}"); py = Some(r); break; }
                        Err(e) => pyinfo.reason = format!("{p}: {e} — interpreter/native/CUDA split only"),
                    },
                    None => pyinfo.reason = format!("{p}: _PyRuntime symbol not found"),
                }
            }
        }
        if let Some(r) = py.as_mut() {
            if tick % 50 == 0 || tids.iter().any(|t| !threads.contains_key(t)) {
                r.refresh_threads(&mem);
                py_tids = r.thread_ids().into_iter().collect();
            }
        }
        // GIL owner at this tick (one read)
        let gil_now = py.as_ref().and_then(|r| r.gil_holder(&mem));
        let gil_of = |tid: u32| -> u8 { match gil_now { Some(h) if py_tids.contains(&tid) => if h == tid { ring::GIL_HELD } else { ring::GIL_NOT_HELD }, _ => ring::GIL_UNKNOWN } };
        tidset.extend(tids.iter().copied());
        if let Some(sc) = sched.as_mut() {
            sc.drain(pid, &|t| tidset.contains(&t), &mut |ips, stk| unwind_copy(&mem, &mods, ips, stk, &mut call_cache, cfg.max_frames));
            for a in &sc.allocs[alloc_done..] {
                build_stack(&mut frames, &mut mods, &mem, py.as_mut(), a.tid, &a.ips, &mut pyst, &mut ids, cfg.max_frames);
                *alloc_stacks.entry(ids.clone()).or_default() += a.weight as u64;
            }
            alloc_done = sc.allocs.len();
        }

        let mut runnable = 0u32;
        for &tid in tids.iter() {
            let thr = threads.entry(tid).or_insert_with(|| {
                let cpu_ring = PerfRing::open(tid as i32, 0 /*CPU_CLOCK*/, Some(hz as u64), 256);
                if perf_ok.is_none() { perf_ok = Some(cpu_ring.is_some()); }
                if cfg.pmu {
                    for (ty, c) in [(0u32, 0u64), (0, 1), (0, 3), (0, 5)] { pmu_fds.push(((c as u32), pmu_counter(tid as i32, ty, c))); }
                }
                if let Some(td) = topdown.as_mut() { td.add_thread(tid as i32); }
                let name = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/comm")).unwrap_or_default().trim().to_string();
                Thr { cpu_ring, last_sc: (i64::MIN, 0), cs: 0, blocked: Vec::with_capacity(cfg.max_frames), last_ran_tick: u64::MAX, name }
            });
            // on-CPU samples since last tick
            let mut ran = false;
            if let Some(r) = thr.cpu_ring.as_mut() {
                r.drain(&mut scratch, &mut stackbuf, |t, time, ips, stk, _sp| {
                    ran = true;
                    // frame-pointer chain broken (no FPs)? → call-site-validated scan of the copied stack
                    // Frame-pointer chain vs. call-site-validated scan of the copied stack: the first return
                    // address above sp is the leaf's true caller; if the FP chain disagrees, the leaf (or a
                    // caller) has no frame pointer and the chain skipped frames → use the scan.
                    let ips: &[u64] = if !stk.is_empty() {
                        scanned.clear();
                        if let Some(&leaf) = ips.first() { scanned.push(leaf); }
                        scan_words(&mem, &mods, stk, &mut scanned, &mut call_cache, cfg.max_frames);
                        let fp_ok = ips.len() >= 3 && scanned.len() >= 2 && ips[1] == scanned[1];
                        if fp_ok || scanned.len() < 2 { ips } else { &scanned }
                    } else { ips };
                    build_stack(&mut frames, &mut mods, &mem, py.as_mut(), t, ips, &mut pyst, &mut ids, cfg.max_frames);
                    ring.push(time, t, ring::ST_RUNNING, 0, &ids);
                    ring.annotate_last(gil_of(t), ring::NO_WAKER);
                });
            }
            if ran { thr.last_ran_tick = tick; runnable += 1; }
            // scheduler state
            statbuf.clear();
            if let Ok(mut f) = std::fs::File::open(format!("/proc/{pid}/task/{tid}/stat")) { use std::io::Read; let _ = f.read_to_string(&mut statbuf); }
            let Some(rp) = statbuf.rfind(')') else { continue };
            let fields: Vec<&str> = statbuf[rp + 2..].split(' ').collect();
            let st = fields.first().and_then(|s| s.bytes().next()).unwrap_or(b'?');
            let flt = fields.get(7).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0) + fields.get(9).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            first_flt.entry(tid).or_insert(flt);
            last_flt.insert(tid, flt);
            if tick % 64 == 3 {
                // names set by the thread after we first saw it
                if let Ok(n) = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/comm")) { let n = n.trim(); if !n.is_empty() { thr.name = n.to_string(); } }
            }
            if tick % 64 == 0 {
                if let Ok(s) = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/status")) {
                    thr.cs = s.lines().filter(|l| l.contains("ctxt_switches")).filter_map(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).sum();
                }
            }
            if st == b'R' {
                if !ran {
                    if thr.last_ran_tick != u64::MAX && tick - thr.last_ran_tick <= 2 { continue; } // on-CPU, perf sample just jittered
                    runnable += 1;
                    if perf_ok == Some(true) {
                        ring.push(crate::now_ns(), tid, ring::ST_READY, 0, &thr.blocked);
                        ring.annotate_last(gil_of(tid), ring::NO_WAKER);
                    } else {
                        ids.clear();
                        if let Some(r) = py.as_mut() { r.stack(&mem, tid, &mut pyst); push_py(&mut frames, r, &mem, &pyst, &mut ids); }
                        ring.push(crate::now_ns(), tid, ring::ST_RUNNING, 0, &ids);
                    }
                }
            } else if !ran {
                // blocked: /proc/<tid>/syscall = "nr a0..a5 sp pc" → leaf pc + call-site-validated stack scan from sp
                let sc = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/syscall")).unwrap_or_default();
                let f: Vec<&str> = sc.split_whitespace().collect();
                let nr = f.first().and_then(|x| x.parse::<i64>().ok()).unwrap_or(-1);
                let hx = |s: Option<&&str>| s.and_then(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
                let (sp, pc) = (hx(f.get(f.len().wrapping_sub(2))), hx(f.last()));
                if (nr, sp) != thr.last_sc || thr.blocked.is_empty() {
                    thr.last_sc = (nr, sp);
                    scan_stack(&mem, &mods, pc, sp, &mut scratch, &mut call_cache, cfg.max_frames);
                    build_stack(&mut frames, &mut mods, &mem, py.as_mut(), tid, &scratch, &mut pyst, &mut ids, cfg.max_frames);
                    thr.blocked.clear();
                    thr.blocked.extend_from_slice(&ids);
                }
                ring.push(crate::now_ns(), tid, ring::ST_WAITING, wait_hint(st, nr).to_u8(), &thr.blocked);
                ring.annotate_last(gil_of(tid), ring::NO_WAKER);
            }
        }
        if runnable > cores { rep.oversubscribed_ticks += 1; }
        rep.max_runnable = rep.max_runnable.max(runnable);
        runnable_sum += runnable as u64;
        tick += 1;
        sampler_ns += ts_start.elapsed().as_nanos() as u64;
    }
    let wall_ns = crate::now_ns() - t0_ns;
    let t_end_ns = t0_ns + wall_ns;
    mods.refresh(pid);
    // ---- scheduler events: run-queue latency + wakers
    let mut wakers: Vec<WakerInfo> = vec![];
    if let Some(sc) = sched.as_mut() {
        sc.drain(pid, &|t| tidset.contains(&t), &mut |ips, stk| unwind_copy(&mem, &mods, ips, stk, &mut call_cache, cfg.max_frames));
        for a in &sc.allocs[alloc_done..] {
            build_stack(&mut frames, &mut mods, &mem, None, a.tid, &a.ips, &mut pyst, &mut ids, cfg.max_frames);
            *alloc_stacks.entry(ids.clone()).or_default() += a.weight as u64;
        }
        // per target thread, time-ordered
        let mut per: HashMap<u32, Vec<Ev>> = HashMap::new();
        for e in &sc.events {
            match *e {
                Ev::Switch(_, p, _, n) => {
                    if tidset.contains(&p) { per.entry(p).or_default().push(*e); }
                    if n != p && tidset.contains(&n) { per.entry(n).or_default().push(*e); }
                }
                Ev::Waking(_, w, ..) => per.entry(w).or_default().push(*e),
            }
        }
        let ts_of = |e: &Ev| match *e { Ev::Switch(t, ..) | Ev::Waking(t, ..) => t };
        let mut runq: Vec<u64> = vec![];
        // wake-ups per thread for waker attribution: (ts, waker index)
        let mut wake_at: HashMap<u32, Vec<(u64, u32)>> = HashMap::new();
        let mut waker_ids: HashMap<(u32, u32, u32), u32> = HashMap::new();
        for (tid, v) in per.iter_mut() {
            v.sort_by_key(|e| ts_of(e));
            let mut ready_at: Option<u64> = None;
            for e in v.iter() {
                match *e {
                    Ev::Waking(ts, _, wp, wt, sid, irq) => {
                        if ready_at.is_none() { ready_at = Some(ts); }
                        let key = if irq { (0, 0, u32::MAX) } else { (wp, wt, sid) };
                        let wi = *waker_ids.entry(key).or_insert_with(|| {
                            let fr = if key.2 == u32::MAX { vec![] } else { sc.waker_stacks[key.2 as usize].iter().take(cfg.max_frames).map(|&a| frames.native_id_deferred(a)).collect() };
                            wakers.push(WakerInfo { pid: key.0, tid: key.1, frames: fr });
                            (wakers.len() - 1) as u32
                        });
                        wake_at.entry(*tid).or_default().push((ts, wi));
                    }
                    Ev::Switch(ts, p, st, n) => {
                        if n == *tid {
                            if let Some(a) = ready_at.take() { if ts >= t0_ns && ts <= t_end_ns { runq.push(ts - a); } }
                        } else if p == *tid {
                            // preempted (still runnable): waits in the run queue from now
                            ready_at = if st == 0 { Some(ts) } else { None };
                        }
                    }
                }
            }
        }
        // the wake-up that ends a waiting sample is the first one after it
        ring.for_each_mut(|s, _| {
            if s.state != ring::ST_WAITING { return; }
            if let Some(v) = wake_at.get(&s.tid) {
                let i = v.partition_point(|x| x.0 <= s.ts_ns);
                if let Some(&(_, wi)) = v.get(i) { s.waker = wi; }
            }
        });
        rep.offcpu.available = true;
        rep.offcpu.reason = format!("sched_switch + sched_waking tracepoints on {cores} CPUs (user callchain of the waking task; IRQ-context wake-ups = kernel); {} lost records", sc.lost);
        let (nsw, nwk) = sc.events.iter().fold((0, 0), |a, e| match e { Ev::Switch(..) => (a.0 + 1, a.1), Ev::Waking(..) => (a.0, a.1 + 1) });
        rep.notes.push(format!("sched: {nsw} switch + {nwk} waking events of target threads (of {:?} read), {} wakers, {} target threads seen", sc.seen, wakers.len(), tidset.len()));
        if !runq.is_empty() {
            runq.sort_unstable();
            let n = runq.len();
            let pct = |q: f64| runq[((n - 1) as f64 * q).round() as usize] as f64 / 1e3;
            rep.offcpu.runq_events = n as u64;
            rep.offcpu.runq_mean_us = runq.iter().sum::<u64>() as f64 / n as f64 / 1e3;
            rep.offcpu.runq_p50_us = pct(0.5);
            rep.offcpu.runq_p99_us = pct(0.99);
            rep.offcpu.runq_max_us = runq[n - 1] as f64 / 1e3;
            let mut h: BTreeMap<u64, u64> = BTreeMap::new();
            for &v in &runq { *h.entry((v / 1000).max(1).next_power_of_two()).or_default() += 1; }
            rep.offcpu.runq_latency_us = h.into_iter().collect();
        }
        rep.alloc = AllocInfo {
            available: sc.alloc_supported(),
            reason: if sc.alloc_supported() { format!("syscalls:sys_enter_mmap (MAP_ANONYMOUS) of the target sampled at exponential byte intervals, mean {} KiB; mmap reserves address space that is committed on first touch; brk growth and small malloc served from existing arenas are not seen", crate::linux_sched::ALLOC_MEAN_BYTES / 1024) } else { "syscalls:sys_enter_mmap tracepoint not available".into() },
            mean_interval_bytes: crate::linux_sched::ALLOC_MEAN_BYTES,
            events: sc.alloc_events,
            bytes: sc.alloc_bytes,
            sampled: sc.allocs.len() as u64,
            folded: vec![],
        };
    } else {
        rep.alloc.reason = "allocation sampling needs the sched/syscalls tracepoints (root)".into();
    }
    frames.resolve_pending(|a| mods.symbolize(a));
    if !alloc_stacks.is_empty() {
        let mut v: Vec<(String, u64)> = alloc_stacks.iter().map(|(ids, w)| {
            let k = if ids.is_empty() { "[unknown]".to_string() } else { ids.iter().rev().map(|&id| frames.label(id)).collect::<Vec<_>>().join(";") };
            (k, w * crate::linux_sched::ALLOC_MEAN_BYTES)
        }).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        rep.alloc.folded = v;
    }
    rep.gil.reason = if py.as_ref().map(|r| r.gil_supported()).unwrap_or(false) { "GIL lock word + last_holder read once per tick".into() } else { "no readable CPython GIL state (no Python, or unsupported build)".into() };
    // context switches from /proc status (voluntary + nonvoluntary), last value seen while alive
    for (tid, t) in &threads {
        // names set after the thread was first seen count too
        let now = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/comm")).map(|s| s.trim().to_string()).unwrap_or_default();
        thread_names.insert(*tid, if now.is_empty() { t.name.clone() } else { now });
        thread_cswitch.insert(*tid, t.cs);
        rep.context_switches += t.cs;
    }
    // PMU
    let mut pmu = PmuCounters::default();
    let mut tot = [0u64; 6];
    let mut any = false;
    for (c, fd) in &pmu_fds {
        if *fd < 0 { continue; }
        let mut v = 0u64;
        if unsafe { libc::read(*fd, &mut v as *mut u64 as *mut _, 8) } == 8 { tot[*c as usize] += v; any = true; }
        unsafe { libc::close(*fd) };
    }
    if any {
        pmu.available = true;
        pmu.reason = "perf_event counting (user-space only, exclude_kernel)".into();
        pmu.cycles = Some(tot[0]);
        pmu.instructions = Some(tot[1]);
        pmu.cache_misses = Some(tot[3]);
        pmu.branch_misses = Some(tot[5]);
        if tot[0] > 0 { pmu.ipc = Some(tot[1] as f64 / tot[0] as f64); }
    } else {
        pmu.reason = if cfg.pmu { format!("hardware perf counters unavailable (perf_event_paranoid={paranoid}, or VM/WSL without PMU passthrough)") } else { "disabled".into() };
    }
    if let Some(td) = topdown.as_ref() {
        match td.read() {
            Some(c) => {
                pmu.topdown = td.metrics(&c).into_iter().collect();
                let (w, model) = crate::linux_sched::zen_width().unwrap_or((0, String::new()));
                pmu.topdown_reason = format!("AMD pipeline utilization ({model}, {w} dispatch slots/cycle): raw PMCs {:?}, multiplex-scaled, user mode", crate::linux_sched::ZEN_TOPDOWN.iter().map(|x| x.0).collect::<Vec<_>>());
            }
            None => pmu.topdown_reason = "AMD top-down raw PMC events could not be opened".into(),
        }
    } else if pmu.topdown_reason.is_empty() {
        pmu.topdown_reason = if cfg.pmu { "top-down implemented for AMD Zen 4/5 only (dispatch-slot events); this CPU is not one".into() } else { "disabled".into() };
    }
    crate::hw::fill_derived(&mut pmu, &[]);
    rep.pmu = pmu;
    rep.backend = Backend {
        name: if perf_ok == Some(true) { "linux-perf_event".into() } else { "linux-procfs".into() },
        admin: unsafe { libc::geteuid() } == 0,
        reason: if perf_ok == Some(true) { format!("perf_event_open cpu-clock + context-switch callchains (paranoid={paranoid}); /proc states") } else { format!("perf_event_open refused (paranoid={paranoid}): /proc states + Python frames only, no native stacks") },
    };
    let secs = wall_ns as f64 / 1e9;
    rep.wall_ns = wall_ns;
    rep.ticks = tick;
    rep.hz_achieved = tick as f64 / secs.max(1e-9);
    rep.sampler_ns_per_tick = sampler_ns as f64 / tick.max(1) as f64;
    rep.mean_runnable = runnable_sum as f64 / tick.max(1) as f64;
    rep.runnable_observations = tick;
    rep.context_switch_rate_hz = rep.context_switches as f64 / secs.max(1e-9);
    rep.page_faults = last_flt.iter().map(|(t, v)| v - first_flt.get(t).copied().unwrap_or(*v)).sum();
    rep.page_fault_rate_hz = rep.page_faults as f64 / secs.max(1e-9);
    rep.python = pyinfo;
    rep.notes.push("system_ready_mean not measured on Linux (use /proc/schedstat in a later version)".into());
    rep.notes.push("off-CPU native stacks on Linux come from a call-site-validated stack scan from /proc/<tid>/syscall sp (no ptrace); may include stale frames".into());
    drop(threads);
    if let Some(mut ch) = child {
        if should_stop(cfg) || cfg.duration.is_some() { let _ = ch.kill(); }
        let _ = ch.wait();
    }
    drop(sched);
    drop(topdown);
    Ok(Collected { ring, frames, thread_names, thread_cswitch, report: rep, t0_ns, wakers })
}

/// Frame-pointer chain vs. call-site-validated scan of a copied user stack (same rule as on-CPU samples).
fn unwind_copy(mem: &ProcMem, mods: &Modules, ips: &[u64], stk: &[u8], cache: &mut HashMap<u64, bool>, max: usize) -> Vec<u64> {
    if stk.is_empty() { return ips.to_vec(); }
    let mut scanned = Vec::with_capacity(64);
    if let Some(&leaf) = ips.first() { scanned.push(leaf); }
    scan_words(mem, mods, stk, &mut scanned, cache, max);
    let fp_ok = ips.len() >= 3 && scanned.len() >= 2 && ips[1] == scanned[1];
    if fp_ok || scanned.len() < 2 { ips.to_vec() } else { scanned }
}

/// Off-CPU native stack without ptrace: leaf `pc`, then every word on the stack (from `sp`, 16 KiB)
/// that points into an executable mapping right after a call instruction (E8 rel32 / FF /2).
fn scan_stack(mem: &ProcMem, mods: &Modules, pc: u64, sp: u64, out: &mut Vec<u64>, cache: &mut HashMap<u64, bool>, max: usize) {
    out.clear();
    if pc != 0 { out.push(pc); }
    if sp == 0 { return; }
    let mut buf = [0u8; 16384];
    let mut n = buf.len();
    while n >= 512 && !mem.read(sp, &mut buf[..n]) { n /= 2; }
    if n < 512 { return; }
    scan_words(mem, mods, &buf[..n], out, cache, max);
}

/// Append every stack word that is a return address: points into an executable mapping and is
/// preceded by a call instruction (E8 rel32, FF /2 with 2/3/6-byte encodings). Results cached per address.
#[inline]
fn is_ret_site(mem: &ProcMem, mods: &Modules, ra: u64, cache: &mut HashMap<u64, bool>) -> bool {
    if ra < 0x10000 || mods.find(ra).is_none() { return false; }
    *cache.entry(ra).or_insert_with(|| {
        let mut code = [0u8; 8];
        mem.read(ra - 8, &mut code) && (code[3] == 0xE8 || (code[6] == 0xFF && (code[7] & 0x38) == 0x10) || (code[5] == 0xFF && (code[6] & 0x38) == 0x10) || (code[2] == 0xFF && (code[3] & 0x38) == 0x10))
    })
}

fn scan_words(mem: &ProcMem, mods: &Modules, stack: &[u8], out: &mut Vec<u64>, cache: &mut HashMap<u64, bool>, max: usize) {
    for w in stack.chunks_exact(8) {
        if out.len() >= max { break; }
        let ra = u64::from_le_bytes(w.try_into().unwrap());
        if is_ret_site(mem, mods, ra, cache) { out.push(ra - 1); }
    }
}

fn push_py(frames: &mut FrameTable, r: &mut PyReader, mem: &ProcMem, pyst: &[(u64, u32)], ids: &mut Vec<u32>) {
    for &(code, line) in pyst {
        let id = frames.py_id(code, line, || match r.code_info(mem, code) {
            Some(ci) => FrameInfo::new("python".into(), ci.qualname.clone(), Some(ci.filename.clone()), Some(line), model::Lang::Python),
            None => FrameInfo::new("python".into(), "<unknown>".into(), None, Some(line), model::Lang::Python),
        });
        ids.push(id);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_stack(frames: &mut FrameTable, mods: &mut Modules, mem: &ProcMem, py: Option<&mut PyReader>, tid: u32, ips: &[u64], pyst: &mut Vec<(u64, u32)>, ids: &mut Vec<u32>, max: usize) {
    ids.clear();
    pyst.clear();
    let mut pyr = py;
    if let Some(r) = pyr.as_deref_mut() { r.stack(mem, tid, pyst); }
    for &a in ips {
        if ids.len() >= max { break; }
        ids.push(frames.native_id_deferred(a));
        if !pyst.is_empty() && mods.find(a).map(|m| m.is_interp).unwrap_or(false) { break; }
    }
    if let Some(r) = pyr { push_py(frames, r, mem, pyst, ids); }
    ids.truncate(max);
}
