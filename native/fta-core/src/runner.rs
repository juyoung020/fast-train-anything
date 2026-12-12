//! Runner template (A4): the fixed, verified part of every generated native project.
//!
//! The generated crate (`fta_gen` + `app/src/slots_gen.rs`) describes the program as data — buffers
//! with arena offsets, kernels with their stream and RNG sites, the step order, cross-stream
//! events and one launch wrapper per kernel — and hands it to [`Runner`] through [`Slots`].
//! The runner then owns everything that makes the program fast and checkable:
//!
//! - **one arena** (one allocation, contract offsets, optional red zones) + a device [`StepCtl`];
//! - **one CUDA graph per training step**: every slot launch of `ORDER` (repeats unrolled, `idx`
//!   = repeat index), fork/join over the contract streams with the contract events, then
//!   `step_advance` as last node. Lazy library init happens in an eager warm-up step whose effect
//!   is undone with an arena snapshot/restore before capture;
//! - **zero host syncs per step**: the step loop only launches the graph (guard counters prove it);
//!   NVTX range `fta_step` around every step in `--fta-final`;
//! - `--fta-final`: verify phase (graph replay vs eager step bitwise, red zones, census) then the
//!   measured phase; `--fta-verify`: [`crate::verify_harness`]; `--fta-train`: plain run with
//!   async CSV logging;
//! - `FTA_OFF` (flags word passed to every slot), `FTA_REPLAY_MODULES` ([`crate::replay`]).
use crate::arena::{Arena, Buf};
use crate::graph::Graph;
use crate::io;
use crate::replay::Replay;
use crate::stream::{nvtx_pop, nvtx_push, Ctx, Device, Event, Stream};
use crate::types::*;
use std::ffi::c_void;

/// Advance the device step counter (capturable; last node of every step).
pub fn step_advance(ctx: &Ctx, s: &Stream, ctl: Dev<StepCtl>) -> Res<()> {
    if ctx.is_cpu() {
        unsafe { ctl.host_mut()[0].step += 1 };
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(unsafe { sys::fta_step_advance(ctl.raw(), s.raw()) }, "step_advance")?;
    let _ = s;
    Ok(())
}

// ------------------------------------------------------------------ program description

/// `Soa`/`ColMajor`: first dim fastest in memory. `RowMajor`/`Opaque`: last dim fastest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    RowMajor,
    Soa,
    ColMajor,
    Opaque,
}

/// One contract buffer (mirror of the generated `BufInfo`).
#[derive(Clone, Debug)]
pub struct BufDesc {
    pub name: &'static str,
    pub dtype: DType,
    pub layout: Layout,
    pub shape: &'static [usize],
    /// byte offset in the arena
    pub offset: usize,
    pub bytes: usize,
    pub env_axis: Option<usize>,
    /// owning module
    pub owner: &'static str,
}
impl BufDesc {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    /// Storage element index of logical (row-major) element `i`.
    pub fn phys(&self, i: usize) -> usize {
        match self.layout {
            Layout::RowMajor | Layout::Opaque => i,
            Layout::Soa | Layout::ColMajor => {
                let n = self.shape.len();
                let mut rem = i;
                let mut c = vec![0; n];
                for k in (0..n).rev() {
                    c[k] = rem % self.shape[k];
                    rem /= self.shape[k];
                }
                let mut p = 0;
                for k in (0..n).rev() {
                    p = p * self.shape[k] + c[k];
                }
                p
            }
        }
    }
}

/// One kernel (mirror of the generated `KernelInfo`).
#[derive(Clone, Debug)]
pub struct KernelDesc {
    pub name: &'static str,
    pub module: &'static str,
    /// index into [`Slots::streams`]
    pub stream: usize,
    pub rng: &'static [&'static str],
    pub captured: bool,
}

/// One entry of the training step (mirror of the generated `OrderStep`).
#[derive(Clone, Debug)]
pub enum Step {
    Kernel(usize),
    Repeat { name: String, count: usize, body: Vec<Step> },
}

/// RNG argument; layout = generated `Rng` / `FtaRng` (40 bytes). `injected` non-null = recorded draws.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RngArg {
    pub seed: u64,
    pub call: u64,
    pub injected: *const f64,
    pub injected_n: u64,
    pub site: u32,
    pub _pad: u32,
}
const _: () = assert!(std::mem::size_of::<RngArg>() == 40);

/// Per-case L1 metadata the binary cannot derive from `cases.json` alone.
#[derive(Clone, Debug, Default)]
pub struct L1Meta {
    pub index: i64,
    /// rng site -> call index of the recorded draws
    pub rng_calls: Vec<(String, u64)>,
}

/// The program, implemented by generated code (`app/src/main.rs` adapts `fta_gen` + `slots_gen`).
pub trait Slots {
    fn arena_bytes(&self) -> usize;
    fn buffers(&self) -> &[BufDesc];
    fn kernels(&self) -> &[KernelDesc];
    fn order(&self) -> &[Step];
    /// (after kernel, before kernel)
    fn events(&self) -> &[(usize, usize)];
    /// stream names; 0 = main
    fn streams(&self) -> &[&'static str];
    /// Launch kernel `k` (index into [`Slots::kernels`]) on `stream` with the arena at `base`.
    fn launch(&self, k: usize, base: u64, idx: i64, rng: &[RngArg], flags: u64, stream: *mut c_void) -> Result<(), String>;
    /// L1 metadata of base case `name` (index, rng calls). Default: index 0, no injection.
    fn l1_meta(&self, _name: &str) -> L1Meta {
        L1Meta::default()
    }
    /// L2: truth names (`<fn>/out/<arg>`, without `@call`) and buffer keys written by kernel `k`.
    fn l2_outputs(&self, _k: usize) -> Vec<(String, String)> {
        vec![]
    }
    /// L3 invariants after `iters` training iterations (statistics tensors by spec name).
    fn l3(&self, _r: &mut Runner<'_, Self>, _iters: u64) -> Option<Res<io::Tensors>>
    where
        Self: Sized,
    {
        None
    }
    /// Device address of the runner's [`StepCtl`] (set once by [`Runner::new`], before any launch).
    /// Generated slots pass it to every kernel so RNG draws advance with the device step counter
    /// inside the captured graph (a host-side call number would freeze at capture time).
    fn set_step_ctl(&self, _ptr: u64) {}
    /// Device setup before the first step (parameter init etc.); default: nothing.
    fn init(&self, _ctx: &Ctx, _s: &Stream, _base: u64, _seed: u64) -> Res<()> {
        Ok(())
    }
    /// Contract `setup:` kernels (indices into [`Slots::kernels`]), launched once before training.
    fn setup(&self) -> &[usize] {
        &[]
    }
    /// Contract `init:` values: (buffer, value of every element), written before the setup kernels.
    fn inits(&self) -> &[(&'static str, f64)] {
        &[]
    }
    /// Metrics for `--fta-train` CSV: (name, buffer name), fp32 buffers.
    fn metrics(&self) -> Vec<(&'static str, &'static str)> {
        vec![]
    }
    /// Env samples produced by one training step (for `--samples`).
    fn samples_per_step(&self) -> u64 {
        1
    }
    fn kernel_index(&self, name: &str) -> Option<usize> {
        self.kernels().iter().position(|k| k.name == name)
    }
    fn buffer(&self, name: &str) -> Option<&BufDesc> {
        self.buffers().iter().find(|b| b.name == name)
    }
}

// ------------------------------------------------------------------ options

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mode {
    Final,
    Verify,
    Train,
}

#[derive(Clone, Debug)]
pub struct Opts {
    pub mode: Mode,
    pub seed: u64,
    pub steps: u64,
    pub samples: Option<u64>,
    pub log_csv: Option<std::path::PathBuf>,
    pub flags: u64,
    pub replay: Vec<String>,
    pub warm: u64,
}
impl Opts {
    /// `args` without argv[0]; `flags` = contract flags word after `FTA_OFF`.
    pub fn parse(args: &[String], flags: u64) -> Res<Opts> {
        let mut o = Opts { mode: Mode::Train, seed: 0, steps: 0, samples: None, log_csv: None, flags, replay: replay_modules(), warm: 20 };
        let mut mode = None;
        let mut i = 0;
        let val = |i: usize| -> Res<&String> { args.get(i + 1).ok_or(Error(format!("{} needs a value", args[i]))) };
        while i < args.len() {
            match args[i].as_str() {
                "--fta-final" => mode = Some(Mode::Final),
                "--fta-verify" => mode = Some(Mode::Verify),
                "--fta-train" => mode = Some(Mode::Train),
                "--seed" => {
                    o.seed = val(i)?.parse().map_err(|_| Error("--seed: not a number".into()))?;
                    i += 1;
                }
                "--samples" => {
                    o.samples = Some(val(i)?.parse().map_err(|_| Error("--samples: not a number".into()))?);
                    i += 1;
                }
                "--steps" => {
                    o.steps = val(i)?.parse().map_err(|_| Error("--steps: not a number".into()))?;
                    i += 1;
                }
                "--warm" => {
                    o.warm = val(i)?.parse().map_err(|_| Error("--warm: not a number".into()))?;
                    i += 1;
                }
                "--log-csv" => {
                    o.log_csv = Some(val(i)?.into());
                    i += 1;
                }
                a => crate::fta_bail!("unknown argument {a} (use --fta-final | --fta-verify | --fta-train [--seed S --samples N --log-csv F] [--steps N])"),
            }
            i += 1;
        }
        o.mode = mode.ok_or(Error("no mode: pass --fta-final, --fta-verify or --fta-train".into()))?;
        if o.steps == 0 {
            o.steps = std::env::var("FTA_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
        }
        Ok(o)
    }
}
/// `FTA_REPLAY_MODULES=m,..`
pub fn replay_modules() -> Vec<String> {
    std::env::var("FTA_REPLAY_MODULES").unwrap_or_default().split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

// ------------------------------------------------------------------ runner

/// Run statistics (host side).
#[derive(Clone, Debug, Default)]
pub struct RunStats {
    pub steps: u64,
    pub graph_nodes: usize,
    pub graph_launches: u64,
    /// host syncs / D2H / allocations seen inside step scopes (must be 0)
    pub step_syncs: u64,
    pub ms: f64,
}

pub struct Runner<'a, S: Slots> {
    pub ctx: Ctx,
    pub slots: &'a S,
    pub arena: Arena,
    pub main: Buf<u8>,
    pub ctl: Buf<StepCtl>,
    pub streams: Vec<Stream>,
    /// one event per contract event + fork/join events per side stream
    events: Vec<Event>,
    fork: Vec<Event>,
    join: Vec<Event>,
    pub flags: u64,
    pub seed: u64,
    pub replay: Option<Replay>,
    pub graph: Option<Graph>,
    pub stats: RunStats,
}

impl<'a, S: Slots> Runner<'a, S> {
    /// Allocate the arena once (contract layout + step control) and the streams/events.
    pub fn new(ctx: Ctx, slots: &'a S, flags: u64, seed: u64) -> Res<Runner<'a, S>> {
        if ctx.is_cpu() {
            crate::fta_bail!("the generated slots are CUDA kernels: the runner needs a GPU (FTA_DEVICE=cuda:N); CPU references live in the parts' *_cpu functions");
        }
        let mut arena = Arena::new(&ctx);
        let main = arena.alloc::<u8>("contract", slots.arena_bytes().max(1))?;
        let ctl = arena.alloc::<StepCtl>("fta_step_ctl", 1)?;
        let mut streams = vec![];
        for n in slots.streams() {
            streams.push(ctx.stream(n)?);
        }
        if streams.is_empty() {
            streams.push(ctx.stream("main")?);
        }
        arena.freeze(&ctx, &streams[0])?;
        let base = arena.get(main).ptr;
        if base % 256 != 0 {
            crate::fta_bail!("arena base {base:#x} not 256-byte aligned");
        }
        let cpu = ctx.is_cpu();
        let events = (0..slots.events().len()).map(|_| Event::new(false, cpu)).collect::<Res<Vec<_>>>()?;
        let fork = (0..streams.len()).map(|_| Event::new(false, cpu)).collect::<Res<Vec<_>>>()?;
        let join = (0..streams.len()).map(|_| Event::new(false, cpu)).collect::<Res<Vec<_>>>()?;
        let r = Runner { ctx, slots, arena, main, ctl, streams, events, fork, join, flags, seed, replay: None, graph: None, stats: RunStats::default() };
        r.ctx.memset(&r.streams[0], r.ctl_dev(), 0)?;
        slots.set_step_ctl(r.ctl_dev().ptr);
        Ok(r)
    }
    pub fn base(&self) -> u64 {
        self.arena.get(self.main).ptr
    }
    pub fn ctl_dev(&self) -> Dev<StepCtl> {
        self.arena.get(self.ctl)
    }
    /// Device view of a contract buffer's bytes.
    pub fn buf_bytes(&self, b: &BufDesc) -> Dev<u8> {
        self.arena.get(self.main).slice(b.offset, b.bytes)
    }
    pub fn s(&self) -> &Stream {
        &self.streams[0]
    }

    /// Enqueue one kernel launch.
    pub fn launch(&self, k: usize, idx: i64, rng: &[RngArg], s: &Stream) -> Res<()> {
        crate::guard::note(crate::guard::Kind::Launch);
        self.slots.launch(k, self.base(), idx, rng, self.flags, s.raw()).map_err(|e| Error(format!("slot {}: {e}", self.slots.kernels()[k].name)))
    }

    /// Starting state of a training run: `Slots::init`, contract `init:` values, then the `setup:`
    /// kernels (eager, RNG call 0), then a sync.
    pub fn init_state(&mut self) -> Res<()> {
        self.slots.init(&self.ctx, self.s(), self.base(), self.seed)?;
        for (name, v) in self.slots.inits() {
            let b = self.slots.buffers().iter().find(|b| b.name == *name).ok_or(Error(format!("init: no buffer {name}")))?;
            let one = encode_value(b.dtype, *v)?;
            let host: Vec<u8> = one.iter().copied().cycle().take(b.bytes).collect();
            let d = self.arena.get(self.main).slice(b.offset, b.bytes);
            self.ctx.upload(self.s(), d, &host)?;
        }
        for &k in self.slots.setup() {
            self.launch(k, 0, &self.rng_for(k), self.s())?;
        }
        self.ctx.sync()
    }

    fn rng_for(&self, k: usize) -> Vec<RngArg> {
        let kd = &self.slots.kernels()[k];
        kd.rng.iter().map(|site| RngArg { seed: self.seed, call: 0, injected: std::ptr::null(), injected_n: 0, site: crate::philox::site_id(site), _pad: 0 }).collect()
    }

    /// Enqueue one full training step (no host sync; capturable).
    pub fn enqueue_step(&self) -> Res<()> {
        let main = &self.streams[0];
        // fork: every side stream starts after main's position
        for (i, st) in self.streams.iter().enumerate().skip(1) {
            main.record_into(&self.fork[i])?;
            st.wait(&self.fork[i])?;
        }
        self.walk(self.slots.order(), 0)?;
        // join
        for (i, st) in self.streams.iter().enumerate().skip(1) {
            st.record_into(&self.join[i])?;
            main.wait(&self.join[i])?;
        }
        step_advance(&self.ctx, main, self.ctl_dev())
    }

    /// Index rule (contract.md): kernels inside a repeat get the repeat index; a kernel after a
    /// repeat at the same level gets that repeat's count ("the next index", e.g. the bootstrap
    /// observation at t = t_len); before any repeat it inherits the enclosing index.
    fn walk(&self, steps: &[Step], idx: i64) -> Res<()> {
        let mut cur = idx;
        for st in steps {
            match st {
                Step::Kernel(k) => self.one(*k, cur)?,
                Step::Repeat { count, body, .. } => {
                    for i in 0..*count {
                        self.walk(body, i as i64)?;
                    }
                    cur = *count as i64;
                }
            }
        }
        Ok(())
    }

    fn one(&self, k: usize, idx: i64) -> Res<()> {
        let kd = &self.slots.kernels()[k];
        let s = &self.streams[kd.stream.min(self.streams.len() - 1)];
        for (e, (_, before)) in self.slots.events().iter().enumerate() {
            if *before == k {
                s.wait(&self.events[e])?;
            }
        }
        match self.replay.as_ref().filter(|r| r.covers(kd.module)) {
            Some(r) => r.enqueue(&self.ctx, s, k, self.ctl_dev())?,
            None => self.launch(k, idx, &self.rng_for(k), s)?,
        }
        for (e, (after, _)) in self.slots.events().iter().enumerate() {
            if *after == k {
                s.record_into(&self.events[e])?;
            }
        }
        Ok(())
    }

    /// Warm-up (eager step: lazy init, smem attributes, library handles) undone by snapshot/restore,
    /// then capture the step as one graph.
    pub fn capture(&mut self) -> Res<()> {
        let snap = self.arena.snapshot(&self.ctx, self.s())?;
        self.enqueue_step()?;
        self.ctx.sync()?;
        self.arena.restore(&self.ctx, self.s(), &snap)?;
        self.s().sync()?;
        let g = {
            let me: &Runner<S> = self;
            Graph::capture(&me.ctx, &me.streams[0], &me.arena, |_| me.enqueue_step())?
        };
        self.stats.graph_nodes = g.nodes;
        self.graph = Some(g);
        Ok(())
    }

    /// One captured step: exactly one graph launch, no host sync.
    pub fn step(&mut self) -> Res<()> {
        let _sc = crate::guard::step_scope();
        let g = self.graph.as_ref().ok_or(Error("step before capture".into()))?;
        g.launch(&self.streams[0])?;
        let c = crate::guard::step_counters();
        self.stats.step_syncs += c.syncs + c.d2h + c.allocs;
        self.stats.graph_launches += 1;
        self.stats.steps += 1;
        Ok(())
    }

    /// Device step counter (host read; outside steps).
    pub fn device_step(&self) -> Res<u64> {
        Ok(self.ctx.download(self.s(), self.ctl_dev())?[0].step)
    }

    /// Prefill every contract buffer with its dtype sentinel.
    pub fn prefill_sentinels(&self) -> Res<()> {
        let img = sentinel_image(self.slots.buffers(), self.slots.arena_bytes());
        self.ctx.upload(self.s(), self.arena.get(self.main).slice(0, img.len()), &img)
    }

    /// `--fta-final`: verify phase (graph replay == eager step bitwise, red zones, census, zero host
    /// syncs) then the measured phase with NVTX `fta_step` per step.
    pub fn run_final(&mut self, steps: u64, warm: u64) -> Res<RunStats> {
        self.init_state()?;
        self.capture()?;
        // verify phase: one eager step vs one graph step from the same state must agree bitwise
        let snap = self.arena.snapshot(&self.ctx, self.s())?;
        self.enqueue_step()?;
        let eager = self.arena.snapshot(&self.ctx, self.s())?;
        self.arena.restore(&self.ctx, self.s(), &snap)?;
        self.step()?;
        let graphed = self.arena.snapshot(&self.ctx, self.s())?;
        if eager != graphed {
            let first = eager.iter().zip(&graphed).position(|(a, b)| a != b).unwrap_or(0);
            crate::fta_bail!("verify phase: graph replay differs from the eager step at arena byte {first} ({}) -> a slot depends on launch-time host state", self.owner_of(first));
        }
        let bad = self.arena.check_redzones(&self.ctx, self.s())?;
        if !bad.is_empty() {
            crate::fta_bail!("verify phase: red zone overwritten after {}", bad.join(", "));
        }
        for _ in 0..warm {
            self.step()?;
        }
        self.ctx.sync()?;
        if self.stats.step_syncs != 0 {
            crate::fta_bail!("verify phase: {} host syncs inside steps", self.stats.step_syncs);
        }
        // measured phase
        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            nvtx_push("fta_step");
            self.step()?;
            nvtx_pop();
        }
        self.ctx.sync()?;
        self.stats.ms = t0.elapsed().as_secs_f64() * 1e3;
        let bad = self.arena.check_redzones(&self.ctx, self.s())?;
        if !bad.is_empty() {
            crate::fta_bail!("red zone overwritten after {}", bad.join(", "));
        }
        Ok(self.stats.clone())
    }

    /// `--fta-train`: plain training run, metrics to CSV through the async log.
    pub fn run_train(&mut self, steps: u64, log_csv: Option<std::path::PathBuf>) -> Res<RunStats> {
        self.init_state()?;
        self.capture()?;
        let fields: Vec<io::LogField> = self
            .slots
            .metrics()
            .into_iter()
            .filter_map(|(n, b)| {
                let d = self.slots.buffer(b)?;
                Some(io::LogField { name: n.into(), src: self.arena.get(self.main).slice(d.offset, d.bytes).cast::<f32>() })
            })
            .collect();
        let mut log = if fields.is_empty() && log_csv.is_none() { None } else { Some(io::AsyncLog::new(&self.ctx, fields, log_csv, 1, 64)?) };
        let t0 = std::time::Instant::now();
        for i in 0..steps {
            self.step()?;
            if let Some(l) = log.as_mut() {
                l.tick(&self.streams[0], i)?;
            }
        }
        self.ctx.sync()?;
        self.stats.ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Some(l) = log {
            let d = l.finish();
            if d > 0 {
                eprintln!("fta: async log dropped {d} records (writer behind)");
            }
        }
        Ok(self.stats.clone())
    }

    /// Buffer that owns arena byte `at`.
    pub fn owner_of(&self, at: usize) -> String {
        let main = self.arena.entry("contract").map(|e| e.offset).unwrap_or(0);
        let rel = at.wrapping_sub(main);
        self.slots.buffers().iter().find(|b| rel >= b.offset && rel < b.offset + b.bytes).map(|b| b.name.to_string()).unwrap_or_else(|| "runner state".into())
    }
}

/// Sentinel bytes of one element (floats: NaN with payload 0xA5; integers: 0xA5 bytes).
pub fn sentinel(d: DType) -> Vec<u8> {
    match d {
        DType::F64 => 0x7FF8_A5A5_A5A5_A5A5u64.to_le_bytes().to_vec(),
        DType::F32 => 0x7FC0_A5A5u32.to_le_bytes().to_vec(),
        DType::F16 => 0x7EA5u16.to_le_bytes().to_vec(),
        DType::BF16 => 0x7FA5u16.to_le_bytes().to_vec(),
        _ => vec![0xA5; d.size()],
    }
}
/// Whole-arena host image with every buffer sentinel-filled.
/// One element of `dtype` holding `v` (little-endian bytes).
pub fn encode_value(dtype: DType, v: f64) -> Res<Vec<u8>> {
    Ok(match dtype {
        DType::F64 => v.to_le_bytes().to_vec(),
        DType::F32 => (v as f32).to_le_bytes().to_vec(),
        DType::BF16 => (((v as f32).to_bits() >> 16) as u16).to_le_bytes().to_vec(),
        DType::I64 => (v as i64).to_le_bytes().to_vec(),
        DType::I32 => (v as i32).to_le_bytes().to_vec(),
        DType::I16 => (v as i16).to_le_bytes().to_vec(),
        DType::I8 => (v as i8).to_le_bytes().to_vec(),
        DType::U64 => (v as u64).to_le_bytes().to_vec(),
        DType::U32 => (v as u32).to_le_bytes().to_vec(),
        DType::U16 => (v as u16).to_le_bytes().to_vec(),
        DType::U8 | DType::Bool => vec![v as u8],
        d => crate::fta_bail!("init value for dtype {d:?} not supported"),
    })
}

pub fn sentinel_image(bufs: &[BufDesc], arena_bytes: usize) -> Vec<u8> {
    let mut img = vec![0xA5u8; arena_bytes];
    for b in bufs {
        let s = sentinel(b.dtype);
        for (i, x) in img[b.offset..b.offset + b.bytes].iter_mut().enumerate() {
            *x = s[i % s.len()];
        }
    }
    img
}

/// Entry point of the generated binary: parse args, pick the mode, run, exit code.
pub fn main_with<S: Slots>(slots: &S, args: &[String], flags: u64) -> i32 {
    let o = match Opts::parse(args, flags) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    let r = (|| -> Res<String> {
        let dev = Device::from_env();
        if dev == Device::Cpu {
            crate::fta_bail!("FTA_DEVICE=cpu: the generated slots are CUDA kernels; run on a GPU");
        }
        let ctx = Ctx::new(dev)?;
        match o.mode {
            Mode::Verify => crate::verify_harness::run_verify(ctx, slots, &o),
            Mode::Final => {
                let mut r = Runner::new(ctx, slots, o.flags, o.seed)?;
                if !o.replay.is_empty() {
                    r.replay = Some(Replay::from_env_truth(&r, &o.replay)?);
                }
                let st = r.run_final(o.steps, o.warm)?;
                Ok(format!(
                    "fta-final: {} steps in {:.1} ms = {:.1} steps/s, {:.0} env-samples/s; graph {} nodes, 1 launch/step, host syncs in steps {}",
                    o.steps,
                    st.ms,
                    (o.steps as f64) / (st.ms / 1e3),
                    (o.steps * slots.samples_per_step()) as f64 / (st.ms / 1e3),
                    st.graph_nodes,
                    st.step_syncs
                ))
            }
            Mode::Train => {
                let steps = o.samples.map(|n| n.div_ceil(slots.samples_per_step().max(1))).unwrap_or(o.steps);
                let mut r = Runner::new(ctx, slots, o.flags, o.seed)?;
                let st = r.run_train(steps, o.log_csv.clone())?;
                Ok(format!("fta-train: seed {} {} steps in {:.1} ms", o.seed, st.steps, st.ms))
            }
        }
    })();
    match r {
        Ok(msg) => {
            println!("{msg}");
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}
