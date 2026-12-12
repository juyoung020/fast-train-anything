//! fta-app — the native training binary (generated project; template native/templates/rl_sim).
//! Fixed part: workers never edit it. The step structure comes from `fta_gen::ORDER` (contract),
//! the slot launches from `slots_gen::LAUNCH`, the loop/graph/verify machinery from fta-core's
//! runner template (`fta_core::runner`, A4): one arena, one CUDA graph per step, NVTX `fta_step`,
//! `--fta-final` / `--fta-verify` / `--fta-train`, `FTA_OFF`, `FTA_REPLAY_MODULES`.
mod slots_gen;

use fta_core::runner::{self, BufDesc, KernelDesc, Layout, RngArg, Slots, Step};
use fta_core::types::DType;

const _: () = assert!(std::mem::size_of::<RngArg>() == std::mem::size_of::<fta_gen::Rng>());

fn dtype(d: fta_gen::DType) -> DType {
    use fta_gen::DType as G;
    match d {
        G::F64 => DType::F64,
        G::F32 => DType::F32,
        G::F16 => DType::F16,
        G::Bf16 => DType::BF16,
        G::I64 => DType::I64,
        G::I32 => DType::I32,
        G::I16 => DType::I16,
        G::I8 => DType::I8,
        G::U64 => DType::U64,
        G::U32 => DType::U32,
        G::U16 => DType::U16,
        G::U8 => DType::U8,
        G::Bool => DType::Bool,
    }
}
fn layout(l: fta_gen::Layout) -> Layout {
    match l {
        fta_gen::Layout::RowMajor => Layout::RowMajor,
        fta_gen::Layout::Soa => Layout::Soa,
        fta_gen::Layout::ColMajor => Layout::ColMajor,
        fta_gen::Layout::Opaque => Layout::Opaque,
    }
}
fn order(o: &[fta_gen::OrderStep]) -> Vec<Step> {
    o.iter()
        .map(|s| match s {
            fta_gen::OrderStep::Kernel(k) => Step::Kernel(*k),
            fta_gen::OrderStep::Repeat { name, count, body } => Step::Repeat { name: name.to_string(), count: *count, body: order(body) },
        })
        .collect()
}

/// The contract as the runner sees it.
struct Program {
    bufs: Vec<BufDesc>,
    kernels: Vec<KernelDesc>,
    order: Vec<Step>,
    /// device address of the runner's FtaStepCtl (set by Runner::new)
    ctl: std::sync::atomic::AtomicU64,
}

impl Program {
    fn new() -> Program {
        assert_eq!(slots_gen::LAUNCH.len(), fta_gen::KERNELS.len(), "slots_gen::LAUNCH out of date: regenerate");
        Program {
            bufs: fta_gen::BUFFERS
                .iter()
                .map(|b| BufDesc { name: b.name, dtype: dtype(b.dtype), layout: layout(b.layout), shape: b.shape, offset: b.offset, bytes: b.bytes, env_axis: b.env_axis, owner: b.owner })
                .collect(),
            kernels: fta_gen::KERNELS.iter().map(|k| KernelDesc { name: k.name, module: k.module, stream: k.stream, rng: k.rng, captured: k.captured }).collect(),
            order: order(fta_gen::ORDER),
            ctl: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

impl Slots for Program {
    fn arena_bytes(&self) -> usize {
        fta_gen::ARENA_BYTES
    }
    fn buffers(&self) -> &[BufDesc] {
        &self.bufs
    }
    fn kernels(&self) -> &[KernelDesc] {
        &self.kernels
    }
    fn order(&self) -> &[Step] {
        &self.order
    }
    fn events(&self) -> &[(usize, usize)] {
        fta_gen::EVENTS
    }
    fn streams(&self) -> &[&'static str] {
        fta_gen::STREAMS
    }
    fn launch(&self, k: usize, base: u64, idx: i64, rng: &[RngArg], flags: u64, stream: *mut std::ffi::c_void) -> Result<(), String> {
        let b = unsafe { fta_gen::Buffers::from_base(base as *mut u8) };
        // RngArg and fta_gen::Rng share the FtaRng layout (asserted above)
        let rng: &[fta_gen::Rng] = unsafe { std::slice::from_raw_parts(rng.as_ptr() as *const fta_gen::Rng, rng.len()) };
        let ctl = self.ctl.load(std::sync::atomic::Ordering::Relaxed) as *const u8;
        (slots_gen::LAUNCH[k])(&b, idx, rng, flags, ctl, stream)
    }
    fn setup(&self) -> &[usize] {
        fta_gen::SETUP
    }
    fn inits(&self) -> &[(&'static str, f64)] {
        fta_gen::INITS
    }
    fn set_step_ctl(&self, ptr: u64) {
        self.ctl.store(ptr, std::sync::atomic::Ordering::Relaxed);
    }
    /// L2: (truth name, buffer key) written by kernel `k` (from the contract's single-kernel L1 cases).
    fn l2_outputs(&self, k: usize) -> Vec<(String, String)> {
        let name = fta_gen::KERNELS[k].name;
        fta_gen::L2_OUTPUTS.iter().filter(|(n, _)| *n == name).flat_map(|(_, v)| v.iter().map(|(t, key)| (t.to_string(), key.to_string()))).collect()
    }
    /// L3: run `iters` captured training steps and append every iteration's values of the
    /// contract's `truth: l3/<name>` buffers (first `<buffer>_n` values when that buffer exists).
    fn l3(&self, r: &mut runner::Runner<'_, Self>, iters: u64) -> Option<fta_core::types::Res<fta_core::io::Tensors>> {
        if fta_gen::L3_BUFFERS.is_empty() {
            return Some(Err(fta_core::types::Error("contract declares no L3 statistics: give a buffer `truth: l3/<name>` (ep_return, ep_len, inv/<x>), optional count buffer `<buffer>_n`".into())));
        }
        Some((|| {
            r.init_state()?;
            r.capture()?;
            let mut acc: std::collections::BTreeMap<String, Vec<f64>> = std::collections::BTreeMap::new();
            for _ in 0..iters {
                r.step()?;
                r.ctx.sync()?;
                let img = r.ctx.download(r.s(), r.arena.get(r.main))?;
                for (name, buf, cnt) in fta_gen::L3_BUFFERS {
                    let t = fta_core::replay::get(&img, &self.bufs, buf)?;
                    let mut v = values(&t);
                    if let Some(c) = cnt {
                        let n = values(&fta_core::replay::get(&img, &self.bufs, c)?).first().copied().unwrap_or(0.0).max(0.0) as usize;
                        v.truncate(n);
                    }
                    acc.entry(name.to_string()).or_default().extend(v);
                }
            }
            Ok(acc.into_iter().map(|(k, v)| (k, fta_core::io::Tensor::from_slice(vec![v.len()], &v))).collect())
        })())
    }
}

/// Tensor values as f64 (float and integer dtypes).
fn values(t: &fta_core::io::Tensor) -> Vec<f64> {
    let w = t.dtype.size();
    t.data
        .chunks(w)
        .map(|b| match t.dtype {
            DType::F64 => f64::from_le_bytes(b.try_into().unwrap()),
            DType::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::U32 => u32::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::U8 | DType::Bool => b[0] as f64,
            _ => f64::NAN,
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flags = match fta_gen::flags_from_env() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let p = Program::new();
    std::process::exit(runner::main_with(&p, &args, flags));
}
