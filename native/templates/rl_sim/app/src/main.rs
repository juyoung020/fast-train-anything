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
        (slots_gen::LAUNCH[k])(&b, idx, rng, flags, stream)
    }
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
