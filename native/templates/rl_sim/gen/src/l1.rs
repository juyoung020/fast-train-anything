//! L1 slot check (generated project; template native/templates/rl_sim).
//!
//! One case = load `inputs` into buffers, run the case's kernels, compare `expect`. Before every
//! run **all** buffers are prefilled with sentinels (floats: NaN with payload 0xA5A5, integers:
//! 0xA5 bytes), so an output the slot never writes fails with "sentinel left". Then the batch
//! independence check perturbs one env's inputs and requires every other env's outputs to stay
//! bit-identical. Case data: `<module>/tests/cases/<case>.safetensors` (written by
//! `tfa native new` from the visible seed-0 truth): `in/<key>` (buffer dtype), `expect/<key>`,
//! `lowp/<key>` (f64), `rng/<site>` (recorded draws), metadata `index`.
//!
//! Tolerance: `|native - ref_hi| <= 2*|ref_lowp - ref_hi| + 4 ULP` (no lowp: 1e-5 relative + 4 ULP).
//! The final judgement is `tfa verify` (held-out seeds, whole program); passing here is necessary.
use crate::contract_gen::{self as cg, BufInfo, Buffers, DType, Layout, Rng};
use crate::cuda::{self, DevMem};
use crate::st;
use std::path::Path;

/// One kernel of the case, bound to its launch wrapper.
pub struct Launch<'a> {
    pub kernel: &'a str,
    pub f: &'a dyn Fn(&Buffers, i64, &[Rng], u64, *const u8) -> Result<(), String>,
}

fn sentinel(d: DType) -> Vec<u8> {
    match d {
        DType::F64 => 0x7FF8_A5A5_A5A5_A5A5u64.to_le_bytes().to_vec(),
        DType::F32 => 0x7FC0_A5A5u32.to_le_bytes().to_vec(),
        DType::F16 => 0x7EA5u16.to_le_bytes().to_vec(),
        DType::Bf16 => 0x7FA5u16.to_le_bytes().to_vec(),
        _ => vec![0xA5; d.bytes()],
    }
}

fn decode(d: DType, b: &[u8]) -> f64 {
    match d {
        DType::F64 => f64::from_le_bytes(b.try_into().unwrap()),
        DType::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
        DType::F16 => st::f16_to_f64(u16::from_le_bytes(b.try_into().unwrap())),
        DType::Bf16 => f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16) as f64,
        DType::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f64,
        DType::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f64,
        DType::I16 => i16::from_le_bytes(b.try_into().unwrap()) as f64,
        DType::I8 => b[0] as i8 as f64,
        DType::U64 => u64::from_le_bytes(b.try_into().unwrap()) as f64,
        DType::U32 => u32::from_le_bytes(b.try_into().unwrap()) as f64,
        DType::U16 => u16::from_le_bytes(b.try_into().unwrap()) as f64,
        DType::U8 | DType::Bool => b[0] as f64,
    }
}

/// One unit in the last place of `x` at dtype `d` (ints: 0).
fn ulp(d: DType, x: f64) -> f64 {
    let x = x.abs().max(f64::MIN_POSITIVE);
    match d {
        DType::F64 => x * f64::EPSILON,
        DType::F32 => (x * f32::EPSILON as f64).max(1e-45),
        DType::F16 => (x * 9.765625e-4).max(6e-8),
        DType::Bf16 => x * 7.8125e-3,
        _ => 0.0,
    }
}

/// Storage index of logical (row-major) element `i` of a buffer.
fn phys(b: &BufInfo, i: usize) -> usize {
    match b.layout {
        Layout::RowMajor | Layout::Opaque => i,
        Layout::Soa | Layout::ColMajor => {
            // logical row-major coordinates -> first-dim-fastest storage
            let mut rem = i;
            let mut coord = vec![0; b.shape.len()];
            for k in (0..b.shape.len()).rev() {
                coord[k] = rem % b.shape[k];
                rem /= b.shape[k];
            }
            let mut p = 0;
            for k in (0..b.shape.len()).rev() {
                p = p * b.shape[k] + coord[k];
            }
            p
        }
    }
}

/// `buf` or `buf[i]` -> (buffer, row or None)
fn key(k: &str) -> (&'static BufInfo, Option<usize>) {
    let (name, row) = match k.split_once('[') {
        Some((n, r)) => (n, Some(r.trim_end_matches(']').parse::<usize>().expect("row index"))),
        None => (k, None),
    };
    (cg::buffer_info(name).unwrap_or_else(|| panic!("case key {k}: unknown buffer {name}")), row)
}

/// Logical element range of a key (row = row of the first dim).
fn span(b: &BufInfo, row: Option<usize>) -> (usize, usize) {
    let n = b.shape.iter().product::<usize>();
    match row {
        None => (0, n),
        Some(r) => {
            let w = n / b.shape[0];
            (r * w, w)
        }
    }
}

/// Env axis of a key's data (None when the key has no env axis or is one env's row).
fn env_axis(b: &BufInfo, row: Option<usize>) -> Option<usize> {
    let a = b.env_axis?;
    match row {
        None => Some(a),
        Some(_) if a == 0 => None,
        Some(_) => Some(a - 1),
    }
}

fn shape_of(b: &BufInfo, row: Option<usize>) -> Vec<usize> {
    if row.is_some() {
        b.shape[1..].to_vec()
    } else {
        b.shape.to_vec()
    }
}

fn env_of(shape: &[usize], axis: usize, i: usize) -> usize {
    let inner: usize = shape[axis + 1..].iter().product();
    (i / inner) % shape[axis]
}

fn coords(shape: &[usize], mut i: usize) -> Vec<usize> {
    let mut c = vec![0; shape.len()];
    for k in (0..shape.len()).rev() {
        c[k] = i % shape[k];
        i /= shape[k];
    }
    c
}

struct Out {
    key: String,
    vals: Vec<f64>,
    bits_sentinel: Vec<bool>,
}

fn run_once(case: &st::File, launches: &[Launch], index: i64, perturb_env: Option<usize>) -> Result<Vec<Out>, String> {
    // arena + a zeroed FtaStepCtl (device step 0) after it
    let mem = DevMem::new(cg::ARENA_BYTES + 256)?;
    mem.upload(cg::ARENA_BYTES, &[0u8; 16])?;
    let ctl = unsafe { mem.ptr.add(cg::ARENA_BYTES) } as *const u8;
    for b in cg::BUFFERS {
        let s = sentinel(b.dtype);
        let fill: Vec<u8> = s.iter().cycle().take(b.bytes).copied().collect();
        mem.upload(b.offset, &fill)?;
    }
    for (name, t) in &case.tensors {
        let Some(k) = name.strip_prefix("in/") else { continue };
        let (b, row) = key(k);
        let (start, n) = span(b, row);
        let w = b.dtype.bytes();
        if t.data.len() != n * w {
            return Err(format!("case input {k}: {} bytes, buffer slice needs {}", t.data.len(), n * w));
        }
        let ax = env_axis(b, row);
        let shp = shape_of(b, row);
        let mut img = mem.download(b.offset, b.bytes)?;
        for i in 0..n {
            let mut src = t.data[i * w..(i + 1) * w].to_vec();
            if let (Some(e), Some(a)) = (perturb_env, ax) {
                if env_of(&shp, a, i) == e {
                    src = perturb(b.dtype, &src);
                }
            }
            let p = phys(b, start + i);
            img[p * w..(p + 1) * w].copy_from_slice(&src);
        }
        mem.upload(b.offset, &img)?;
    }
    // recorded draws for the case's rng sites
    let mut keep = vec![];
    let flags = u64::MAX;
    for l in launches {
        let ki = cg::kernel_info(l.kernel).ok_or(format!("unknown kernel {}", l.kernel))?;
        let mut rngs = vec![];
        for (si, site) in ki.rng.iter().enumerate() {
            let mut r = Rng { seed: 0, call: 0, injected: std::ptr::null(), injected_n: 0, site: si as u32, _pad: 0 };
            if let Some(t) = case.tensors.get(&format!("rng/{site}")) {
                let v = t.f64s();
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                let m = DevMem::new(bytes.len())?;
                m.upload(0, &bytes)?;
                r.injected = m.ptr as *const f64;
                r.injected_n = v.len() as u64;
                r.call = case.meta.get(&format!("rng_call/{site}")).and_then(|s| s.parse().ok()).unwrap_or(0);
                keep.push(m);
            }
            rngs.push(r);
        }
        let bufs = unsafe { Buffers::from_base(mem.ptr) };
        (l.f)(&bufs, index, &rngs, flags, ctl).map_err(|e| format!("launch {}: {e}", l.kernel))?;
        cuda::sync().map_err(|e| format!("{}: {e}", l.kernel))?;
    }
    let mut outs = vec![];
    for name in case.tensors.keys() {
        let Some(k) = name.strip_prefix("expect/") else { continue };
        let (b, row) = key(k);
        let (start, n) = span(b, row);
        let w = b.dtype.bytes();
        let img = mem.download(b.offset, b.bytes)?;
        let s = sentinel(b.dtype);
        let mut vals = vec![];
        let mut sen = vec![];
        for i in 0..n {
            let p = phys(b, start + i);
            let raw = &img[p * w..(p + 1) * w];
            sen.push(raw == s.as_slice());
            vals.push(decode(b.dtype, raw));
        }
        outs.push(Out { key: k.to_string(), vals, bits_sentinel: sen });
    }
    drop(keep);
    Ok(outs)
}

fn perturb(d: DType, b: &[u8]) -> Vec<u8> {
    match d {
        DType::F64 => (f64::from_le_bytes(b.try_into().unwrap()) * 1.001 + 1e-3).to_le_bytes().to_vec(),
        DType::F32 => (f32::from_le_bytes(b.try_into().unwrap()) * 1.001 + 1e-3).to_le_bytes().to_vec(),
        // integers (actions, counters): flip to a different valid-looking value
        DType::I32 => {
            let x = i32::from_le_bytes(b.try_into().unwrap());
            (if x == 0 { 1i32 } else { 0 }).to_le_bytes().to_vec()
        }
        DType::I64 => {
            let x = i64::from_le_bytes(b.try_into().unwrap());
            (if x == 0 { 1i64 } else { 0 }).to_le_bytes().to_vec()
        }
        _ => b.iter().map(|x| x ^ 1).collect(),
    }
}

/// Run one L1 case of `module` (called from `native/<module>/tests/<kernel>.rs`). Panics with
/// R8 FAIL lines on any mismatch.
pub fn run_case(manifest_dir: &str, module: &str, slot_file: &str, case: &str, launches: &[Launch]) {
    let path = Path::new(manifest_dir).join("tests/cases").join(format!("{case}.safetensors"));
    let head = format!("FAIL L1 {module}.{case}");
    let owner = format!("owner: native/{slot_file}   reproduce: cargo test -p fta-{module} -- {case}");
    if !path.exists() {
        panic!("{head}  case data missing ({})\n{owner}\nhint: the planner runs tfa baseline then tfa native new --force", path.display());
    }
    let f = st::load(&path).unwrap_or_else(|e| panic!("{head}  {e}"));
    let index: i64 = f.meta.get("index").and_then(|s| s.parse().ok()).unwrap_or(0);
    let base = run_once(&f, launches, index, None).unwrap_or_else(|e| panic!("{head}  {e}\n{owner}"));
    let mut fails = vec![];
    for o in &base {
        let (b, row) = key(&o.key);
        let exp = f.tensors[&format!("expect/{}", o.key)].f64s();
        let low = f.tensors.get(&format!("lowp/{}", o.key)).map(|t| t.f64s());
        let shp = shape_of(b, row);
        let ax = env_axis(b, row);
        if exp.len() != o.vals.len() {
            fails.push(format!("{head}  buffer={}  expect has {} elements, buffer slice {}", o.key, exp.len(), o.vals.len()));
            continue;
        }
        let mut bad = vec![];
        let mut worst = (0usize, 0f64, 0f64);
        for i in 0..exp.len() {
            let (a, e) = (o.vals[i], exp[i]);
            let lim = match &low {
                Some(l) => 2.0 * (l[i] - e).abs() + 4.0 * ulp(b.dtype, e),
                None => 1e-5 * e.abs() + 4.0 * ulp(b.dtype, e),
            };
            let err = (a - e).abs();
            let ok = if b.dtype.is_float() { err <= lim || (a.is_nan() && e.is_nan() && !o.bits_sentinel[i]) } else { a == e };
            if !ok || o.bits_sentinel[i] {
                if bad.is_empty() || err > worst.1 {
                    worst = (i, err, lim);
                }
                bad.push(i);
            }
        }
        if bad.is_empty() {
            continue;
        }
        let first = bad[0];
        let env = ax.map(|a| env_of(&shp, a, first));
        let mut line = format!("{head}  buffer={}  index={index}", o.key);
        if let Some(e) = env {
            line += &format!("  env={e}");
        }
        let err = if o.bits_sentinel[worst.0] || worst.1.is_nan() { format!("value={}", if o.bits_sentinel[worst.0] { "sentinel".to_string() } else { format!("{}", o.vals[worst.0]) }) } else { format!("err={:.1e}", worst.1) };
        line += &format!("  first_bad={:?}  {err} (limit {:.1e})  bad={}/{}", coords(&shp, first), worst.2, bad.len(), exp.len());
        let hint = if bad.iter().all(|&i| o.bits_sentinel[i]) {
            "sentinel left -> output never written".to_string()
        } else if bad.iter().any(|&i| o.bits_sentinel[i]) {
            "sentinel left in part of the output -> some elements never written (grid too small? row index?)".to_string()
        } else if let Some(a) = ax {
            let envs: std::collections::BTreeSet<usize> = bad.iter().map(|&i| env_of(&shp, a, i)).collect();
            if envs.len() == 1 {
                format!("only env {} differs -> per-env indexing", envs.iter().next().unwrap())
            } else {
                format!("{} envs differ -> formula or dtype", envs.len())
            }
        } else {
            "values differ -> formula, order of operations or dtype".to_string()
        };
        fails.push(format!("{line}\n{owner}\nhint: {hint}"));
    }
    if !fails.is_empty() {
        panic!("\n{}", fails.join("\n"));
    }
    // batch independence (R5-3): perturb the last env's inputs; other envs' outputs must not move
    let n_env = cg::N_ENV_FOR_L1;
    if n_env > 1 {
        let e = n_env - 1;
        let pert = run_once(&f, launches, index, Some(e)).unwrap_or_else(|er| panic!("{head}  {er}\n{owner}"));
        for (o, p) in base.iter().zip(&pert) {
            let (b, row) = key(&o.key);
            let Some(a) = env_axis(b, row) else { continue };
            let shp = shape_of(b, row);
            for i in 0..o.vals.len() {
                let env = env_of(&shp, a, i);
                if env != e && o.vals[i].to_bits() != p.vals[i].to_bits() && !(o.vals[i].is_nan() && p.vals[i].is_nan()) {
                    panic!(
                        "\n{head}  buffer={}  index={index}  env={env}  first_bad={:?}  changed when only env {e}'s inputs changed\n{owner}\nhint: env {env} reads another env's data -> per-env indexing / shared scratch",
                        o.key,
                        coords(&shp, i)
                    );
                }
            }
        }
    }
}

/// A slot no L1 case covers: launch it once on zeroed inputs and require no launch/kernel error.
/// Correctness of such slots is judged only by `tfa verify` (L2/L3).
pub fn smoke(kernel: &str, f: &dyn Fn(&Buffers, i64, &[Rng], u64, *const u8) -> Result<(), String>) {
    let mem = DevMem::new(cg::ARENA_BYTES + 256).unwrap_or_else(|e| panic!("FAIL L1 {kernel}  {e}"));
    mem.upload(0, &vec![0u8; cg::ARENA_BYTES + 256]).unwrap();
    let ctl = unsafe { mem.ptr.add(cg::ARENA_BYTES) } as *const u8;
    let ki = cg::kernel_info(kernel).unwrap();
    let rngs: Vec<Rng> = (0..ki.rng.len()).map(|i| Rng { seed: 0, call: 0, injected: std::ptr::null(), injected_n: 0, site: i as u32, _pad: 0 }).collect();
    let bufs = unsafe { Buffers::from_base(mem.ptr) };
    f(&bufs, 0, &rngs, u64::MAX, ctl).unwrap_or_else(|e| panic!("FAIL L1 {kernel}  launch: {e}"));
    cuda::sync().unwrap_or_else(|e| panic!("FAIL L1 {kernel}  {e}"));
    eprintln!("note: {kernel} has no L1 case; only launched (correctness: tfa verify L2/L3)");
}
