use fta_gpu_metrics::deep::{DeepOut, HotPc};
use fta_gpu_static::sass::split_functions;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub struct Opts {
    pub path: Option<PathBuf>,
    pub kernel: Option<String>,
    pub from: Option<PathBuf>,
    pub top: usize,
    pub listing: bool,
    pub sm: Option<u32>,
}

type Listing = BTreeMap<String, Vec<(u32, String)>>;

pub fn opcode(ins: &str) -> &str {
    let mut it = ins.split_whitespace();
    let mut op = it.next().unwrap_or("");
    if op.starts_with('@') { op = it.next().unwrap_or(""); }
    op
}

fn base(ins: &str) -> &str { opcode(ins).split('.').next().unwrap_or("") }

pub fn classes(ins: &str) -> Vec<&'static str> {
    let op = opcode(ins);
    let b = base(ins);
    let mut v = vec![];
    if matches!(b, "DADD" | "DMUL" | "DFMA" | "DSETP" | "DMNMX" | "DMMA") || op.contains(".F64") || (b == "MUFU" && op.contains("64")) { v.push("fp64"); }
    if matches!(b, "LDL" | "STL") { v.push("local"); }
    if matches!(b, "LDS" | "STS" | "LDSM" | "STSM" | "ATOMS") { v.push("shared"); }
    if matches!(b, "LDG" | "STG" | "LDGSTS" | "ATOMG" | "RED" | "LD" | "ST" | "ATOM") { v.push("global"); }
    if b == "BAR" { v.push("barrier"); }
    v
}

fn producer(instrs: &[(u32, String)], idx: usize, want: &[&str]) -> Option<usize> {
    (idx.saturating_sub(24)..=idx).rev().find(|&j| want.contains(&base(&instrs[j].1)))
}

pub fn dominant(stall: &BTreeMap<String, u32>) -> Option<(&str, f64)> {
    let tot: u32 = stall.values().sum();
    stall.iter().filter(|(r, _)| !matches!(r.as_str(), "selected" | "not_selected")).max_by_key(|(_, n)| **n)
        .map(|(r, n)| (r.as_str(), *n as f64 / tot.max(1) as f64))
}

pub struct Diag { pub causes: Vec<&'static str>, pub why: String, pub producer: Option<usize> }

pub fn diagnose(instrs: &[(u32, String)], idx: usize, stall: &BTreeMap<String, u32>) -> Diag {
    let ins = &instrs[idx].1;
    let own = classes(ins);
    let mut causes: Vec<&'static str> = vec![];
    let mut why = vec![];
    let mut prod = None;
    let dom = dominant(stall).map(|d| d.0).unwrap_or("");
    let at = |j: usize| format!("+{:#x} `{}`", instrs[j].0, instrs[j].1);
    match dom {
        "long_scoreboard" => {
            if let Some(j) = producer(instrs, idx, &["LDL", "LDG", "LD", "ATOMG", "ATOM", "TEX", "TLD", "LDGSTS"]) {
                prod = Some(j);
                if base(&instrs[j].1) == "LDL" { causes.push("local-memory"); why.push(format!("long scoreboard: waits on a local-memory load {} (register spill or stack array)", at(j))); }
                else { causes.push("long-scoreboard"); why.push(format!("long scoreboard: waits on the global-memory load {}", at(j))); }
            } else { causes.push("long-scoreboard"); why.push("long scoreboard: waits on an L1TEX (global/local/texture) result".into()); }
        }
        "short_scoreboard" | "mio_throttle" => {
            if let Some(j) = producer(instrs, idx, &["LDS", "STS", "LDSM", "STSM", "ATOMS"]) {
                prod = Some(j);
                causes.push("bank-conflict");
                why.push(format!("{dom}: waits on the shared-memory access {} (MIO queue: bank conflicts or too many shared accesses)", at(j)));
            } else if let Some(j) = producer(instrs, idx, &["MUFU"]) {
                prod = Some(j);
                causes.push("mufu");
                why.push(format!("{dom}: waits on the special-function op {}", at(j)));
            } else { causes.push("short-scoreboard"); why.push(format!("{dom}: waits on an MIO result (shared memory, MUFU, or fp64 on GeForce)")); }
        }
        "lg_throttle" => { causes.push("lsu-queue"); why.push("lg throttle: LSU queue full of global/local instructions (vectorize, cut LDL/STL)".into()); }
        "barrier" => { causes.push("barrier-wait"); why.push("barrier: warps wait at __syncthreads for slower warps of the block".into()); }
        "math_pipe_throttle" => { causes.push("math-pipe"); why.push("math pipe throttle: the execution pipe of this instruction is saturated".into()); }
        "" => {}
        r => { why.push(format!("{r}")); }
    }
    let fp64_near = (idx.saturating_sub(4)..=idx).any(|j| classes(&instrs[j].1).contains(&"fp64"));
    if own.contains(&"fp64") || fp64_near { causes.push("fp64"); why.push("fp64 instruction here: 1/64 FP32 rate on GeForce parts".into()); }
    if own.contains(&"local") && !causes.contains(&"local-memory") { causes.push("local-memory"); why.push("local-memory access (LDL/STL): spill or stack array".into()); }
    causes.dedup();
    Diag { causes, why: why.join("; "), producer: prod }
}

pub fn load_hot(dir: &Path) -> Result<(Vec<HotPc>, Option<u32>), String> {
    let cands = [dir.join("metrics.json"), dir.join("deep").join("metrics.json")];
    let p = cands.iter().find(|p| p.exists()).ok_or_else(|| format!("no deep result in {} (expected metrics.json or deep/metrics.json from `fta-prof run --mode deep`)", dir.display()))?;
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let d: DeepOut = serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", p.display()))?;
    let sm = crate::output::load_session(dir).ok().filter(|s| s.meta.sm.0 > 0).map(|s| s.meta.sm.0 * 10 + s.meta.sm.1);
    Ok((d.hot, sm))
}

fn listing_of(path: &Path, sm: Option<u32>) -> Result<(u32, Listing), String> {
    let mut l = Listing::new();
    let mut arch = 0;
    for (a, t) in fta_gpu_static::sass_listings(path, sm)? { arch = a; l.extend(split_functions(&t)); }
    Ok((arch, l))
}

fn top_stalls(stall: &BTreeMap<String, u32>, n: usize) -> Value {
    let tot: u32 = stall.values().sum::<u32>().max(1);
    let mut v: Vec<_> = stall.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    Value::Object(v.into_iter().take(n).map(|(r, c)| (r.clone(), json!((1000.0 * *c as f64 / tot as f64).round() / 1000.0))).collect())
}

pub fn map_hot(instrs: &[(u32, String)], hot: &[&HotPc]) -> (Vec<Value>, BTreeMap<&'static str, (u32, u64)>, BTreeMap<String, u64>, usize) {
    let mut rows = vec![];
    let mut issues: BTreeMap<&'static str, (u32, u64)> = BTreeMap::new();
    let mut stall: BTreeMap<String, u64> = BTreeMap::new();
    let mut unmapped = 0;
    for h in hot {
        for (r, n) in &h.stall { *stall.entry(r.clone()).or_default() += *n as u64; }
        let Some(idx) = instrs.iter().position(|(o, _)| *o as u64 == h.pc_offset) else { unmapped += 1; continue };
        let d = diagnose(instrs, idx, &h.stall);
        for c in &d.causes { let e = issues.entry(c).or_default(); e.0 += 1; e.1 += h.samples; }
        rows.push(json!({
            "pc_offset": format!("{:#x}", h.pc_offset), "sass": instrs[idx].1, "source": h.source, "samples": h.samples, "frac": (h.frac * 1000.0).round() / 1000.0,
            "stall": top_stalls(&h.stall, 3), "dominant": dominant(&h.stall).map(|d| d.0), "causes": d.causes, "why": d.why,
            "producer": d.producer.map(|j| json!({"pc_offset": format!("{:#x}", instrs[j].0), "sass": instrs[j].1})),
        }));
    }
    (rows, issues, stall, unmapped)
}

fn sites(instrs: &[(u32, String)], class: &str) -> (usize, Vec<String>) {
    let v: Vec<_> = instrs.iter().filter(|(_, i)| classes(i).contains(&class)).collect();
    (v.len(), v.iter().take(5).map(|(o, i)| format!("+{o:#x} {i}")).collect())
}

pub fn run(o: &Opts) -> Result<Value, String> {
    let re = o.kernel.as_deref().map(regex::Regex::new).transpose().map_err(|e| e.to_string())?;
    let (hot, run_sm) = match &o.from { Some(d) => load_hot(d)?, None => (vec![], None) };
    let sm = o.sm.or(run_sm);
    let mut warnings = vec![];
    let mut cubins: Vec<PathBuf> = o.path.iter().cloned().collect();
    if o.path.is_none() {
        for h in &hot { if let Some(c) = &h.cubin { let p = PathBuf::from(c); if p.exists() && !cubins.contains(&p) { cubins.push(p); } } }
        if cubins.is_empty() { return Err("disasm needs a binary/cubin, or --from <deep dir> whose hot PCs name a cubin".into()); }
    }
    let mut statics: HashMap<String, fta_gpu_static::KernelStatic> = HashMap::new();
    let mut listing = Listing::new();
    let mut arch = 0;
    for c in &cubins {
        let opt = fta_gpu_static::Options { sass: false, target_sm: sm, ..Default::default() };
        match fta_gpu_static::analyze_path(c, &opt) {
            Ok(rep) => { for (n, k) in rep.kernels_for(sm) { statics.entry(n).or_insert_with(|| k.clone()); } }
            Err(e) => warnings.push(format!("static {}: {e}", c.display())),
        }
        match listing_of(c, sm) { Ok((a, l)) => { arch = arch.max(a); for (k, v) in l { listing.entry(k).or_insert(v); } } Err(e) => warnings.push(format!("sass {}: {e}", c.display())) }
    }
    let mut hot_listing: HashMap<String, Listing> = HashMap::new();
    for h in &hot {
        if let Some(c) = &h.cubin { if !hot_listing.contains_key(c) && Path::new(c).exists() {
            match listing_of(Path::new(c), sm) { Ok((_, l)) => { hot_listing.insert(c.clone(), l); } Err(e) => warnings.push(format!("sass {c}: {e}")) }
        } }
    }
    let mut by_fn: BTreeMap<String, Vec<&HotPc>> = BTreeMap::new();
    for h in &hot { by_fn.entry(if h.function.is_empty() { h.kernel.clone() } else { h.function.clone() }).or_default().push(h); }
    let mut names: Vec<String> = listing.keys().cloned().collect();
    for f in by_fn.keys() { if !names.contains(f) { names.push(f.clone()); } }
    let mut kernels = vec![];
    let mut unmapped_total = 0;
    let (mut with_spills, mut flagged) = (0, 0);
    for f in names {
        let dn = fta_prof_model::demangle::demangle(&f);
        if let Some(r) = &re { if !r.is_match(&f) && !r.is_match(&dn) { continue; } }
        let hs = by_fn.get(&f).cloned().unwrap_or_default();
        let own = hs.iter().find_map(|h| h.cubin.as_ref().and_then(|c| hot_listing.get(c)).and_then(|l| l.get(&f)));
        let Some(instrs) = own.or_else(|| listing.get(&f)) else { warnings.push(format!("{dn}: hot PCs but no SASS found")); unmapped_total += hs.len(); continue };
        let (mut rows, issues, stall, unmapped) = map_hot(instrs, &hs);
        unmapped_total += unmapped;
        rows.sort_by(|a, b| b["samples"].as_u64().cmp(&a["samples"].as_u64()));
        rows.truncate(o.top);
        let st = statics.get(&f);
        let spills = st.map(|k| k.spill_load_b + k.spill_store_b).unwrap_or(0);
        if spills > 0 { with_spills += 1; }
        let counts: BTreeMap<&str, usize> = ["fp64", "local", "shared", "global", "barrier"].iter().map(|c| (*c, sites(instrs, c).0)).collect();
        if spills > 0 || !issues.is_empty() || counts["fp64"] > 0 || counts["local"] > 0 { flagged += 1; }
        let total: u64 = hs.iter().map(|h| h.samples).sum();
        let mut k = json!({
            "kernel": crate::output::clip(&dn, 200), "function": crate::output::clip(&f, 200), "instructions": instrs.len(), "counts": counts,
            "static": st.map(|k| json!({"regs": k.regs, "spill_load_b": k.spill_load_b, "spill_store_b": k.spill_store_b, "stack_frame_b": k.stack_frame_b, "smem_static_b": k.smem_static_b, "flags": k.flags})),
            "fp64_sites": sites(instrs, "fp64").1, "local_sites": sites(instrs, "local").1,
            "hot_samples": total, "stall": stall, "issues": issues.iter().map(|(c, (n, s))| json!({"cause": c, "hot_pcs": n, "samples": s})).collect::<Vec<_>>(),
            "hot": rows,
        });
        if o.listing {
            let hot_at: HashMap<u64, u64> = hs.iter().map(|h| (h.pc_offset, h.samples)).collect();
            k["sass"] = json!(instrs.iter().take(2000).map(|(off, i)| match hot_at.get(&(*off as u64)) { Some(n) => format!("{off:05x} [{n:>6}] {i}"), None => format!("{off:05x}          {i}") }).collect::<Vec<_>>());
        }
        kernels.push(k);
    }
    kernels.sort_by(|a, b| b["hot_samples"].as_u64().cmp(&a["hot_samples"].as_u64()));
    Ok(json!({
        "verdict": if flagged > 0 { "bottleneck" } else { "clean" }, "binary": o.path.as_ref().map(|p| p.display().to_string()), "arch": arch,
        "kernels_total": kernels.len(), "kernels_with_spills": with_spills, "kernels_flagged": flagged,
        "hot_from": o.from.as_ref().map(|p| p.display().to_string()), "hot_pcs": hot.len(), "hot_unmapped": unmapped_total,
        "kernels": kernels, "warnings": warnings,
    }))
}

pub fn human(v: &Value) -> String {
    let mut t = format!("{}: {} kernel(s), {} flagged, {} with spills, sm_{}\n", v["verdict"].as_str().unwrap_or(""), v["kernels_total"], v["kernels_flagged"], v["kernels_with_spills"], v["arch"]);
    for k in v["kernels"].as_array().into_iter().flatten() {
        t.push_str(&format!("\n{}  ({} instrs, counts {})\n", k["kernel"].as_str().unwrap_or(""), k["instructions"], k["counts"]));
        if !k["static"].is_null() { t.push_str(&format!("  static {}\n", k["static"])); }
        for i in k["issues"].as_array().into_iter().flatten() { t.push_str(&format!("  issue {} ({} hot pcs, {} samples)\n", i["cause"].as_str().unwrap_or(""), i["hot_pcs"], i["samples"])); }
        for h in k["hot"].as_array().into_iter().flatten() {
            t.push_str(&format!("  {} {:>5.1}% {:<40} {}\n      {}\n", h["pc_offset"].as_str().unwrap_or(""), h["frac"].as_f64().unwrap_or(0.0) * 100.0, h["sass"].as_str().unwrap_or(""), h["source"].as_str().unwrap_or(""), h["why"].as_str().unwrap_or("")));
        }
        for l in k["sass"].as_array().into_iter().flatten() { t.push_str(&format!("    {}\n", l.as_str().unwrap_or(""))); }
    }
    for w in v["warnings"].as_array().into_iter().flatten() { t.push_str(&format!("warning: {}\n", w.as_str().unwrap_or(""))); }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = r#"
	.text._Z4stepPdPfi:
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   LDG.E R2, desc[UR4][R2.64] ;
        /*0030*/                   FADD R4, R2, 1 ;
        /*0040*/                   STS [R0], R4 ;
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0060*/                   LDS R5, [R0+0x4] ;
        /*0070*/                   FMUL R6, R5, R5 ;
        /*0080*/                   STL [R1], R6 ;
        /*0090*/                   LDL R7, [R1] ;
        /*00a0*/                   F2F.F64.F32 R8, R7 ;
        /*00b0*/                   DMUL R10, R8, R8 ;
        /*00c0*/                   STG.E.64 desc[UR4][R12.64], R10 ;
        /*00d0*/                   EXIT ;
"#;

    fn hot(off: u64, samples: u64, stall: &[(&str, u32)]) -> HotPc {
        HotPc { kernel: "step(double*, float*, int)".into(), function: "_Z4stepPdPfi".into(), pc_offset: off, samples, frac: samples as f64 / 100.0,
            stall: stall.iter().map(|(r, n)| (r.to_string(), *n)).collect(), source: Some("k.cu:7".into()), ..Default::default() }
    }

    #[test]
    fn classes_of_sass() {
        assert_eq!(classes("DMUL R10, R8, R8"), vec!["fp64"]);
        assert_eq!(classes("F2F.F64.F32 R8, R7"), vec!["fp64"]);
        assert_eq!(classes("@P0 LDL R7, [R1]"), vec!["local"]);
        assert_eq!(classes("LDS R5, [R0+0x4]"), vec!["shared"]);
        assert_eq!(classes("STG.E.64 desc[UR4][R12.64], R10"), vec!["global"]);
        assert_eq!(classes("BAR.SYNC.DEFER_BLOCKING 0x0"), vec!["barrier"]);
        assert!(classes("FADD R4, R2, 1").is_empty());
    }

    #[test]
    fn stall_mapping_on_fixture() {
        let l = split_functions(FIXTURE);
        let ins = &l["_Z4stepPdPfi"];
        let hs = [hot(0x30, 50, &[("long_scoreboard", 40), ("selected", 10)]), hot(0x70, 20, &[("short_scoreboard", 15), ("wait", 5)]),
            hot(0xa0, 15, &[("long_scoreboard", 12)]), hot(0xb0, 10, &[("math_pipe_throttle", 8)]), hot(0x60, 5, &[("barrier", 5)]), hot(0x999, 1, &[("wait", 1)])];
        let refs: Vec<&HotPc> = hs.iter().collect();
        let (rows, issues, stall, unmapped) = map_hot(ins, &refs);
        assert_eq!(unmapped, 1);
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0]["causes"], json!(["long-scoreboard"]));
        assert_eq!(rows[0]["producer"]["pc_offset"], "0x20");
        assert_eq!(rows[0]["dominant"], "long_scoreboard");
        assert_eq!(rows[1]["causes"], json!(["bank-conflict"]));
        assert_eq!(rows[1]["producer"]["sass"], "LDS R5, [R0+0x4]");
        assert_eq!(rows[2]["causes"], json!(["local-memory", "fp64"]));
        assert_eq!(rows[3]["causes"], json!(["math-pipe", "fp64"]));
        assert_eq!(rows[4]["causes"], json!(["barrier-wait"]));
        assert_eq!(issues["fp64"], (2, 25));
        assert_eq!(issues["local-memory"], (1, 15));
        assert_eq!(stall["long_scoreboard"], 52);
    }

    #[test]
    fn dominant_skips_selected() {
        let s: BTreeMap<String, u32> = [("selected".to_string(), 90), ("wait".to_string(), 10)].into_iter().collect();
        assert_eq!(dominant(&s).unwrap().0, "wait");
    }

    #[test]
    fn hot_from_deep_dir() {
        let d = std::env::temp_dir().join(format!("fta-disasm-test-{}", std::process::id()));
        std::fs::create_dir_all(d.join("deep")).unwrap();
        let out = DeepOut { hot: vec![hot(0x30, 5, &[("long_scoreboard", 5)])], ..Default::default() };
        std::fs::write(d.join("deep").join("metrics.json"), serde_json::to_vec(&out).unwrap()).unwrap();
        let (h, _) = load_hot(&d).unwrap();
        assert_eq!(h[0].pc_offset, 0x30);
        assert!(load_hot(&d.join("nope")).is_err());
        let _ = std::fs::remove_dir_all(d);
    }
}
