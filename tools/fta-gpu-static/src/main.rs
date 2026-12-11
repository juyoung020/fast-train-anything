use fta_gpu_static::{analyze_path, ptxas, Options};
use std::path::PathBuf;

const USAGE: &str = "usage: fta-gpu-static <cubin|fatbin|exe|dll|so> [--json] [--no-sass] [--no-cache] [--sass-all] [--sm 120] [--ptxas-log FILE]\n       fta-gpu-static --ptxas FILE   (parse a ptxas -v log only)";

fn main() {
    let mut args = std::env::args().skip(1);
    let mut path = None;
    let mut json = false;
    let mut opt = Options::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--json" => json = true,
            "--no-sass" => opt.sass = false,
            "--no-cache" => opt.use_cache = false,
            "--sass-all" => opt.sass_all = true,
            "--sm" => opt.target_sm = args.next().and_then(|v| v.parse().ok()),
            "--ptxas-log" => opt.ptxas_log = args.next().map(PathBuf::from),
            "--ptxas" => {
                let f = args.next().unwrap_or_else(|| { eprintln!("{USAGE}"); std::process::exit(2) });
                let t = String::from_utf8_lossy(&std::fs::read(&f).unwrap_or_else(|e| { eprintln!("{f}: {e}"); std::process::exit(1) })).into_owned();
                println!("{}", serde_json::to_string_pretty(&ptxas::parse(&t)).unwrap());
                return;
            }
            "-h" | "--help" => { println!("{USAGE}"); return; }
            _ => path = Some(PathBuf::from(a)),
        }
    }
    let Some(path) = path else { eprintln!("{USAGE}"); std::process::exit(2) };
    let t0 = std::time::Instant::now();
    let rep = match analyze_path(&path, &opt) {
        Ok(r) => r,
        Err(e) => { eprintln!("error: {e}"); std::process::exit(1) }
    };
    if json { println!("{}", serde_json::to_string_pretty(&rep).unwrap()); return; }
    println!("{}  hash={} cached={} ({:.1} ms)", rep.path, rep.hash, rep.cached, t0.elapsed().as_secs_f64() * 1e3);
    for c in &rep.cubins {
        println!("== sm_{} [{}] {} kernels", c.arch, c.origin, c.kernels.len());
        for w in &c.warnings { println!("   warning: {w}"); }
        for k in &c.kernels {
            println!("  {}", k.name);
            println!("    regs={} stack={}B spill st/ld={}/{}B({}) smem={}B(+{} rsv) cmem0={}B user_cmem={}B max_threads={:?} barriers={} code={}B",
                k.regs, k.stack_frame_b, k.spill_store_b, k.spill_load_b, k.spill_source, k.smem_static_b, k.smem_reserved_b,
                k.cmem_b, k.user_cmem_b, k.max_threads, k.barriers, k.code_b);
            if let Some(m) = &k.mix {
                let mut top: Vec<_> = m.hist.iter().collect();
                top.sort_by(|a, b| b.1.cmp(a.1));
                let s: Vec<String> = top.iter().take(12).map(|(k, v)| format!("{k}:{v}")).collect();
                println!("    instrs={} mix: {}", m.total, s.join(" "));
                if !m.mem_variants.is_empty() {
                    let s: Vec<String> = m.mem_variants.iter().map(|(k, v)| format!("{k}:{v}")).collect();
                    println!("    mem: {}", s.join(" "));
                }
            }
            for f in &k.flags { println!("    ! {f}"); }
        }
    }
}
