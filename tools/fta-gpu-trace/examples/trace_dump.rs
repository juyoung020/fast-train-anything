//! Decode a trace file and print per-kernel totals as JSON lines: `trace_dump <trace.bin>`.
fn main() {
    let p = std::env::args().nth(1).expect("usage: trace_dump <trace.bin>");
    let cfg = fta_gpu_trace::Cfg { trace_file: Some(p.into()), ..Default::default() };
    let mut s = fta_prof_model::Session::default();
    let t = std::time::Instant::now();
    fta_gpu_trace::collect(&cfg, &mut s).unwrap();
    eprintln!("decoded {} events in {:?}; gpu={} sm={:?} overhead_pct={:?}", s.gpu.len(), t.elapsed(), s.meta.gpu_name, s.meta.sm, s.meta.overhead_pct);
    let mut durs: std::collections::BTreeMap<String, Vec<u64>> = Default::default();
    for e in &s.gpu { if let fta_prof_model::GpuEventKind::Kernel { name, .. } = &e.kind { durs.entry(name.clone()).or_default().push(e.dur_ns()); } }
    for k in &s.kernels {
        let v = durs.get_mut(&k.name).unwrap(); v.sort_unstable();
        println!("{{\"name\":{:?},\"calls\":{},\"total_ns\":{},\"median_ns\":{},\"min_ns\":{}}}", k.name, k.calls, k.total_ns, v[v.len() / 2], v[0]);
    }
    let mut by: std::collections::BTreeMap<String, (u64, u64)> = Default::default();
    for e in &s.gpu { let x = by.entry(e.kind.category().to_string()).or_default(); x.0 += 1; x.1 += e.dur_ns(); }
    eprintln!("{by:?}");
}
