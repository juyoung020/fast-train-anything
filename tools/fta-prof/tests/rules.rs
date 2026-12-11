//! Each Finding rule: one positive and one negative synthetic session.
use fta_prof::analyze::{analyze, detect_steps, Cfg};
use fta_prof::output::{self, Bundle, RunInfo};
use fta_prof_model::*;

const US: u64 = 1_000;
const MS: u64 = 1_000_000;

fn k(name: &str, s: u64, e: u64) -> GpuEvent {
    GpuEvent { kind: GpuEventKind::Kernel { name: name.into(), grid: [1024, 1, 1], block: [256, 1, 1], smem_dyn: 0, regs: 32, graph_node: None }, start_ns: s, end_ns: e, stream: 7, ..Default::default() }
}
fn kg(name: &str, s: u64, e: u64, grid: u32, block: u32) -> GpuEvent {
    GpuEvent { kind: GpuEventKind::Kernel { name: name.into(), grid: [grid, 1, 1], block: [block, 1, 1], smem_dyn: 0, regs: 32, graph_node: None }, start_ns: s, end_ns: e, stream: 7, ..Default::default() }
}
fn api(name: &str, s: u64, e: u64) -> GpuEvent { GpuEvent { kind: GpuEventKind::Api { name: name.into() }, start_ns: s, end_ns: e, thread: Some(1), ..Default::default() } }
fn nvtx(name: &str, s: u64, e: u64) -> GpuEvent { GpuEvent { kind: GpuEventKind::Nvtx { name: name.into() }, start_ns: s, end_ns: e, thread: Some(1), ..Default::default() } }
fn memcpy(kind: &str, s: u64, e: u64) -> GpuEvent { GpuEvent { kind: GpuEventKind::Memcpy { kind: kind.into(), bytes: 1 << 20 }, start_ns: s, end_ns: e, stream: 7, ..Default::default() } }
fn fr(module: &str, func: &str, lang: Lang) -> Frame { Frame { module: module.into(), func: func.into(), lang, ..Default::default() } }
fn pyf(func: &str, file: &str) -> Frame { Frame { module: "python".into(), func: func.into(), file: Some(file.into()), line: Some(10), lang: Lang::Python } }
fn cpu(ts: u64, thread: u64, state: CpuState, stack: Vec<Frame>) -> CpuSample { CpuSample { ts_ns: ts, thread, state, stack } }

fn cfg() -> Cfg { Cfg::for_gpu("RTX 5070 Ti") }
fn ids(s: &Session) -> Vec<String> { analyze(s, &cfg()).findings.into_iter().map(|f| f.id).collect() }
fn has(s: &Session, id: &str) -> bool { ids(s).iter().any(|x| x == id) }
fn get(s: &Session, id: &str) -> Finding { analyze(s, &cfg()).findings.into_iter().find(|f| f.id == id).unwrap_or_else(|| panic!("no {id}")) }

/// 10 NVTX steps of 1 ms; one kernel per step covering `busy` of the step.
fn stepped(busy: u64) -> Session {
    let mut s = Session::default();
    for i in 0..10 {
        let t = i * MS;
        s.gpu.push(nvtx("train_step", t, t + MS));
        s.gpu.push(k("gemm", t, t + busy));
    }
    s
}

#[test]
fn steps_from_nvtx_and_period() {
    let st = detect_steps(&stepped(MS));
    assert_eq!(st.count, 10);
    assert!(st.source.starts_with("nvtx"));
    let mut s = Session::default();
    for i in 0..30 { let t = i * 100 * US; s.gpu.push(k("a", t, t + 10 * US)); s.gpu.push(k("b", t + 20 * US, t + 30 * US)); s.gpu.push(k("c", t + 40 * US, t + 50 * US)); }
    let st = detect_steps(&s);
    assert_eq!(st.source, "kernel-period:3");
    assert_eq!(st.median_ns, 100 * US);
}

#[test]
fn gpu_idle_with_host_cause() {
    let mut s = stepped(400 * US);
    for i in 0..10 {
        let t = i * MS;
        s.gpu.push(api("cudaStreamSynchronize", t + 380 * US, t + 410 * US));
        for j in 0..5 { s.cpu.push(cpu(t + 500 * US + j * 100 * US, 1, CpuState::Running, vec![fr("python314.dll", "_PyEval_EvalFrameDefault", Lang::Native), pyf("compute_reward", "env.py")])); }
    }
    let f = get(&s, "gpu-idle");
    assert!((f.severity - 0.6).abs() < 0.01, "{}", f.severity);
    assert!(f.where_.contains("compute_reward"), "{}", f.where_);
    assert!(f.evidence.contains("cudaStreamSynchronize"), "{}", f.evidence);
    assert!(f.techniques.contains(&"cuda-graph-capture".to_string()));
    let a = analyze(&s, &cfg());
    assert_eq!(a.idle_gaps[0].host[0].state, "Running");
    assert!(!has(&stepped(MS - 10 * US), "gpu-idle"));
}

#[test]
fn host_sync_in_loop() {
    let mut s = stepped(900 * US);
    for i in 0..10 { s.gpu.push(api("cudaMemcpy", i * MS + 900 * US, i * MS + 950 * US)); }
    let f = get(&s, "host-sync-in-loop");
    assert!((f.severity - 0.05).abs() < 0.001);
    let mut n = stepped(900 * US);
    n.gpu.push(api("cudaMemcpyAsync", 900 * US, 950 * US));
    assert!(!has(&n, "host-sync-in-loop"));
}

#[test]
fn small_kernel_launch_bound() {
    let mut s = Session::default();
    for i in 0..200 { let t = i * 20 * US; s.gpu.push(k("tiny", t, t + 4 * US)); }
    assert!(has(&s, "small-kernel-launch-bound"));
    let mut n = Session::default();
    for i in 0..200 { let t = i * 600 * US; n.gpu.push(k("big", t, t + 590 * US)); }
    assert!(!has(&n, "small-kernel-launch-bound"));
}

#[test]
fn memcpy_pageable_and_h2d() {
    let mut s = stepped(500 * US);
    for i in 0..10 { s.gpu.push(memcpy("HtoD Pageable->Device", i * MS + 600 * US, i * MS + 700 * US)); }
    assert!(has(&s, "memcpy-pageable"));
    assert!(has(&s, "h2d-in-step"));
    let mut n = stepped(500 * US);
    n.gpu.push(memcpy("DtoD Device->Device", 600 * US, 700 * US));
    assert!(!has(&n, "memcpy-pageable"));
    assert!(!has(&n, "h2d-in-step"));
}

fn with_metrics(m: &[(&str, f64)]) -> Session {
    let mut s = stepped(800 * US);
    s.kernels.push(KernelStat { name: "gemm".into(), metrics: m.iter().map(|(a, b)| (a.to_string(), *b)).collect(), ..Default::default() });
    s
}

#[test]
fn low_occupancy() {
    assert!(has(&with_metrics(&[("sm__warps_active.avg.pct_of_peak_sustained_active", 20.0)]), "low-occupancy"));
    assert!(!has(&with_metrics(&[("sm__warps_active.avg.pct_of_peak_sustained_active", 80.0)]), "low-occupancy"));
}

#[test]
fn register_spill() {
    let mut s = stepped(800 * US);
    s.kernels.push(KernelStat { name: "gemm".into(), static_info: Some(StaticInfo { regs: 255, spill_load_b: 64, spill_store_b: 64, ..Default::default() }), ..Default::default() });
    assert!((get(&s, "register-spill").severity - 0.8).abs() < 0.01);
    let mut n = stepped(800 * US);
    n.kernels.push(KernelStat { name: "gemm".into(), static_info: Some(StaticInfo { regs: 64, ..Default::default() }), ..Default::default() });
    assert!(!has(&n, "register-spill"));
}

#[test]
fn bank_conflict() {
    assert!(has(&with_metrics(&[("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum", 500.0), ("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", 1000.0)]), "bank-conflict"));
    assert!(!has(&with_metrics(&[("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum", 5.0), ("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", 1000.0)]), "bank-conflict"));
}

#[test]
fn uncoalesced() {
    assert!(has(&with_metrics(&[("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", 3200.0), ("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", 100.0)]), "uncoalesced"));
    assert!(!has(&with_metrics(&[("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", 400.0), ("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", 100.0)]), "uncoalesced"));
}

#[test]
fn dram_compute_latency_bound() {
    let m = |d: f64, c: f64| with_metrics(&[("dram__throughput.avg.pct_of_peak_sustained_elapsed", d), ("sm__throughput.avg.pct_of_peak_sustained_elapsed", c)]);
    let bound = |s: &Session| ids(s).into_iter().filter(|x| x.ends_with("-bound")).collect::<Vec<_>>();
    assert_eq!(bound(&m(85.0, 30.0)), vec!["dram-bound"]);
    assert_eq!(bound(&m(20.0, 90.0)), vec!["compute-bound"]);
    assert_eq!(bound(&m(10.0, 15.0)), vec!["latency-bound"]);
    let mid = m(50.0, 50.0);
    assert!(!has(&mid, "dram-bound") && !has(&mid, "compute-bound") && !has(&mid, "latency-bound"));
    // contract SOL path (no counters)
    let mut s = stepped(800 * US);
    s.kernels.push(KernelStat { name: "gemm".into(), sol: Some(Sol { achieved_bw_pct: 90.0, achieved_flops_pct: 5.0, bound: "memory".into(), ..Default::default() }), ..Default::default() });
    assert!(get(&s, "dram-bound").evidence.contains("contract SOL"));
}

#[test]
fn tail_effect() {
    // 70 SMs, 256 threads/block -> 8 blocks/SM -> 560 blocks/wave. 600 blocks = 1.07 waves.
    let mut s = Session::default();
    for i in 0..10 { let t = i * MS; s.gpu.push(nvtx("step", t, t + MS)); s.gpu.push(kg("reduce", t, t + 900 * US, 600, 256)); }
    assert!(has(&s, "tail-effect"));
    let mut n = Session::default();
    for i in 0..10 { let t = i * MS; n.gpu.push(nvtx("step", t, t + MS)); n.gpu.push(kg("reduce", t, t + 900 * US, 1120, 256)); }
    assert!(!has(&n, "tail-effect"));
}

#[test]
fn throttle() {
    let dev = |clk: u32, r: &[&str]| DeviceSample { sm_clock_mhz: clk, throttle: r.iter().map(|x| x.to_string()).collect(), ..Default::default() };
    let mut s = Session::default();
    s.device = (0..10).map(|i| if i < 5 { dev(2800, &[]) } else { dev(1800, &["sw_power_cap"]) }).collect();
    assert!(has(&s, "throttle"));
    let mut n = Session::default();
    n.device = (0..10).map(|_| dev(2800, &["gpu_idle"])).collect();
    assert!(!has(&n, "throttle"));
}

fn cpu_session(f: impl Fn(u64) -> CpuSample) -> Session { Session { cpu: (0..200).map(f).collect(), ..Default::default() } }

#[test]
fn cpu_oversubscription() {
    assert!(has(&cpu_session(|i| cpu(i * MS, i % 40, if i % 3 == 0 { CpuState::Ready } else { CpuState::Running }, vec![fr("app", "work", Lang::Native)])), "cpu-oversubscription"));
    assert!(!has(&cpu_session(|i| cpu(i * MS, 1, CpuState::Running, vec![fr("app", "work", Lang::Native)])), "cpu-oversubscription"));
}

#[test]
fn lock_contention() {
    let s = cpu_session(|i| cpu(i * MS, 1, if i % 2 == 0 { CpuState::Waiting { reason: "lock".into() } } else { CpuState::Running }, vec![fr("ntdll", "RtlAcquireSRWLockExclusive", Lang::Native)]));
    assert!((get(&s, "lock-contention").severity - 0.5).abs() < 0.01);
    assert!(!has(&cpu_session(|i| cpu(i * MS, 1, CpuState::Waiting { reason: "io".into() }, vec![fr("kernel32", "ReadFile", Lang::Native)])), "lock-contention"));
}

#[test]
fn python_overhead() {
    assert!(has(&cpu_session(|i| cpu(i * MS, 1, CpuState::Running, vec![pyf("step", "train.py")])), "python-overhead"));
    assert!(!has(&cpu_session(|i| cpu(i * MS, 1, CpuState::Running, vec![pyf("step", "train.py"), fr("cublas64_13.dll", "gemm", Lang::Native)])), "python-overhead"));
}

#[test]
fn data_loader_stall() {
    let s = cpu_session(|i| cpu(i * MS, 1, if i % 4 == 0 { CpuState::Waiting { reason: "queue".into() } } else { CpuState::Running },
        if i % 4 == 0 { vec![pyf("_next_data", "torch/utils/data/dataloader.py"), pyf("get", "queue.py"), fr("kernel32", "WaitForSingleObject", Lang::Native)] } else { vec![fr("app", "work", Lang::Native)] }));
    assert!((get(&s, "data-loader-stall").severity - 0.25).abs() < 0.01);
    assert!(!has(&cpu_session(|i| cpu(i * MS, 1, CpuState::Waiting { reason: "sleep".into() }, vec![pyf("sleep", "train.py")])), "data-loader-stall"));
}

#[test]
fn every_rule_has_a_test_and_techniques() {
    let src = include_str!("rules.rs");
    for r in fta_prof::analyze::RULE_IDS {
        assert!(src.matches(&format!("\"{r}\"")).count() >= 2, "rule {r} needs positive + negative test");
        assert!(!fta_prof::techniques::for_rule(r).is_empty());
    }
}

fn bundle(s: Session) -> Bundle { fta_prof::finalize(s, &cfg(), None, RunInfo { mode: "trace".into(), wall_s: 1.0, budget_s: 60.0, stop: "test".into(), ..Default::default() }) }

#[test]
fn summary_under_8kb_even_when_huge() {
    let mut s = stepped(300 * US);
    for i in 0..5000u64 { s.gpu.push(k(&format!("kernel_{i}_{}", "x".repeat(200)), 20 * MS + i * 10 * US, 20 * MS + i * 10 * US + 3 * US)); }
    for i in 0..3000u64 { s.cpu.push(cpu(i * 3 * US, i % 7, CpuState::Running, vec![pyf(&"deep_python_function_name".repeat(10), "a_very_long_file_name_for_testing.py")])); }
    let b = bundle(s);
    let t = std::time::Instant::now();
    let v = output::summary(&b);
    let len = serde_json::to_vec(&v).unwrap().len();
    eprintln!("summary {len} bytes in {:?}", t.elapsed());
    assert!(len <= output::SUMMARY_MAX, "{len}");
    assert!(v["findings"].as_array().is_some_and(|f| !f.is_empty()));
    assert!(v["verdict"].is_string());
}

#[test]
fn chrome_trace_valid_and_files_roundtrip() {
    let mut s = stepped(400 * US);
    s.cpu.push(cpu(500 * US, 1, CpuState::Running, vec![pyf("f", "a.py")]));
    let b = bundle(s);
    let dir = std::env::temp_dir().join(format!("fta-prof-test-{}", std::process::id()));
    output::save(&dir, &b).unwrap();
    let t: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("trace.json")).unwrap()).unwrap();
    let ev = t["traceEvents"].as_array().unwrap();
    for e in ev {
        let ph = e["ph"].as_str().unwrap();
        assert!(["X", "M", "i", "C", "s", "f"].contains(&ph), "{ph}");
        assert!(e["pid"].is_number());
        if ph == "X" { assert!(e["ts"].as_f64().unwrap() >= 0.0 && e["dur"].as_f64().unwrap() >= 0.0 && e["name"].is_string()); }
    }
    assert!(ev.iter().any(|e| e["name"] == "GPU idle"));
    assert!(ev.iter().any(|e| e["cat"] == "step"));
    let back = output::load_session(&dir).unwrap();
    assert_eq!(back, b.session);
    std::fs::remove_file(dir.join("session.bin")).unwrap();
    assert_eq!(output::load_session(&dir).unwrap(), b.session);
    assert!(std::fs::read_to_string(dir.join("report.md")).unwrap().contains("gpu-idle"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn diff_two_sessions() {
    let a = bundle(stepped(400 * US));
    let mut s = Session::default();
    for i in 0..10 { let t = i * 500 * US; s.gpu.push(nvtx("train_step", t, t + 500 * US)); s.gpu.push(k("gemm", t, t + 200 * US)); s.gpu.push(k("new_fused", t + 200 * US, t + 500 * US)); }
    let b = bundle(s);
    let d = fta_prof::diff::diff(&a, &b, 20);
    assert_eq!(d["verdict"], "faster");
    assert!((d["step_us"]["speedup"].as_f64().unwrap() - 2.0).abs() < 1e-9);
    let ks = d["kernels"].as_array().unwrap();
    let g = ks.iter().find(|x| x["name"] == "gemm").unwrap();
    assert_eq!(g["delta_us_per_step"], -200.0);
    assert_eq!(ks.iter().find(|x| x["name"] == "new_fused").unwrap()["status"], "added");
    assert!(d["findings_fixed"].as_array().unwrap().iter().any(|x| x.as_str().unwrap().starts_with("gpu-idle")));
}

#[test]
fn big_session_analysis_is_fast() {
    let mut s = Session::default();
    for i in 0..20_000u64 { let t = i * 100 * US; s.gpu.push(nvtx("step", t, t + 100 * US)); for j in 0..10 { s.gpu.push(k(["a", "b", "c", "d", "e"][j as usize % 5], t + j * 9 * US, t + j * 9 * US + 8 * US)); } }
    for i in 0..200_000u64 { s.cpu.push(cpu(i * 10 * US, i % 4, CpuState::Running, vec![pyf("f", "a.py")])); }
    let t = std::time::Instant::now();
    let a = analyze(&s, &cfg());
    eprintln!("220k gpu events + 200k cpu samples analyzed in {:?}, {} findings", t.elapsed(), a.findings.len());
    assert!(t.elapsed().as_secs_f64() < 5.0);
}

/// `page-faults` is a collector finding (fta-cpu-prof): finalize keeps it and maps its techniques; it is never invented.
#[test]
fn page_faults_from_collector() {
    let mut s = stepped(300 * US);
    s.findings.push(Finding { id: "page-faults".into(), severity: 0.05, where_: "pid 1".into(), evidence: "5000 page faults/s".into(), ..Default::default() });
    let b = bundle(s);
    let f = b.session.findings.iter().find(|f| f.id == "page-faults").expect("page-faults kept");
    assert!(f.techniques.iter().any(|t| t == "numa-first-touch"));
    assert!(!bundle(stepped(300 * US)).session.findings.iter().any(|f| f.id == "page-faults"));
}

// ---- comm / graph / memory / multi-rank rules

fn kc(name: &str, s: u64, e: u64, stream: u32) -> GpuEvent { GpuEvent { stream, ..k(name, s, e) } }

#[test]
fn comm_exposed() {
    // compute 0..400 us, all-reduce 200..800 us on another stream: 200 us hidden, 400 us exposed per step
    let mut s = Session::default();
    for i in 0..10 { let t = i * MS; s.gpu.push(nvtx("train_step", t, t + MS)); s.gpu.push(k("gemm", t, t + 400 * US)); s.gpu.push(kc("ncclDevKernel_AllReduce_Sum_f32_RING_LL", t + 200 * US, t + 800 * US, 9)); }
    let f = get(&s, "comm-exposed");
    assert!((f.severity - 0.4).abs() < 0.02, "{f:?}");
    let b = analyze(&s, &cfg()).breakdown;
    assert!((b.comm_pct - 60.0).abs() < 1.0 && (b.comm_overlapped_pct - 20.0).abs() < 1.0 && (b.compute_pct - 40.0).abs() < 1.0, "{b:?}");
    // fully hidden communication: no finding
    let mut s = Session::default();
    for i in 0..10 { let t = i * MS; s.gpu.push(nvtx("train_step", t, t + MS)); s.gpu.push(k("gemm", t, t + 900 * US)); s.gpu.push(kc("ncclDevKernel_AllReduce", t + 100 * US, t + 800 * US, 9)); }
    assert!(!has(&s, "comm-exposed"));
}

/// Step with `n` launches of `api_us` each and `n` kernels of `k_us` each, back to back on the host.
fn launchy(n: u64, api_us: u64, k_us: u64, graph: bool) -> Session {
    let mut s = Session::default();
    for i in 0..10 {
        let t = i * MS;
        s.gpu.push(nvtx("train_step", t, t + MS));
        if graph { s.gpu.push(api("cudaGraphLaunch", t, t + 5 * US)); }
        for j in 0..n {
            let a = t + j * api_us * US;
            if !graph { s.gpu.push(api("cudaLaunchKernel", a, a + api_us * US)); }
            s.gpu.push(k("tiny", a + api_us * US, a + (api_us + k_us) * US));
        }
    }
    s
}

#[test]
fn cuda_graph_candidate() {
    let s = launchy(40, 6, 3, false);
    let f = get(&s, "cuda-graph-candidate");
    assert!(f.severity > 0.2 && f.where_.contains("40 kernel launches"), "{f:?}");
    assert!(!has(&launchy(40, 6, 3, true), "cuda-graph-candidate"), "already uses graphs");
    assert!(!has(&launchy(4, 6, 200, false), "cuda-graph-candidate"), "few big kernels");
}

#[test]
fn graph_reinstantiate() {
    let mut s = launchy(10, 5, 5, true);
    for i in 0..10 { let t = i * MS; s.gpu.push(api("cudaStreamBeginCapture", t + 600 * US, t + 610 * US)); s.gpu.push(api("cudaGraphInstantiate", t + 620 * US, t + 900 * US)); }
    let f = get(&s, "graph-reinstantiate");
    assert!(f.severity > 0.25, "{f:?}");
    assert!(!has(&launchy(10, 5, 5, true), "graph-reinstantiate"));
}

#[test]
fn gpu_oom() {
    let mut s = stepped(500 * US);
    assert!(!has(&s, "gpu-oom"));
    s.memory.snapshots.push(MemSnapshot { ts_ns: 9 * MS, reason: "oom".into(), requested: 1 << 40, live_bytes: 3 << 30, live_count: 2, peak_bytes: 3 << 30,
        segments: vec![MemSegment { addr: 0x7000, bytes: 2 << 30, alloc_ns: 1 }, MemSegment { addr: 0x9000, bytes: 1 << 30, alloc_ns: 2 }] });
    let f = get(&s, "gpu-oom");
    assert!(f.evidence.contains("2048.0 MiB") && f.where_.contains("1048576.0 MiB"), "{f:?}");
}

#[test]
fn alloc_in_step() {
    let mut s = stepped(500 * US);
    for i in 0..10 { let t = i * MS + 600 * US; s.memory.events.push(MemEvent { ts_ns: t, op: MemOp::Alloc, addr: 0x10, bytes: 4 << 20, api: "cudaMalloc_v3020".into(), ..Default::default() }); s.gpu.push(api("cudaMalloc", t, t + 100 * US)); }
    let f = get(&s, "alloc-in-step");
    assert!((f.severity - 0.1).abs() < 0.01, "{f:?}");
    let mut s = stepped(500 * US);
    s.memory.events.push(MemEvent { ts_ns: 100, op: MemOp::Alloc, addr: 0x10, bytes: 4 << 20, ..Default::default() });
    assert!(!has(&s, "alloc-in-step"), "one allocation at start-up is not a per-step allocation");
}

#[test]
fn straggler_rank_merge() {
    use fta_prof::ranks::{merge, RankStep, RankSummary};
    let r = |rank: u32, extra: u64| RankSummary { rank, host: "h".into(), steps: (0..40).map(|i| { let c = 8 * MS + extra + (i % 5) * 10 * US; RankStep { dur_ns: 11 * MS, comm_ns: 11 * MS - c - 200 * US, compute_ns: c } }).collect(), ..Default::default() };
    let v = merge(&[r(0, 0), r(1, 2 * MS), r(2, 0)], 5);
    let f = &v["findings"][0];
    assert_eq!(f["id"], "straggler-rank");
    assert_eq!(f["where_"], "rank 1 (h)");
    assert_eq!(merge(&[r(0, 0), r(1, 0), r(2, 0)], 5)["findings"].as_array().unwrap().len(), 0, "balanced ranks: no {}", "straggler-rank");
}
