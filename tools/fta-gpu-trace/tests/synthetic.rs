//! Record → model conversion and idle-gap tests on synthetic CUPTI records (no GPU).
use cupti_sys::*;
use fta_gpu_trace::engine::{encode, Interner};
use fta_gpu_trace::format::{self, Decoder, RawRec};
use fta_gpu_trace::*;
use fta_prof_model::{GpuEventKind, Session};
use std::ffi::CString;

fn api(rt: bool, cbid: u32, corr: u32, s: u64, e: u64, tid: u32) -> CUpti_ActivityAPI {
    CUpti_ActivityAPI { kind: if rt { CUPTI_ACTIVITY_KIND_RUNTIME } else { CUPTI_ACTIVITY_KIND_DRIVER }, cbid, start: s, end: e, processId: 1, threadId: tid, correlationId: corr, returnValue: 0 }
}

/// Encode synthetic CUPTI structs exactly as the buffer callback does, write frames, decode in
/// small chunks (streaming), convert to Session.
fn build() -> (Session, format::Decoded) {
    let kname = CString::new("_Z6vecAddPKfS0_Pfi").unwrap();
    let nvname = CString::new("step").unwrap();
    let dname = CString::new("NVIDIA GeForce RTX 5070 Ti").unwrap();
    let mut it = Interner::new(None);
    let mut recs: Vec<RawRec> = vec![];
    unsafe {
        let mut dev = CUpti_ActivityDevice5::default();
        dev.kind = CUPTI_ACTIVITY_KIND_DEVICE; dev.name = dname.as_ptr(); dev.computeCapabilityMajor = 12; dev.computeCapabilityMinor = 0; dev.numMultiprocessors = 70;
        recs.push(encode(&dev as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let mut m = CUpti_ActivityMarker2::default();
        m.kind = CUPTI_ACTIVITY_KIND_MARKER; m.flags = CUPTI_ACTIVITY_FLAG_MARKER_START; m.timestamp = 900; m.id = 5; m.name = nvname.as_ptr(); m.objectId.pt.threadId = 77;
        recs.push(encode(&m as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let a = api(true, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000 as u32, 10, 1000, 1500, 77);
        recs.push(encode(&a as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let mut k = CUpti_ActivityKernel13::default();
        k.kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL; k.name = kname.as_ptr(); k.start = 2000; k.end = 5000; k.correlationId = 10; k.streamId = 7; k.contextId = 1;
        k.gridX = 256; k.gridY = 1; k.gridZ = 1; k.blockX = 128; k.blockY = 1; k.blockZ = 1; k.dynamicSharedMemory = 1024; k.registersPerThread = 32; k.graphNodeId = 0;
        recs.push(encode(&k as *const _ as *const CUpti_Activity, &mut it).unwrap());
        // host sync blocks for a long time -> GPU idle from 5000 to 105000
        let a = api(true, CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020 as u32, 11, 4000, 100000, 77);
        recs.push(encode(&a as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let mut s = CUpti_ActivitySynchronization2::default();
        s.kind = CUPTI_ACTIVITY_KIND_SYNCHRONIZATION; s.type_ = 3; s.start = 4000; s.end = 100000; s.correlationId = 11; s.contextId = 1; s.streamId = 7;
        recs.push(encode(&s as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let a = api(true, CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020 as u32, 12, 101000, 110000, 77);
        recs.push(encode(&a as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let mut c = CUpti_ActivityMemcpy7::default();
        c.kind = CUPTI_ACTIVITY_KIND_MEMCPY; c.copyKind = 1; c.srcKind = 1; c.dstKind = 3; c.bytes = 1 << 20; c.start = 105000; c.end = 109000; c.correlationId = 12; c.contextId = 1; c.streamId = 7;
        recs.push(encode(&c as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let mut o = CUpti_ActivityOverhead3::default();
        o.kind = CUPTI_ACTIVITY_KIND_OVERHEAD; o.overheadKind = CUPTI_ACTIVITY_OVERHEAD_CUPTI_BUFFER_FLUSH; o.start = 50000; o.end = 51000;
        recs.push(encode(&o as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let mut m2 = CUpti_ActivityMarker2::default();
        m2.kind = CUPTI_ACTIVITY_KIND_MARKER; m2.flags = CUPTI_ACTIVITY_FLAG_MARKER_END; m2.timestamp = 111000; m2.id = 5;
        recs.push(encode(&m2 as *const _ as *const CUpti_Activity, &mut it).unwrap());
        let mut un = CUpti_Activity::default();
        un.kind = CUPTI_ACTIVITY_KIND_PCIE;
        assert!(encode(&un, &mut it).is_none());
    }
    let mut bytes = vec![];
    format::header_frame(&mut bytes, &format::Header { version: 1, pid: 1, cupti_ts: 0, unix_ns: 1, cupti_version: 130400 });
    format::frame(&mut bytes, format::TAG_STR, &it.pending);
    format::recs_frame(&mut bytes, &recs);
    format::stats_frame(&mut bytes, &format::Stats { ts: 0, callback_ns: 1000, records: recs.len() as u64, dropped: 0, buffers: 1 });
    let mut d = Decoder::new();
    let mut n = 0;
    for ch in bytes.chunks(13) { n += d.push(ch).unwrap(); } // streaming in odd-sized chunks
    assert_eq!(n, recs.len());
    assert!(!d.has_partial());
    assert_eq!(d.out.recs, recs);
    let mut s = Session::default();
    to_session(&d.out, &Cfg::default(), &mut s);
    (s, d.out)
}

#[test]
fn record_to_model() {
    let (s, _) = build();
    assert_eq!(s.meta.gpu_name, "NVIDIA GeForce RTX 5070 Ti");
    assert_eq!(s.meta.sm, (12, 0));
    let k = s.gpu.iter().find(|e| matches!(e.kind, GpuEventKind::Kernel { .. })).unwrap();
    match &k.kind {
        GpuEventKind::Kernel { name, grid, block, smem_dyn, regs, graph_node } => {
            assert_eq!(name, "vecAdd(const float *, const float *, float *, int)");
            assert_eq!((*grid, *block, *smem_dyn, *regs, *graph_node), ([256, 1, 1], [128, 1, 1], 1024, 32, None));
        }
        _ => unreachable!(),
    }
    assert_eq!((k.start_ns, k.end_ns, k.stream, k.corr_id, k.thread), (2000, 5000, 7, 10, Some(77)));
    let m = s.gpu.iter().find(|e| matches!(e.kind, GpuEventKind::Memcpy { .. })).unwrap();
    assert_eq!(m.kind, GpuEventKind::Memcpy { kind: "HtoD pageable".into(), bytes: 1 << 20 });
    assert_eq!(m.thread, Some(77));
    let n = s.gpu.iter().find(|e| matches!(e.kind, GpuEventKind::Nvtx { .. })).unwrap();
    assert_eq!((n.kind.name(), n.start_ns, n.end_ns, n.thread), ("step".to_string(), 900, 111000, Some(77)));
    assert!(s.gpu.iter().any(|e| e.kind == GpuEventKind::Sync { kind: "StreamSynchronize".into() }));
    assert!(s.gpu.iter().any(|e| e.kind == GpuEventKind::Overhead { kind: "cupti_buffer_flush".into() }));
    // without a CUPTI library, API names fall back to "runtime:<cbid>"
    assert!(s.gpu.iter().any(|e| matches!(&e.kind, GpuEventKind::Api { name } if name.starts_with("runtime:"))));
    assert_eq!(s.kernels.len(), 1);
    assert_eq!((s.kernels[0].calls, s.kernels[0].total_ns), (1, 3000));
    assert!(s.meta.overhead_pct.unwrap() > 0.0);
    // chrome trace export works on converted data
    let t = s.to_chrome_trace();
    assert!(t["traceEvents"].as_array().unwrap().len() > 8);
}

#[test]
fn idle_gap_attribution() {
    let (s, _) = build();
    let gaps = idle_gaps(&s, 1000);
    assert_eq!(gaps.len(), 1, "{gaps:?}");
    let g = &gaps[0];
    assert_eq!((g.ctx, g.start_ns, g.end_ns), (1, 5000, 105000));
    let b = g.blame.as_ref().unwrap();
    assert!(b.name.contains(&(CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020 as u32).to_string()) || b.name.contains("Sync"), "{b:?}");
    assert_eq!(b.thread, Some(77));
    assert_eq!(b.overlap_ns, 95000);
    assert_eq!(g.next_launch.as_ref().unwrap().corr_id, 12);
    let f = &s.findings;
    assert_eq!(f.len(), 1);
    assert_eq!(f[0].id, "gpu-idle");
    assert!((f[0].severity - 100000.0 / 107000.0).abs() < 1e-9);
    assert!(idle_gaps(&s, 200000).is_empty());
}

#[test]
fn idle_gap_no_overlap_uses_preceding_api() {
    use fta_prof_model::GpuEvent;
    let mut s = Session::default();
    let k = |a, b| GpuEvent { kind: GpuEventKind::Kernel { name: "k".into(), grid: [1; 3], block: [1; 3], smem_dyn: 0, regs: 0, graph_node: None }, start_ns: a, end_ns: b, ctx: 3, ..Default::default() };
    s.gpu = vec![k(0, 10), k(5, 20), k(100, 110), GpuEvent { kind: GpuEventKind::Api { name: "cudaFree".into() }, start_ns: 2, end_ns: 18, thread: Some(9), ..Default::default() }];
    let g = idle_gaps(&s, 1);
    assert_eq!(g.len(), 1);
    assert_eq!((g[0].start_ns, g[0].end_ns), (20, 100));
    assert_eq!(g[0].blame.as_ref().unwrap().name, "cudaFree");
    assert_eq!(g[0].blame.as_ref().unwrap().overlap_ns, 0);
}

#[test]
fn control_parse() {
    use control::*;
    assert_eq!(parse("7 on 2.5\n"), Some((7, Cmd::On(Some(2.5)))));
    assert_eq!(parse("8 off"), Some((8, Cmd::Off)));
    assert_eq!(parse("9 flush"), Some((9, Cmd::Flush)));
    assert_eq!(parse("x on"), None);
    let dir = std::env::temp_dir().join(format!("fta-ctl-{}", std::process::id()));
    send(&dir, "on 3").unwrap();
    let (_, c) = parse(&std::fs::read_to_string(&dir).unwrap()).unwrap();
    assert_eq!(c, Cmd::On(Some(3.0)));
    let _ = std::fs::remove_file(dir);
}

#[test]
fn memcpy_labels() {
    use fta_gpu_trace::convert::memcpy_label;
    let r = |sub, src, dst| RawRec { kind: 2, sub, src, dst, ..Default::default() };
    assert_eq!(memcpy_label(&r(2, 3, 2)), "DtoH pinned");
    assert_eq!(memcpy_label(&r(8, 3, 3)), "DtoD");
    assert_eq!(memcpy_label(&r(1, 2, 3)), "HtoD pinned");
}

#[test]
fn bad_stream_rejected() {
    let mut d = Decoder::new();
    let mut b = vec![];
    format::frame(&mut b, format::TAG_HEADER, b"NOTMAGIC0000000000000000000000000000000000");
    assert!(d.push(&b).is_err());
}

/// Large-trace decode/convert throughput (no GPU): 1M records.
#[test]
fn throughput_1m() {
    let mut recs = Vec::with_capacity(1_000_000);
    for i in 0..1_000_000u64 {
        let k = (i % 2) as u8;
        recs.push(RawRec { kind: if k == 0 { 5 } else { 1 }, corr: (i / 2) as u32 + 1, name: 1, start: i * 1000, end: i * 1000 + 500, y: 1, ctx: 1, ..Default::default() });
    }
    let mut b = vec![];
    let mut p = vec![]; format::push_str(&mut p, 1, b"_Z1kv");
    format::frame(&mut b, format::TAG_STR, &p);
    for c in recs.chunks(50_000) { format::recs_frame(&mut b, c); }
    let t = std::time::Instant::now();
    let mut d = Decoder::new();
    for ch in b.chunks(4 << 20) { d.push(ch).unwrap(); }
    let mut s = Session::default();
    to_session(&d.out, &Cfg::default(), &mut s);
    eprintln!("1M records ({} MB) decode+convert+idle: {:?}", b.len() >> 20, t.elapsed());
    assert_eq!(s.gpu.len(), 1_000_000);
}

/// Regression (F-16 CUDA bench, CUPTI 13.3 / Windows): memcpy nodes of a CUDA graph launch came back
/// with start = end ~ 2.1e18 ns while every other record was ~4e13 ns. Such records must not reach the
/// session (they stretched idle gaps / steps to 2e15 us).
#[test]
fn garbage_device_timestamps_dropped() {
    let mut d = format::Decoded::default();
    let rec = |kind, corr, start, end| RawRec { kind, corr, start, end, stream: 7, ctx: 1, sub: 8, x: 1 << 20, ..Default::default() };
    d.recs.push(rec(format::kind::RUNTIME, 1, 39_915_000_000_000, 39_915_000_010_000));
    d.recs.push(rec(format::kind::MEMCPY, 1, 39_915_000_020_000, 39_915_000_030_000));
    d.recs.push(rec(format::kind::RUNTIME, 2, 39_916_000_000_000, 39_916_000_010_000));
    d.recs.push(rec(format::kind::MEMCPY, 2, 2_149_078_288_207_814_112, 2_149_078_288_207_814_112));
    d.recs.push(rec(format::kind::KERNEL, 2, 5, 9));
    let mut s = Session::default();
    convert::into_session(&d, &mut s);
    let dev: Vec<_> = s.gpu.iter().filter(|e| matches!(e.kind, GpuEventKind::Memcpy { .. } | GpuEventKind::Kernel { .. })).collect();
    assert_eq!(dev.len(), 1, "{dev:?}");
    assert_eq!(dev[0].start_ns, 39_915_000_020_000);
    let span = s.gpu.iter().map(|e| e.end_ns).max().unwrap() - s.gpu.iter().map(|e| e.start_ns).min().unwrap();
    assert!(span < 10_000_000_000, "span {span}");
}
