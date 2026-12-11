//! A1 foundation tests: arena, stream/event, graph, guard.
mod common;
use common::*;
use fta_core::arena::Arena;
use fta_core::graph::Graph;
use fta_core::guard;

#[test]
fn arena_offsets_aligned_and_named() {
    let ctx = cpu();
    let s = ctx.stream("main").unwrap();
    let mut a = Arena::new(&ctx);
    a.set_redzones(false);
    let x = a.alloc::<f32>("obs", 1000).unwrap();
    let y = a.alloc::<u8>("done", 3).unwrap();
    let z = a.alloc::<f64>("params", 7).unwrap();
    a.freeze(&ctx, &s).unwrap();
    let lay = a.layout();
    let names: Vec<_> = lay.entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["obs", "done", "params"]);
    for e in &lay.entries {
        assert_eq!(e.offset % 256, 0, "{} not 256-aligned", e.name);
    }
    // no overlap between whole-run buffers
    for (i, e) in lay.entries.iter().enumerate() {
        for f in &lay.entries[i + 1..] {
            assert!(e.offset + e.bytes <= f.offset || f.offset + f.bytes <= e.offset);
        }
    }
    assert_eq!(a.get(x).len, 1000);
    assert_eq!(a.get(y).ptr % 256, 0);
    assert_eq!(a.name_of(z), "params");
    // views alias the same memory
    let v = a.get(x).slice(10, 5);
    assert_eq!(v.ptr, a.get(x).ptr + 40);
}

#[test]
fn arena_live_ranges_alias_only_when_disjoint() {
    let ctx = cpu();
    let s = ctx.stream("main").unwrap();
    let mut a = Arena::new(&ctx);
    a.set_redzones(false);
    let p = a.alloc_live::<f32>("act_fwd", 1024, 0..=1).unwrap();
    let q = a.alloc_live::<f32>("act_bwd", 1024, 2..=3).unwrap();
    let r = a.alloc_live::<f32>("tmp", 1024, 1..=2).unwrap();
    a.freeze(&ctx, &s).unwrap();
    assert_eq!(a.get(p).ptr, a.get(q).ptr, "disjoint lifetimes share bytes");
    assert_ne!(a.get(p).ptr, a.get(r).ptr);
    assert_ne!(a.get(q).ptr, a.get(r).ptr);
}

#[test]
fn arena_alloc_after_freeze_errors() {
    let ctx = cpu();
    let s = ctx.stream("main").unwrap();
    let mut a = Arena::new(&ctx);
    a.alloc::<f32>("a", 4).unwrap();
    a.freeze(&ctx, &s).unwrap();
    let e = a.alloc::<f32>("b", 4).unwrap_err();
    assert!(e.0.contains("after freeze"), "{e}");
}

#[test]
fn arena_redzone_detects_overrun() {
    let ctx = cpu();
    let s = ctx.stream("main").unwrap();
    let mut a = Arena::new(&ctx);
    a.set_redzones(true);
    let x = a.alloc::<f32>("x", 64).unwrap(); // 256 B exactly
    let _y = a.alloc::<f32>("y", 64).unwrap();
    a.freeze(&ctx, &s).unwrap();
    assert!(a.check_redzones(&ctx, &s).unwrap().is_empty());
    unsafe {
        let p = a.get(x).ptr as *mut f32;
        *p.add(64) = 1.0; // one past the end
    }
    assert_eq!(a.check_redzones(&ctx, &s).unwrap(), vec!["x".to_string()]);
}

#[test]
fn guard_panics_on_sync_in_step() {
    if !guard::trapping() {
        eprintln!("release build without FTA_GUARD=1: guard counts only");
        return;
    }
    let ctx = cpu();
    let s = ctx.stream("main").unwrap();
    s.sync().unwrap(); // outside: fine
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = guard::step_scope();
        s.sync().unwrap();
    }));
    let msg = r.unwrap_err();
    let m = msg.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(m.contains("Sync inside step_scope") && m.contains("foundation.rs"), "{m}");
    // allocation and blocking D2H also trap
    let mut a = Arena::new(&ctx);
    let b = a.alloc::<f32>("b", 4).unwrap();
    a.freeze(&ctx, &s).unwrap();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = guard::step_scope();
        ctx.download(&s, a.get(b)).unwrap();
    }));
    assert!(r.is_err());
}

#[test]
fn guard_counts_per_step() {
    let ctx = cpu();
    let s = ctx.stream("main").unwrap();
    guard::reset();
    {
        let _g = guard::step_scope();
        guard::note(guard::Kind::Launch);
        guard::note(guard::Kind::Launch);
    }
    s.sync().unwrap();
    let c = guard::step_counters();
    assert_eq!((c.launches, c.syncs, c.allocs), (2, 0, 0));
    assert_eq!(guard::counters().syncs, 1);
}

#[test]
#[ignore = "gpu"]
fn graph_replays_kernel() {
    let Some(ctx) = gpu() else { return };
    let s = ctx.stream("main").unwrap();
    let mut a = Arena::new(&ctx);
    let x = a.alloc::<u32>("x", 1 << 20).unwrap();
    let ctl = a.alloc::<fta_core::types::StepCtl>("ctl", 1).unwrap();
    a.freeze(&ctx, &s).unwrap();
    let (xd, cd) = (a.get(x), a.get(ctl));
    let g = Graph::capture(&ctx, &s, &a, |s| {
        ctx.fill_u32(s, xd, 7)?;
        fta_core::runner::step_advance(&ctx, s, cd)
    })
    .unwrap();
    assert!(g.nodes >= 2);
    // capture enqueues nothing: x still zero
    s.sync().unwrap();
    assert_eq!(ctx.download(&s, xd.slice(0, 4)).unwrap(), vec![0; 4]);
    guard::reset();
    for _ in 0..10 {
        let _g = guard::step_scope();
        g.launch_checked(&s, &a).unwrap();
    }
    let c = guard::step_counters();
    assert_eq!((c.launches, c.syncs), (10, 0));
    s.sync().unwrap();
    assert_eq!(ctx.download(&s, xd.slice((1 << 20) - 4, 4)).unwrap(), vec![7; 4]);
    assert_eq!(ctx.download(&s, cd).unwrap()[0].step, 10);
    // bench: replay overhead of a 2-node graph
    let ms = time_ms(&ctx, &s, 1000, || g.launch(&s).unwrap());
    bench_out("graph", &format!("replay 2-node graph (4 MiB fill + step counter): {:.2} us/launch", ms * 1e3));
}

#[test]
#[ignore = "gpu"]
fn arena_gpu_redzone_and_census() {
    let Some(ctx) = gpu() else { return };
    let s = ctx.stream("main").unwrap();
    let mut a = Arena::new(&ctx);
    a.set_redzones(true);
    let x = a.alloc::<u32>("x", 64).unwrap();
    a.freeze(&ctx, &s).unwrap();
    assert!(a.check_redzones(&ctx, &s).unwrap().is_empty());
    let over = unsafe { fta_core::types::Dev::<u32>::from_raw(a.get(x).ptr, 65) };
    ctx.fill_u32(&s, over, 1).unwrap();
    assert_eq!(a.check_redzones(&ctx, &s).unwrap(), vec!["x".to_string()]);
    // cross-stream ordering via event
    let s2 = ctx.stream("side").unwrap();
    ctx.fill_u32(&s, a.get(x), 3).unwrap();
    let e = s.record().unwrap();
    s2.wait(&e).unwrap();
    assert_eq!(ctx.download(&s2, a.get(x)).unwrap()[63], 3);
}
