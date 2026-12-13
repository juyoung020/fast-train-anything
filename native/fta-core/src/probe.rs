use crate::arena::Arena;
use crate::guard;
use crate::io::{self, Json};
use crate::runner::{RngArg, Runner, Slots};
use crate::stream::Event;
use crate::types::*;
use crate::verify_harness::{parse_cases, Case, VerifyHarness};
use std::path::Path;

pub const L2_FLUSH_BYTES: usize = 128 << 20;

fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn philox_rng<S: Slots>(r: &Runner<'_, S>, k: usize, seed: u64) -> Vec<RngArg> {
    r.slots.kernels()[k].rng.iter().map(|site| RngArg { seed, call: 0, injected: std::ptr::null(), injected_n: 0, site: crate::philox::site_id(site), _pad: 0 }).collect()
}

pub fn kbench_cases(all: &[Case], kernel: &str, max: usize) -> Vec<Case> {
    all.iter().filter(|c| c.layer == "L1" && !c.name.contains('~') && c.run.iter().any(|k| k == kernel)).take(max.max(1)).cloned().collect()
}

pub fn kbench<S: Slots>(r: &mut Runner<'_, S>, in_dir: Option<&Path>, kernel: &str, iters: u64, max_cases: usize) -> Res<String> {
    let k = r.slots.kernel_index(kernel).ok_or_else(|| Error(format!("kbench: no kernel {kernel} (kernels: {})", r.slots.kernels().iter().map(|k| k.name).collect::<Vec<_>>().join(", "))))?;
    let cases: Vec<Case> = match in_dir {
        Some(d) if d.join("cases.json").exists() => {
            let staged = parse_cases(&Json::parse(&String::from_utf8_lossy(&io::read_file(&d.join("cases.json"))?))?)?;
            kbench_cases(&staged.cases, kernel, max_cases)
        }
        _ => vec![],
    };
    let mut flush = Arena::new(&r.ctx);
    flush.set_redzones(false);
    let fb = flush.alloc::<u8>("l2_flush", L2_FLUSH_BYTES)?;
    flush.freeze(&r.ctx, r.s())?;
    let fdev = flush.get(fb);
    let t0 = Event::new(true, false)?;
    let t1 = Event::new(true, false)?;
    let iters = iters.max(1);
    let mut us: Vec<f64> = vec![];
    let source;
    if cases.is_empty() {
        source = "init_state";
        r.init_state()?;
        let snap = r.arena.snapshot(&r.ctx, r.s())?;
        let rng = philox_rng(r, k, r.seed);
        for i in 0..=iters {
            r.arena.restore(&r.ctx, r.s(), &snap)?;
            r.ctx.memset(r.s(), fdev, (i & 0xff) as u8)?;
            r.s().record_into(&t0)?;
            r.launch(k, 0, &rng, r.s())?;
            r.s().record_into(&t1)?;
            t1.sync()?;
            if i > 0 {
                us.push(t0.elapsed_ms(&t1)? as f64 * 1e3);
            }
        }
    } else {
        source = "l1";
        if let Some(d) = in_dir {
            io::restrict_reads(Some(d));
        }
        let res = (|| -> Res<()> {
            let dir = in_dir.unwrap_or(Path::new("."));
            let mut h = VerifyHarness::new(r, dir, vec![], "rng");
            for c in &cases {
                let img = h.input_image(c)?;
                let idx = c.index.unwrap_or(0);
                let before: Vec<usize> = c.run.iter().take_while(|n| n.as_str() != kernel).filter_map(|n| h.r.slots.kernel_index(n)).collect();
                for i in 0..=iters {
                    h.upload_image(&img)?;
                    for &b in &before {
                        let rng = philox_rng(h.r, b, c.seed);
                        h.r.launch(b, idx, &rng, h.r.s())?;
                    }
                    let rng = philox_rng(h.r, k, c.seed);
                    h.r.ctx.memset(h.r.s(), fdev, (i & 0xff) as u8)?;
                    h.r.s().record_into(&t0)?;
                    h.r.launch(k, idx, &rng, h.r.s())?;
                    h.r.s().record_into(&t1)?;
                    t1.sync()?;
                    if i > 0 {
                        us.push(t0.elapsed_ms(&t1)? as f64 * 1e3);
                    }
                }
            }
            Ok(())
        })();
        io::restrict_reads(None);
        res?;
    }
    let names: Vec<String> = cases.iter().map(|c| esc(&c.name)).collect();
    let samples: Vec<String> = us.iter().map(|v| format!("{v:.4}")).collect();
    Ok(format!(
        "FTA_KBENCH {{\"kernel\":{},\"source\":\"{source}\",\"cases\":[{}],\"iters\":{iters},\"l2_flush_bytes\":{},\"us\":[{}]}}",
        esc(kernel),
        names.join(","),
        L2_FLUSH_BYTES,
        samples.join(",")
    ))
}

pub fn graph_check<S: Slots>(r: &mut Runner<'_, S>, steps: u64) -> Res<String> {
    r.init_state()?;
    guard::reset();
    let cap = r.capture();
    let c = guard::step_counters();
    let mut f: Vec<String> = vec![
        format!("\"syncs_in_capture\":{}", c.syncs),
        format!("\"d2h_in_capture\":{}", c.d2h),
        format!("\"h2d_in_capture\":{}", c.h2d),
        format!("\"allocs_in_capture\":{}", c.allocs),
        format!("\"launches_in_capture\":{}", c.launches),
    ];
    if let Err(e) = cap {
        f.push("\"capture_ok\":false".into());
        f.push(format!("\"capture_error\":{}", esc(&e.0)));
        return Ok(format!("FTA_GRAPH_CHECK {{{}}}", f.join(",")));
    }
    f.push("\"capture_ok\":true".into());
    f.push(format!("\"nodes\":{}", r.stats.graph_nodes));
    let snap = r.arena.snapshot(&r.ctx, r.s())?;
    r.enqueue_step()?;
    let eager = r.arena.snapshot(&r.ctx, r.s())?;
    r.arena.restore(&r.ctx, r.s(), &snap)?;
    r.step()?;
    let graphed = r.arena.snapshot(&r.ctx, r.s())?;
    r.ctx.sync()?;
    match eager.iter().zip(&graphed).position(|(a, b)| a != b) {
        None if eager.len() == graphed.len() => f.push("\"replay_equals_eager\":true".into()),
        p => {
            let at = p.unwrap_or(eager.len().min(graphed.len()));
            f.push("\"replay_equals_eager\":false".into());
            f.push(format!("\"first_diff_byte\":{at}"));
            f.push(format!("\"first_diff_buffer\":{}", esc(&r.owner_of(at))));
        }
    }
    let (free_a, total) = r.ctx.mem_info()?;
    guard::reset();
    for _ in 0..steps.max(1) {
        r.step()?;
    }
    let sc = guard::step_counters();
    r.ctx.sync()?;
    let (free_b, _) = r.ctx.mem_info()?;
    f.push(format!("\"replay_steps\":{}", steps.max(1)));
    f.push(format!("\"syncs_in_replay\":{}", sc.syncs + sc.d2h));
    f.push(format!("\"allocs_in_replay\":{}", sc.allocs));
    f.push(format!("\"device_bytes_lost_in_replay\":{}", free_a.saturating_sub(free_b)));
    f.push(format!("\"device_total_bytes\":{total}"));
    Ok(format!("FTA_GRAPH_CHECK {{{}}}", f.join(",")))
}
