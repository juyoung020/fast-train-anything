use crate::kbench::{gpu_skip_reason, native_bin, run_native, skipped, tagged_json};
use crate::native_cli::Env;
use crate::util::Outcome;
use crate::util::Res;
use clap::Args;
use serde_json::{json, Value as J};
use std::path::PathBuf;

pub const LOST_BYTES_SLACK: u64 = 2 << 20;

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa native graph-check` - capture the step as a CUDA graph and assert zero host syncs and allocations inside it and graph replay == eager step")]
pub struct GraphCheckArgs {
    #[arg(help = "native binary (default: native/run.cmd on Windows, else native/run)")]
    #[arg(long)]
    pub run: Option<PathBuf>,
    #[arg(help = "graph replays watched for syncs and device allocations")]
    #[arg(long, default_value_t = 20)]
    pub steps: u64,
    #[arg(long, default_value = ".tfa/graph_check.json")]
    pub out: PathBuf,
    #[arg(long, help = "end-measurement job directory: read its graph_check_*.txt instead of launching the program")]
    pub from: Option<PathBuf>,
}

pub fn job_file(dir: &std::path::Path, prefix: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && n.ends_with(".txt"))).collect();
    v.sort();
    v
}

fn n(j: &J, k: &str) -> u64 {
    j[k].as_u64().unwrap_or(0)
}

pub fn judge(r: &J) -> Vec<String> {
    let mut p = vec![];
    if r["capture_ok"] != true {
        let e = r["capture_error"].as_str().unwrap_or("");
        let l = e.to_lowercase();
        let why = if l.contains("captur") || l.contains("not permitted") || l.contains("900") || l.contains("901") || l.contains("906") {
            "CUDA refused a call while the step was being captured: a host sync (cudaStreamSynchronize/cudaDeviceSynchronize), a blocking copy or an allocation runs inside a slot"
        } else {
            "graph capture failed"
        };
        p.push(format!("{why}: {e}"));
    }
    for (k, what) in [("syncs_in_capture", "host syncs"), ("d2h_in_capture", "blocking device->host copies"), ("allocs_in_capture", "allocations"), ("h2d_in_capture", "host->device copies")] {
        if n(r, k) > 0 {
            p.push(format!("{} {what} inside the captured step", n(r, k)));
        }
    }
    if r["capture_ok"] == true && r["replay_equals_eager"] != true {
        p.push(format!("graph replay differs from the eager step at arena byte {} (buffer {}) -> a slot depends on launch-time host state", r["first_diff_byte"], r["first_diff_buffer"].as_str().unwrap_or("?")));
    }
    if n(r, "syncs_in_replay") > 0 {
        p.push(format!("{} host syncs during {} graph replays", n(r, "syncs_in_replay"), n(r, "replay_steps")));
    }
    if n(r, "allocs_in_replay") > 0 {
        p.push(format!("{} allocations during graph replays", n(r, "allocs_in_replay")));
    }
    if n(r, "device_bytes_lost_in_replay") > LOST_BYTES_SLACK {
        p.push(format!("device free memory fell by {} bytes over {} replays -> memory is allocated inside the step", n(r, "device_bytes_lost_in_replay"), n(r, "replay_steps")));
    }
    p
}

pub fn run(env: &Env, a: &GraphCheckArgs) -> Res<Outcome> {
    let bin = native_bin(env, &a.run);
    let from = a.from.as_ref().map(|d| env.path(d)).and_then(|d| job_file(&d, "graph_check_").into_iter().next());
    let text = match from {
        Some(f) => std::fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))?,
        None => {
            if let Some(why) = gpu_skip_reason() {
                return Ok(skipped("native graph-check", &why));
            }
            let r = run_native(env, &bin, &["--fta-graph-check".to_string(), "--iters".into(), a.steps.to_string()], &[("FTA_GUARD", "0".into())], 600.0)?;
            format!("{}\n{}", r.stdout, r.stderr)
        }
    };
    let Some(rep) = tagged_json(&text, "FTA_GRAPH_CHECK") else {
        return Ok(Outcome::fail(&format!("{} --fta-graph-check gave no FTA_GRAPH_CHECK line: {}", bin.display(), crate::util::clip(text.trim(), 400)), "regenerate the native program (tfa native new) so its runner has --fta-graph-check"));
    };
    let problems = judge(&rep);
    let pass = problems.is_empty();
    let mut data = rep.clone();
    data["problems"] = json!(problems);
    let out = env.path(&a.out);
    if let Some(d) = out.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    std::fs::write(&out, serde_json::to_string_pretty(&data).unwrap_or_default()).map_err(|e| e.to_string())?;
    let mut t = vec![format!(
        "native graph-check: {}  capture {}  nodes {}  replay==eager {}  syncs/allocs in step {}/{}",
        if pass { "PASS" } else { "FAIL" },
        if rep["capture_ok"] == true { "ok" } else { "FAILED" },
        rep["nodes"],
        rep["replay_equals_eager"],
        n(&rep, "syncs_in_capture") + n(&rep, "d2h_in_capture") + n(&rep, "syncs_in_replay"),
        n(&rep, "allocs_in_capture") + n(&rep, "allocs_in_replay")
    )];
    for p in &problems {
        t.push(format!("  FAIL {p}"));
    }
    t.push(format!("  details: {}", a.out.display()));
    Ok(Outcome::new(if pass { "pass" } else { "fail" }, data, t.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clean() -> J {
        json!({"capture_ok": true, "nodes": 12, "replay_equals_eager": true, "syncs_in_capture": 0, "d2h_in_capture": 0, "h2d_in_capture": 0, "allocs_in_capture": 0, "launches_in_capture": 12, "replay_steps": 20, "syncs_in_replay": 0, "allocs_in_replay": 0, "device_bytes_lost_in_replay": 0})
    }

    #[test]
    fn clean_step_passes() {
        assert!(judge(&clean()).is_empty());
    }

    #[test]
    fn stream_synchronize_inside_step_fails() {
        let r = json!({"capture_ok": false, "capture_error": "slot sim_step: cudaStreamSynchronize: operation not permitted when stream is capturing (900)", "syncs_in_capture": 1, "d2h_in_capture": 0, "allocs_in_capture": 0, "h2d_in_capture": 0});
        let p = judge(&r);
        assert!(p.iter().any(|x| x.contains("host sync")), "{p:?}");
        assert!(p.iter().any(|x| x.contains("1 host syncs inside the captured step")), "{p:?}");
    }

    #[test]
    fn replay_mismatch_and_hidden_allocation_fail() {
        let mut r = clean();
        r["replay_equals_eager"] = json!(false);
        r["first_diff_byte"] = json!(4096);
        r["first_diff_buffer"] = json!("rew_buf");
        assert!(judge(&r).iter().any(|x| x.contains("rew_buf")));
        let mut r = clean();
        r["device_bytes_lost_in_replay"] = json!(64u64 << 20);
        assert!(judge(&r).iter().any(|x| x.contains("allocated inside the step")));
        let mut r = clean();
        r["device_bytes_lost_in_replay"] = json!(4096);
        assert!(judge(&r).is_empty());
    }
}
