//! `tfa spec ask "<question>" --module m` — Task C2. A worker (who never sees the reference) asks for a
//! spec detail. The question is appended to `.tfa/baseline/questions.jsonl` as
//! `{"id","t","module","question","status":"open"}`; the planner answers by adding an entry to
//! `spec.yaml` and appending `{"answer_to": <id>, "spec_keys": [...], "text": ...}` (never code). H1 relays
//! the answer. `--wait S` polls up to S seconds for that answer line.
use crate::native_cli::{Env, SpecAskArgs};
use crate::unit::Outcome;
use crate::util::{append_jsonl, now, read_jsonl, Res};
use serde_json::{json, Value as J};

fn answer(rows: &[J], id: &str) -> Option<J> {
    rows.iter().find(|r| r["answer_to"].as_str() == Some(id)).cloned()
}

pub fn run(env: &Env, a: &SpecAskArgs) -> Res<Outcome> {
    let q = a.question.trim();
    if q.is_empty() {
        return Ok(Outcome::fail("empty question", "tfa spec ask \"<what you need to know>\" --module <m>"));
    }
    let path = env.path(&a.questions);
    let rows = if path.exists() { read_jsonl(&path)? } else { vec![] };
    let n = rows.iter().filter(|r| r.get("question").is_some()).count() + 1;
    let id = format!("q{n}");
    let module = a.module.clone().or_else(|| std::env::var("FTA_MODULE").ok());
    let row = json!({"id": id, "t": now(), "module": module, "question": q, "status": "open"});
    append_jsonl(&path, &row)?;
    if a.wait > 0.0 {
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs_f64() < a.wait {
            if let Some(ans) = answer(&read_jsonl(&path).unwrap_or_default(), &id) {
                let text = format!("answered {id}: {}\nread {} ({})", ans["text"].as_str().unwrap_or(""), a.spec.display(),
                    ans["spec_keys"].as_array().map(|v| v.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default());
                return Ok(Outcome::new("pass", json!({"id": id, "answer": ans}), text));
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
    }
    let text = format!("asked {id}{}: the planner adds the answer to {} (no code); you are told when it lands",
        module.as_deref().map(|m| format!(" (module {m})")).unwrap_or_default(), a.spec.display());
    Ok(Outcome::info(json!({"id": id, "questions": path.display().to_string(), "status": "open"}), text))
}
