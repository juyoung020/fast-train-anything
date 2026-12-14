use crate::contract_types::{Contract, Dim, Lifetime, Step};
use crate::native_cli::{paths, ContractCheckArgs, Env};
use crate::placement_types::Vocab;
use crate::spec_types::Spec;
use crate::util::Outcome;
use crate::util::Res;
use serde::Serialize;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct Problem {
    pub rule: String,
    pub msg: String,
    pub fix: String,
}

fn p(rule: &str, msg: String, fix: impl Into<String>) -> Problem {
    Problem { rule: rule.into(), msg, fix: fix.into() }
}

pub fn technique_ids(index: &Path, techniques_md: Option<&Path>) -> Res<BTreeSet<String>> {
    let t = std::fs::read_to_string(index).map_err(|e| format!("{}: {e}", index.display()))?;
    let v: serde_json::Value = serde_json::from_str(&t).map_err(|e| format!("{}: {e}", index.display()))?;
    let mut ids: BTreeSet<String> = v["techniques"].as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
    if let Some(md) = techniques_md.and_then(|p| std::fs::read_to_string(p).ok()) {
        for l in md.lines() {
            if let Some(id) = l.strip_prefix("| ").and_then(|l| l.split(" |").next()).map(str::trim) {
                if !id.is_empty() && id != "id" && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') {
                    ids.insert(id.to_string());
                }
            }
        }
    }
    Ok(ids)
}

pub fn flat_order(order: &[Step]) -> Vec<String> {
    fn go(s: &[Step], out: &mut Vec<String>) {
        for x in s {
            match x {
                Step::Kernel(k) => out.push(k.clone()),
                Step::Repeat(r) => go(&r.body, out),
            }
        }
    }
    let mut v = vec![];
    go(order, &mut v);
    v
}

pub const MAX_PHASES: usize = 16;

pub fn check(c: &Contract, spec: Option<&Spec>, vocab: &Vocab, techniques: &BTreeSet<String>) -> Vec<Problem> {
    let mut out = well_formed(c, spec, vocab, techniques);
    out.extend(round_trips(c));
    out
}

pub fn well_formed(c: &Contract, spec: Option<&Spec>, vocab: &Vocab, techniques: &BTreeSet<String>) -> Vec<Problem> {
    let mut out = vec![];
    let modules: BTreeSet<&str> = c.modules.keys().map(String::as_str).collect();
    let module_ok = |m: &str| modules.contains(m);

    for (k, d) in &c.dims {
        match c.eval(d) {
            Ok(v) if v >= 1.0 && v.fract() == 0.0 => {}
            Ok(v) => out.push(p("dims", format!("dim {k} = {v}: not a positive integer"), "make the expression divide exactly")),
            Err(e) => out.push(p("dims", format!("dim {k}: {e}"), "define every dim used in the expression")),
        }
    }
    let mut seen = BTreeSet::new();
    for b in &c.buffers {
        if !seen.insert(b.name.as_str()) {
            out.push(p("owner", format!("buffer={} declared twice", b.name), "one declaration per buffer, one owner_module"));
        }
        if !module_ok(&b.owner_module) {
            out.push(p("module", format!("buffer={} owner_module={} not in modules", b.name, b.owner_module), "declare the module under modules:"));
        }
        for r in &b.readers {
            if !module_ok(r) {
                out.push(p("module", format!("buffer={} reader {r} not in modules", b.name), "declare the module under modules:"));
            }
        }
        for s in &b.shape {
            match c.eval(s) {
                Ok(v) if v >= 1.0 && v.fract() == 0.0 => {}
                Ok(v) => out.push(p("dims", format!("buffer={} shape entry {} = {v}", b.name, show(s)), "shape entries must be positive integers")),
                Err(e) => out.push(p("dims", format!("buffer={}: {e}", b.name), "define every dim used in the shape")),
            }
        }
    }

    let mut kseen = BTreeSet::new();
    for k in &c.kernels {
        if !kseen.insert(k.name.as_str()) {
            out.push(p("kernel", format!("kernel={} declared twice", k.name), "kernel names are unique"));
        }
        if !vocab.has_slot(&k.slot) {
            let kinds: Vec<&str> = vocab.slot_kinds.iter().map(|w| w.name.as_str()).collect();
            out.push(p("slot", format!("kernel={} slot={} is not a slot kind", k.name, k.slot), format!("use one of {}", kinds.join(" "))));
        }
        for part in &k.parts {
            if !vocab.has_part(part) {
                out.push(p("part", format!("kernel={} part={part} is not an fta-core part", k.name), "use a vocab.yaml parts name"));
            }
        }
        let mut pseen = BTreeSet::new();
        for ph in &k.phases {
            let ident = ph.chars().next().is_some_and(|ch| ch.is_ascii_alphabetic() || ch == '_') && ph.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_');
            if !ident {
                out.push(p("phase", format!("kernel={} phase={ph:?} is not an identifier", k.name), "phase names are C identifiers ([A-Za-z_][A-Za-z0-9_]*)"));
            }
            if !pseen.insert(ph.as_str()) {
                out.push(p("phase", format!("kernel={} phase={ph} listed twice", k.name), "phase names are unique within a kernel"));
            }
        }
        if let Some(d) = &k.loop_dim {
            match c.eval(d) {
                Ok(v) if v >= 1.0 && v.fract() == 0.0 => {}
                _ => out.push(p("loop", format!("kernel={} loop {d:?} is not a positive integer dim", k.name), "loop names a dim (or expression) the kernel iterates inside one launch, e.g. loop: t_len")),
            }
            if k.launch.kind != crate::contract_types::LaunchKind::Kernel {
                out.push(p("loop", format!("kernel={} has loop but launch kind is not kernel", k.name), "an in-kernel loop belongs to a CUDA kernel launch"));
            }
        }
        if k.phases.len() > MAX_PHASES {
            out.push(p("phase", format!("kernel={} has {} phases (max {MAX_PHASES})", k.name, k.phases.len()), format!("time at most {MAX_PHASES} phases per kernel; merge small ones")));
        }
        if !k.phases.is_empty() && k.launch.kind != crate::contract_types::LaunchKind::Kernel {
            out.push(p("phase", format!("kernel={} has phases but launch kind is not kernel", k.name), "phases time code inside one CUDA kernel; drop them from library and copy launches"));
        }
        if !module_ok(&k.module) {
            out.push(p("module", format!("kernel={} module={} not in modules", k.name, k.module), "declare the module under modules:"));
        }
        for b in k.reads.iter().chain(&k.writes) {
            if c.buffer(b).is_none() {
                out.push(p("buffer", format!("kernel={} buffer={b} not declared", k.name), "add it to buffers:"));
            }
        }
        if let Some(s) = spec {
            for site in &k.rng {
                if s.rng_site(site).is_none() {
                    out.push(p("rng", format!("kernel={} rng site {site} not in spec.yaml rng_sites", k.name), "use the recorded site name <calling fn>.<method>"));
                }
            }
        }
    }

    for k in &c.kernels {
        for b in &k.writes {
            if let Some(buf) = c.buffer(b) {
                if buf.owner_module != k.module {
                    let other: Vec<&str> = c.kernels.iter().filter(|o| o.module == buf.owner_module && o.writes.contains(b)).map(|o| o.name.as_str()).collect();
                    let with = if other.is_empty() { String::new() } else { format!(" (owner writers: {})", other.join(",")) };
                    out.push(p(
                        "owner",
                        format!("buffer={b} written by kernel={} (module {}) but owned by {}{with}", k.name, k.module, buf.owner_module),
                        "one writer module per buffer: move the kernel, or split the buffer",
                    ));
                }
            }
        }
        for b in &k.reads {
            if let Some(buf) = c.buffer(b) {
                if buf.owner_module != k.module && !buf.readers.contains(&k.module) {
                    out.push(p(
                        "reader",
                        format!("buffer={b} read by kernel={} (module {}) but {} is not in its readers", k.name, k.module, k.module),
                        format!("add {} to buffers.{b}.readers", k.module),
                    ));
                }
            }
        }
    }

    let ord = flat_order(&c.order);
    for n in &ord {
        if c.kernel(n).is_none() {
            out.push(p("order", format!("order names kernel={n}, which is not declared"), "declare it under kernels:"));
        }
    }
    for n in &c.setup {
        if c.kernel(n).is_none() {
            out.push(p("order", format!("setup names kernel={n}, which is not declared"), "declare it under kernels:"));
        }
    }
    for k in &c.kernels {
        if !ord.contains(&k.name) && !c.setup.contains(&k.name) {
            out.push(p("order", format!("kernel={} never runs (not in order)", k.name), "add it to order: or remove it"));
        }
    }
    fn dims_in(order: &[Step], out: &mut Vec<Dim>) {
        for s in order {
            if let Step::Repeat(r) = s {
                out.push(r.repeat.clone());
                dims_in(&r.body, out);
            }
        }
    }
    let mut reps = vec![];
    dims_in(&c.order, &mut reps);
    for d in reps {
        if let Err(e) = c.eval(&d) {
            out.push(p("order", format!("repeat {}: {e}", show(&d)), "repeat counts are dims"));
        }
    }
    fn occ(s: &[Step], name: &str, depth: usize, out: &mut Vec<usize>) {
        for x in s {
            match x {
                Step::Kernel(k) if k == name => out.push(depth),
                Step::Kernel(_) => {}
                Step::Repeat(r) => occ(&r.body, name, depth + 1, out),
            }
        }
    }
    for k in &c.kernels {
        for s in k.rng_once.iter().filter(|s| !k.rng.contains(s)) {
            out.push(p("rng", format!("kernel={} rng_once site {s} is not in its rng list", k.name), "list the site under rng: too; rng_once marks which of them draw once per launch"));
        }
        if !k.rng_once.is_empty() && k.loop_dim.is_none() {
            out.push(p("rng", format!("kernel={} has rng_once but no loop:", k.name), "rng_once is for a loop: kernel whose site draws once per launch; without loop: every site already draws once"));
        }
    }
    for k in c.kernels.iter().filter(|k| !k.rng.is_empty()) {
        let mut o = vec![];
        occ(&c.order, &k.name, 0, &mut o);
        if o.len() > 1 {
            out.push(p("rng-order", format!("kernel={} draws random numbers but runs {} times in order", k.name, o.len()), "give each occurrence its own kernel (its own call numbering)"));
        }
        if o.iter().any(|&d| d > 1) {
            out.push(p("rng-order", format!("kernel={} draws random numbers inside nested repeats", k.name), "keep rng kernels at most one repeat deep (call = step*calls_per_step + idx)"));
        }
    }
    for e in &c.events {
        for n in [&e.after, &e.before] {
            if c.kernel(n).is_none() {
                out.push(p("event", format!("event names kernel={n}, which is not declared"), "events use kernel names"));
            }
        }
    }
    let pos_of = |name: &str, before: usize| -> Option<usize> { ord[..before].iter().rposition(|n| n == name) };
    let mut last_writer: HashMap<&str, usize> = HashMap::new();
    let mut reported_rbw = BTreeSet::new();
    for (i, n) in ord.iter().enumerate() {
        let Some(k) = c.kernel(n) else { continue };
        for b in &k.reads {
            let Some(buf) = c.buffer(b) else { continue };
            match last_writer.get(b.as_str()) {
                None => {
                    if buf.lifetime != Lifetime::Persistent && !k.writes.contains(b) && reported_rbw.insert((k.name.clone(), b.clone())) {
                        out.push(p(
                            "read-before-write",
                            format!("kernel={} reads buffer={b} ({}) before any kernel writes it in order", k.name, life(buf.lifetime)),
                            "write it earlier in order, or make it persistent",
                        ));
                    }
                }
                Some(&wi) => {
                    let w = c.kernel(&ord[wi]).unwrap();
                    if w.stream != k.stream {
                        let ok = c.events.iter().any(|e| {
                            e.before == k.name
                                && c.kernel(&e.after).map(|ek| ek.stream == w.stream).unwrap_or(false)
                                && pos_of(&e.after, i).map(|ep| ep >= wi).unwrap_or(false)
                        });
                        if !ok {
                            out.push(p(
                                "event",
                                format!("kernel={} (stream {}) reads buffer={b} written by kernel={} (stream {}) with no event", k.name, k.stream, w.name, w.stream),
                                format!("add events: {{after: {}, before: {}}}", w.name, k.name),
                            ));
                        }
                    }
                }
            }
        }
        for b in &k.writes {
            last_writer.insert(b.as_str(), i);
        }
    }
    for b in &c.buffers {
        let read = c.kernels.iter().any(|k| k.reads.contains(&b.name));
        let truth = b.truth.as_deref().filter(|t| !t.starts_with("l3/"));
        if b.lifetime != Lifetime::Persistent || !read || b.init.is_some() {
            continue;
        }
        let set = c.setup.iter().filter_map(|n| c.kernel(n)).any(|k| k.writes.contains(&b.name));
        let mut miss = vec![];
        if truth.is_none() {
            miss.push("no truth: (L2 starts from the recorded state and cannot stage it)");
        }
        if !set {
            miss.push("no setup: kernel writes it (training starts from nothing)");
        }
        if !miss.is_empty() {
            out.push(p(
                "initial-state",
                format!("buffer={} (persistent, read) has no starting value: {}", b.name, miss.join("; ")),
                "give init: <number>, or truth: <fn>/in|out/<x> (its recorded value at call 0) plus a setup: kernel that writes it (parameter init, initial env reset)",
            ));
        }
    }
    for b in &c.buffers {
        if !c.kernels.iter().any(|k| k.writes.contains(&b.name)) && b.lifetime != Lifetime::Persistent {
            out.push(p("read-before-write", format!("buffer={} ({}) is never written", b.name, life(b.lifetime)), "write it, or make it persistent (loaded at start)"));
        }
    }

    for f in &c.flags {
        if !module_ok(&f.module) {
            out.push(p("module", format!("flag={} module={} not in modules", f.name, f.module), "declare the module under modules:"));
        }
        if f.technique_ids.is_empty() {
            out.push(p("technique", format!("flag={} lists no technique id", f.name), "name the ontology technique it implements"));
        }
        for id in &f.technique_ids {
            if !techniques.contains(id) {
                out.push(p("technique", format!("flag={} technique={id} is not in the ontology", f.name), "use an id from ontology/index.json (tfa onto search)"));
            }
        }
    }
    let mut fseen = BTreeSet::new();
    for f in &c.flags {
        if !fseen.insert(&f.name) {
            out.push(p("flag", format!("flag={} declared twice", f.name), "flag names are unique"));
        }
    }

    for (m, d) in &c.modules {
        for s in &d.slots {
            match c.kernel(s) {
                None => out.push(p("module", format!("modules.{m}.slots names kernel={s}, which is not declared"), "slots are kernel names")),
                Some(k) if &k.module != m => out.push(p("module", format!("modules.{m}.slots names kernel={s} of module {}", k.module), "a slot belongs to its kernel's module")),
                _ => {}
            }
        }
        if !d.slots.is_empty() {
            for k in c.kernels.iter().filter(|k| &k.module == m) {
                if !d.slots.contains(&k.name) {
                    out.push(p("module", format!("kernel={} missing from modules.{m}.slots", k.name), "list every kernel of the module (or leave slots empty)"));
                }
            }
        }
    }
    let mods: Vec<(&String, &crate::contract_types::ModuleDecl)> = c.modules.iter().collect();
    for i in 0..mods.len() {
        for j in i + 1..mods.len() {
            for a in &mods[i].1.owns_files {
                for b in &mods[j].1.owns_files {
                    if globs_overlap(a, b) {
                        out.push(p(
                            "module-files",
                            format!("modules {} ({a}) and {} ({b}) own overlapping files", mods[i].0, mods[j].0),
                            "give every module its own directory",
                        ));
                    }
                }
            }
        }
    }

    let mut cseen = BTreeSet::new();
    for case in &c.l1_cases {
        if !cseen.insert(&case.name) {
            out.push(p("l1", format!("case={} declared twice", case.name), "case names are unique"));
        }
        if !module_ok(&case.module) {
            out.push(p("module", format!("case={} module={} not in modules", case.name, case.module), "declare the module under modules:"));
        }
        if case.run.is_empty() || case.expect.is_empty() {
            out.push(p("l1", format!("case={} runs nothing or expects nothing", case.name), "every case runs kernels and compares outputs"));
        }
        for k in &case.run {
            if c.kernel(k).is_none() {
                out.push(p("l1", format!("case={} runs kernel={k}, which is not declared", case.name), "run lists kernel names"));
            }
        }
        for (key, truth) in case.inputs.iter().chain(&case.expect) {
            let b = key.split('[').next().unwrap_or(key);
            if c.buffer(b).is_none() {
                out.push(p("l1", format!("case={} key {key}: buffer={b} not declared", case.name), "keys are <buffer> or <buffer>[i]"));
            }
            if let Some(s) = spec {
                let f = truth.split('/').next().unwrap_or("");
                if s.step_fn(f).is_none() || !(truth.contains("/in/") || truth.contains("/out/")) || !truth.contains('@') {
                    out.push(p("l1", format!("case={} {key}: truth {truth} not a recorded tensor of spec.yaml", case.name), "use <fn>/in/<arg>@<call> or <fn>/out/<pos>@<call>"));
                }
            }
        }
    }
    fn repeated(c: &Contract, steps: &[Step], times: f64, out: &mut BTreeMap<String, f64>) {
        for x in steps {
            match x {
                Step::Kernel(k) => {
                    *out.entry(k.clone()).or_default() += times;
                }
                Step::Repeat(r) => repeated(c, &r.body, times * c.eval(&r.repeat).unwrap_or(1.0), out),
            }
        }
    }
    let mut runs = BTreeMap::new();
    repeated(c, &c.order, 1.0, &mut runs);
    for (k, n) in runs.iter().filter(|(k, n)| **n > 1.0 && c.kernel(k).is_some_and(|kd| !kd.rng.is_empty())) {
        let cases: Vec<&crate::contract_types::L1Case> = c.l1_cases.iter().filter(|cs| cs.run.contains(k)).collect();
        if !cases.is_empty() && cases.iter().all(|cs| cs.index == 0) {
            out.push(p("l1", format!("kernel={k} runs {n} times per step but its L1 cases cover only index 0 ({})", cases.iter().map(|cs| cs.name.as_str()).collect::<Vec<_>>().join(", ")), "add a case at a later launch index: each launch consumes its own RNG records"));
        }
    }
    if let Some(s) = spec {
        for b in &c.buffers {
            if let Some(t) = &b.truth {
                if let Some(n) = t.strip_prefix("l3/") {
                    if !s.invariants.is_empty() && !s.invariants.iter().any(|i| i.name == n) {
                        out.push(p("buffer", format!("buffer={} truth {t}: spec.yaml has no invariant {n}", b.name), "l3/<name> names a spec invariant (ep_return, ep_len, inv/<x>)"));
                    }
                    continue;
                }
                if s.step_fn(t.split('/').next().unwrap_or("")).is_none() {
                    out.push(p("buffer", format!("buffer={} truth {t}: function not in spec.yaml step_fns", b.name), "truth is <fn>/in|out/<name>"));
                }
            }
        }
    }

    out.extend(semantics(c));

    match spec {
        None => out.push(p("problem-size", "no spec.yaml: problem size not checked".into(), "run tfa baseline first (writes .tfa/baseline/spec.yaml)")),
        Some(s) => {
            for (k, v) in &s.problem_size {
                match c.dims.get(k).map(|d| c.eval(d)) {
                    None => out.push(p("problem-size", format!("dim {k} missing; spec problem_size {k} = {v}"), format!("add dims: {{{k}: {v}}}"))),
                    Some(Ok(x)) if x == *v as f64 => {}
                    Some(Ok(x)) => out.push(p("problem-size", format!("dim {k} = {x} but spec problem_size {k} = {v}"), format!("set dims.{k} to {v}: verification uses the real problem size"))),
                    Some(Err(e)) => out.push(p("problem-size", format!("dim {k}: {e}"), "define it")),
                }
            }
        }
    }
    out
}

pub fn semantics(c: &Contract) -> Vec<Problem> {
    let mut out = vec![];
    for b in &c.buffers {
        if !b.readers.is_empty() && b.units.as_deref().map_or(true, |u| u.trim().is_empty()) {
            out.push(p("semantics", format!("buffer={} crosses modules ({} -> {}) but states no units", b.name, b.owner_module, b.readers.join(",")),
                format!("add units: to buffers.{} (raw or scaled, unit, index/count; project glossary terms)", b.name)));
        }
        let writers: BTreeSet<&str> = c.kernels.iter().filter(|k| k.writes.contains(&b.name)).map(|k| k.name.as_str()).collect();
        let counter = b.lifetime == Lifetime::Persistent && !b.dtype.is_float() && !writers.is_empty();
        match &b.mutated_by {
            None if counter => out.push(p("semantics", format!("buffer={} is a persistent {} counter written by {} with no mutated_by", b.name, b.dtype.name(), writers.iter().cloned().collect::<Vec<_>>().join(",")),
                format!("add mutated_by: [kernels] to buffers.{} (who increments it)", b.name))),
            None => {}
            Some(m) => {
                let decl: BTreeSet<&str> = m.iter().map(String::as_str).collect();
                for k in decl.difference(&writers) {
                    out.push(p("semantics", format!("buffer={} mutated_by names kernel={k}, which does not write it", b.name), format!("add {} to kernel {k}'s writes (missing write-back) or drop it from mutated_by", b.name)));
                }
                for k in writers.difference(&decl) {
                    out.push(p("semantics", format!("buffer={} written by kernel={k}, not listed in mutated_by", b.name), "list every kernel that changes it, or stop writing it there"));
                }
            }
        }
    }
    for u in &c.unknowns {
        let miss: Vec<&str> = [("value", &u.value), ("measured_at", &u.measured_at)].iter().filter(|(_, v)| v.as_deref().map_or(true, |s| s.trim().is_empty())).map(|(n, _)| *n).collect();
        if !miss.is_empty() {
            out.push(p("blocking-unknown", format!("unknown {} (decides: {}) has no {}", u.name, u.decides, miss.join(", ")),
                "measure it once (start profile, a probe run) and record value: and measured_at: before designing on it"));
        }
    }
    out
}

pub fn device_limits(sm: u32) -> (u64, u32, u32, u32) {
    let smem = match sm {
        80 | 87 => 163 * 1024,
        90 | 100 | 103 => 227 * 1024,
        70 | 72 => 96 * 1024,
        75 => 64 * 1024,
        0 => 99 * 1024,
        _ => 99 * 1024,
    };
    (smem, 255, 1024, 65536)
}

pub fn resources(c: &Contract, sm: u32) -> Vec<Problem> {
    let (smem, rpt, tpb, rpb) = device_limits(sm);
    let mut out = vec![];
    for k in &c.kernels {
        let Some(r) = &k.resources else { continue };
        let threads = r.threads.or(k.launch.block);
        if let Some(s) = r.smem_bytes.filter(|s| *s > smem) {
            out.push(p("resources", format!("kernel={} needs {} KB shared memory per block > {} KB on sm_{sm}", k.name, s / 1024, smem / 1024), "smaller tile, fewer stages, or split the kernel"));
        }
        if let Some(x) = r.regs_per_thread.filter(|x| *x > rpt) {
            out.push(p("resources", format!("kernel={} needs {x} registers per thread > {rpt}", k.name), "spill-free design: smaller per-thread tile"));
        }
        if let Some(t) = threads.filter(|t| *t > tpb) {
            out.push(p("resources", format!("kernel={} block of {t} threads > {tpb}", k.name), "at most 1024 threads per block"));
        }
        if let (Some(x), Some(t)) = (r.regs_per_thread, threads) {
            if x as u64 * t as u64 > rpb as u64 {
                out.push(p("resources", format!("kernel={} needs {} registers per block > {rpb} ({x} x {t})", k.name, x as u64 * t as u64), "fewer threads or registers per thread"));
            }
        }
    }
    out
}

pub fn measured_resources(c: &Contract, measured: &BTreeMap<String, crate::ptxas::KernelRes>) -> Vec<Problem> {
    let mut out = vec![];
    for k in &c.kernels {
        let (Some(r), Some(m)) = (&k.resources, measured.get(&k.name)) else { continue };
        if let Some(x) = r.regs_per_thread.filter(|x| *x != m.regs) {
            out.push(p("resources-measured", format!("kernel={} declares {x} registers per thread, ptxas uses {}", k.name, m.regs), "set resources.regs_per_thread to the ptxas figure or change the kernel (launch_bounds, smaller tile)"));
        }
        if let Some(s) = r.smem_bytes.filter(|s| *s != m.smem_bytes as u64 && m.smem_bytes > 0) {
            out.push(p("resources-measured", format!("kernel={} declares {s} B shared memory per block, ptxas reports {} B static", k.name, m.smem_bytes), "set resources.smem_bytes to the measured figure or change the tile"));
        }
    }
    out
}

pub fn open_requests(project: &Path) -> Vec<(String, String)> {
    crate::glossary::change_requests(&std::fs::read_to_string(project.join(paths::SPEC_DOC)).unwrap_or_default())
        .into_iter().filter(|r| r.status == "open").map(|r| (r.id, r.text)).collect()
}

pub fn project_checks(c: &Contract, project: &Path, root: &Path, cpath: &Path) -> Vec<Problem> {
    let sol: serde_json::Value = std::fs::read_to_string(project.join(paths::SOL)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let sm = sol["device"]["sm"].as_u64().unwrap_or(0) as u32;
    let mut out = resources(c, sm);
    let mtime = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let current = mtime(&project.join(crate::ptxas::RESOURCES)) >= mtime(cpath);
    if let Some(m) = crate::ptxas::load(project).filter(|_| current) {
        out.extend(measured_resources(c, &m));
    }
    for u in &c.unknowns {
        if let Some(m) = u.measured_at.as_deref().filter(|m| !m.trim().is_empty()) {
            let file = m.split('#').next().unwrap_or(m).trim();
            let looks_path = file.contains('/') || file.contains('\\') || file.contains('.');
            if looks_path && !project.join(file).exists() && !Path::new(file).exists() {
                out.push(p("blocking-unknown", format!("unknown {}: measured_at {file} does not exist", u.name), "point at the file that holds the measurement"));
            }
        }
    }
    for e in crate::native_new::case_problems(c, project) {
        out.push(p("case-truth", e, "bind each case key to a recorded truth tensor of the same size (or a row per key `<buffer>[i]`)"));
    }
    for g in project_glossary_findings(project, root) {
        out.push(p("glossary", g, "fix the SPEC.md ## Glossary entry in this task"));
    }
    for (f, what) in open_requests(project) {
        out.push(p("change-request", format!("open change request {f} in SPEC.md: {}", crate::util::clip(&what, 80)), "fold it into the contract and the spec, then delete its line"));
    }
    out
}

fn life(l: Lifetime) -> &'static str {
    match l {
        Lifetime::Persistent => "persistent",
        Lifetime::Iteration => "iteration",
        Lifetime::Step => "step",
    }
}

fn show(d: &Dim) -> String {
    match d {
        Dim::N(n) => n.to_string(),
        Dim::E(s) => s.clone(),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum G {
    C(char),
    One,
    Star,
    DStar,
}

fn gtok(s: &str) -> Vec<G> {
    let cs: Vec<char> = s.trim_start_matches("./").chars().collect();
    let mut v = vec![];
    let mut i = 0;
    while i < cs.len() {
        match cs[i] {
            '*' if cs.get(i + 1) == Some(&'*') => {
                v.push(G::DStar);
                i += 2;
                if cs.get(i) == Some(&'/') {
                    i += 1;
                    v.push(G::C('\u{1}'));
                }
                continue;
            }
            '*' => v.push(G::Star),
            '?' => v.push(G::One),
            '\\' => v.push(G::C('/')),
            c => v.push(G::C(c)),
        }
        i += 1;
    }
    v
}

pub fn globs_overlap(a: &str, b: &str) -> bool {
    let (x, y) = (gtok(a), gtok(b));
    let mut memo = HashMap::new();
    inter(&x, &y, 0, 0, &mut memo)
}

fn inter(x: &[G], y: &[G], i: usize, j: usize, memo: &mut HashMap<(usize, usize), bool>) -> bool {
    if let Some(&r) = memo.get(&(i, j)) {
        return r;
    }
    memo.insert((i, j), false);
    let r = if i < x.len() && x[i] == G::C('\u{1}') {
        inter(x, y, i + 1, j, memo) || (j < y.len() && matches!(y[j], G::C('/') | G::DStar) && inter(x, y, i + 1, j + 1, memo)) || (j < y.len() && y[j] == G::DStar && inter(x, y, i + 1, j, memo))
    } else if j < y.len() && y[j] == G::C('\u{1}') {
        inter(x, y, i, j + 1, memo) || (i < x.len() && matches!(x[i], G::C('/') | G::DStar) && inter(x, y, i + 1, j + 1, memo))
    } else if i == x.len() && j == y.len() {
        true
    } else if i < x.len() && matches!(x[i], G::Star | G::DStar) {
        let deep = x[i] == G::DStar;
        inter(x, y, i + 1, j, memo)
            || (j < y.len()
                && match y[j] {
                    G::C(c) => (deep || c != '/') && inter(x, y, i, j + 1, memo),
                    G::One => inter(x, y, i, j + 1, memo),
                    G::Star | G::DStar => inter(x, y, i, j + 1, memo) || inter(x, y, i + 1, j, memo),
                })
    } else if j < y.len() && matches!(y[j], G::Star | G::DStar) {
        inter(y, x, j, i, &mut HashMap::new())
    } else if i < x.len() && j < y.len() {
        let ok = match (x[i], y[j]) {
            (G::C(a), G::C(b)) => a == b,
            (G::C(c), G::One) | (G::One, G::C(c)) => c != '/',
            (G::One, G::One) => true,
            _ => false,
        };
        ok && inter(x, y, i + 1, j + 1, memo)
    } else {
        false
    };
    memo.insert((i, j), r);
    r
}

pub fn render(problems: &[Problem], contract: &Path) -> String {
    if problems.is_empty() {
        return String::new();
    }
    let mut lines = vec![format!("FAIL contract {}  {} problem(s)", contract.display(), problems.len())];
    for q in problems.iter().take(8) {
        lines.push(format!("  {}: {}  -> {}", q.rule, q.msg, q.fix));
    }
    if problems.len() > 8 {
        lines.push(format!("  ... {} more (--json for all)", problems.len() - 8));
    }
    lines.join("\n")
}

pub fn run(env: &Env, a: &ContractCheckArgs) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let cpath = env.path(&a.contract);
    let c = Contract::load(&cpath)?;
    let vocab = Vocab::load(&root.join("ontology/cards/vocab.yaml"))?;
    let index = a.index.clone().map(|p| env.path(p)).unwrap_or_else(|| root.join("ontology/index.json"));
    let tech = technique_ids(&index, Some(&root.join("ontology/TECHNIQUES.md")))?;
    let spath = env.path(paths::SPEC);
    let spec = if spath.exists() { Some(Spec::load(&spath)?) } else { None };
    let mut probs = check(&c, spec.as_ref(), &vocab, &tech);
    if spec.is_none() && env.path(paths::ORACLE).exists() {
        probs.retain(|q| q.rule != "problem-size");
    }
    probs.extend(project_checks(&c, &env.project, &root, &cpath));
    let mut by_rule: BTreeMap<&str, usize> = BTreeMap::new();
    for q in &probs {
        *by_rule.entry(q.rule.as_str()).or_default() += 1;
    }
    let data = json!({"contract": cpath.display().to_string(), "problems": probs, "by_rule": by_rule,
        "kernels": c.kernels.len(), "buffers": c.buffers.len(), "l1_cases": c.l1_cases.len()});
    if probs.is_empty() {
        let text = format!(
            "PASS contract {}  {} kernels, {} buffers, {} flags, {} L1 cases, {} modules\nnext: tfa native new",
            cpath.display(),
            c.kernels.len(),
            c.buffers.len(),
            c.flags.len(),
            c.l1_cases.len(),
            c.modules.len()
        );
        Ok(Outcome::new("pass", data, text))
    } else {
        Ok(Outcome::new("fail", data, render(&probs, &cpath)))
    }
}

#[cfg(test)]
mod tests {
    use super::globs_overlap as o;
    #[test]
    fn glob_overlap() {
        assert!(o("sim/**", "sim/kernels/*.cu"));
        assert!(o("sim/**", "sim/**"));
        assert!(!o("sim/**", "simx/**"));
        assert!(!o("sim/**", "obs/**"));
        assert!(!o("sim/*.cu", "sim/*.rs"));
        assert!(o("sim/*.cu", "sim/a.*"));
        assert!(o("**/*.cu", "obs/x.cu"));
        assert!(!o("sim/*", "sim/a/b"));
    }
    #[test]
    fn measured_resources_mismatch() {
        let c = crate::contract_types::Contract::parse(r#"
dims: {n: 4096}
buffers:
  - {name: x, shape: [n], dtype: f32, layout: soa, owner_module: sim, lifetime: persistent}
kernels:
  - {name: a, module: sim, slot: s, reads: [x], writes: [x], launch: {over: [n], block: 256}, resources: {regs_per_thread: 32, smem_bytes: 4096}}
  - {name: b, module: sim, slot: s, reads: [x], writes: [x], launch: {over: [n]}, resources: {regs_per_thread: 40, smem_bytes: 8192}}
order: [a, b]
modules: {sim: {dir: sim, owns_files: ["sim/**"]}}
"#).unwrap();
        let mut m = std::collections::BTreeMap::new();
        m.insert("a".to_string(), crate::ptxas::KernelRes { regs: 32, smem_bytes: 4096, ..Default::default() });
        m.insert("b".to_string(), crate::ptxas::KernelRes { regs: 48, smem_bytes: 1024, ..Default::default() });
        let probs = super::measured_resources(&c, &m);
        assert_eq!(probs.len(), 2);
        assert!(probs.iter().all(|p| p.rule == "resources-measured" && p.msg.contains("kernel=b")));
    }
}

pub fn project_glossary_findings(project: &Path, root: &Path) -> Vec<String> {
    crate::glossary::project_problems(project, Some(root)).into_iter().map(|g| format!("{}: {}", g.file, g.msg)).collect()
}

pub fn round_trips(c: &Contract) -> Vec<Problem> {
    let step: BTreeSet<String> = flat_order(&c.order).into_iter().collect();
    fn repeated(s: &[Step], inside: bool, out: &mut BTreeSet<String>) {
        for x in s {
            match x {
                Step::Kernel(k) if inside => {
                    out.insert(k.clone());
                }
                Step::Kernel(_) => {}
                Step::Repeat(r) => repeated(&r.body, true, out),
            }
        }
    }
    let mut rep = BTreeSet::new();
    repeated(&c.order, false, &mut rep);
    let flat = flat_order(&c.order);
    let mut pos: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for (i, k) in flat.iter().enumerate() {
        pos.entry(k.as_str()).or_insert(i);
    }
    let mut out = vec![];
    for b in &c.buffers {
        let in_step = |k: &&crate::contract_types::Kernel| step.contains(&k.name);
        let writers: Vec<&str> = c.kernels.iter().filter(in_step).filter(|k| k.writes.contains(&b.name)).map(|k| k.name.as_str()).collect();
        let readers: Vec<&str> = c
            .kernels
            .iter()
            .filter(in_step)
            .filter(|k| k.launch.kind != crate::contract_types::LaunchKind::Copy && k.reads.contains(&b.name))
            .filter(|k| {
                let at = pos.get(k.name.as_str()).copied().unwrap_or(usize::MAX);
                writers.iter().any(|w| *w != k.name && pos.get(*w).is_some_and(|p| *p < at)) || rep.contains(&k.name) && writers.iter().any(|w| rep.contains(*w))
            })
            .map(|k| k.name.as_str())
            .collect();
        if !readers.is_empty() {
            out.push(p("round-trip", format!("buffer={} is written by {} and read by {} inside the step, across a kernel boundary: a global-memory round trip (B3, B10)", b.name, writers.join(", "), readers.join(", ")),
                "fuse the writer and the reader into one kernel (a `repeat` around a kernel becomes `loop:` inside it): the data stays in shared memory or registers, and a dependency across blocks meets at a grid sync or cluster barrier inside the kernel"));
        }
    }
    out
}
