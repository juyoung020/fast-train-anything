use fta_prof_model::{CpuState, Frame, GpuEventKind, Lang, Session};
use std::collections::BTreeMap;
use std::fmt::Write;

fn frame_name(f: &Frame) -> String {
    let n = if f.lang == Lang::Python {
        match (&f.file, f.line) {
            (Some(file), Some(l)) => format!("{} ({}:{l})", f.func, file.rsplit(['/', '\\']).next().unwrap_or(file)),
            _ => f.func.clone(),
        }
    } else if f.module.is_empty() { f.func.clone() } else { format!("{}!{}", f.module.rsplit(['/', '\\']).next().unwrap_or(&f.module), f.func) };
    n.replace(';', ":")
}

pub fn unsymbolized_note(s: &Session) -> Option<String> {
    let running: Vec<&Frame> = s.cpu.iter().filter(|c| c.state == CpuState::Running).filter_map(|c| c.stack.last()).collect();
    let bare = running.iter().filter(|f| f.lang != Lang::Python && (f.func.starts_with("+0x") || f.func.starts_with("0x"))).count();
    (!running.is_empty() && bare * 5 >= running.len()).then(|| format!(
        "{:.0}% of running CPU samples end in code without symbols (module!+0xRVA): rebuild with debug info and keep it next to the binary. Rust: `[profile.release] debug = \"line-tables-only\"` or CARGO_PROFILE_RELEASE_DEBUG=line-tables-only; MSVC: /Zi with the .pdb beside the .exe; GCC/Clang: -g.",
        100.0 * bare as f64 / running.len() as f64))
}

pub fn folded_cpu(s: &Session) -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for c in &s.cpu {
        let mut parts: Vec<String> = vec![format!("thread {}", c.thread)];
        parts.extend(c.stack.iter().map(frame_name));
        match &c.state { CpuState::Waiting { reason } => parts.push(format!("[wait: {reason}]")), CpuState::Ready => parts.push("[ready]".into()), CpuState::Running => {} }
        *m.entry(parts.join(";")).or_default() += 1;
    }
    m
}

pub fn folded_gpu(s: &Session) -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for e in s.gpu.iter().filter(|e| e.kind.is_device_work()) {
        let kind = match &e.kind { GpuEventKind::Kernel { .. } => "kernel", GpuEventKind::Memcpy { .. } => "memcpy", _ => "memset" };
        *m.entry(format!("GPU;stream {};{kind};{}", e.stream, e.kind.name().replace(';', ":"))).or_default() += e.dur_ns().div_ceil(1000);
    }
    m
}

pub fn write_folded(m: &BTreeMap<String, u64>) -> String {
    let mut o = String::new();
    for (k, v) in m { let _ = writeln!(o, "{k} {v}"); }
    o
}

#[derive(Default)]
struct Node { value: u64, children: BTreeMap<String, Node> }

fn tree(m: &BTreeMap<String, u64>) -> Node {
    let mut root = Node::default();
    for (k, &v) in m {
        root.value += v;
        let mut n = &mut root;
        for p in k.split(';') { n = n.children.entry(p.to_string()).or_default(); n.value += v; }
    }
    root
}

fn esc(s: &str) -> String { s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;") }

fn color(name: &str) -> String {
    let h = name.bytes().fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    let v = |s: u32| (h >> s) & 0xff;
    if name.starts_with("[wait") || name == "[ready]" { return format!("rgb({},{},{})", 90 + v(0) % 40, 120 + v(8) % 50, 200 + v(16) % 55); }
    if name.contains(".py:") || name.contains(".py)") { return format!("rgb({},{},{})", 80 + v(0) % 60, 180 + v(8) % 60, 80 + v(16) % 50); }
    if name.starts_with("GPU") || name.starts_with("stream ") { return format!("rgb({},{},{})", 120 + v(0) % 40, 200 + v(8) % 55, 120 + v(16) % 40); }
    format!("rgb({},{},{})", 205 + v(0) % 50, 80 + v(8) % 120, v(16) % 55)
}

pub fn svg(m: &BTreeMap<String, u64>, title: &str, unit: &str) -> String {
    const W: f64 = 1200.0;
    const H: f64 = 16.0;
    const PAD: f64 = 10.0;
    let root = tree(m);
    fn depth(n: &Node) -> usize { 1 + n.children.values().map(depth).max().unwrap_or(0) }
    let d = depth(&root);
    let height = (d as f64 + 1.0) * H + 3.0 * PAD + 20.0;
    let total = root.value.max(1) as f64;
    let scale = (W - 2.0 * PAD) / total;
    let mut o = String::new();
    let _ = write!(o, r##"<?xml version="1.0" standalone="no"?>
<svg version="1.1" width="{W}" height="{height}" viewBox="0 0 {W} {height}" xmlns="http://www.w3.org/2000/svg">
<style>text{{font-family:Verdana,sans-serif;font-size:11px;fill:#000}} rect:hover{{stroke:#000;stroke-width:0.5}}</style>
<rect x="0" y="0" width="{W}" height="{height}" fill="#f8f8f0"/>
<text x="{}" y="20" text-anchor="middle" style="font-size:15px">{}</text>
"##, W / 2.0, esc(title));
    fn draw(o: &mut String, name: &str, n: &Node, x: f64, level: usize, scale: f64, total: f64, height: f64, unit: &str) {
        let w = n.value as f64 * scale;
        if w < 0.1 { return; }
        let y = height - 10.0 - (level as f64 + 1.0) * 16.0;
        if level > 0 {
            let pct = 100.0 * n.value as f64 / total;
            let _ = write!(o, "<g><title>{} ({} {unit}, {pct:.2}%)</title><rect x=\"{x:.2}\" y=\"{y:.1}\" width=\"{w:.2}\" height=\"15\" fill=\"{}\" rx=\"2\"/>", esc(name), n.value, color(name));
            let fit = ((w - 6.0) / 7.0) as usize;
            if fit >= 3 {
                let label: String = if name.chars().count() <= fit { name.to_string() } else { format!("{}..", name.chars().take(fit.saturating_sub(2)).collect::<String>()) };
                let _ = write!(o, "<text x=\"{:.2}\" y=\"{:.1}\">{}</text>", x + 3.0, y + 11.5, esc(&label));
            }
            o.push_str("</g>\n");
        }
        let mut cx = x;
        for (cn, c) in &n.children { draw(o, cn, c, cx, level + 1, scale, total, height, unit); cx += c.value as f64 * scale; }
    }
    let _ = write!(o, "<g><title>all ({} {unit})</title><rect x=\"{PAD}\" y=\"{:.1}\" width=\"{:.2}\" height=\"15\" fill=\"rgb(220,220,220)\" rx=\"2\"/><text x=\"{}\" y=\"{:.1}\">all</text></g>\n", root.value, height - 26.0, W - 2.0 * PAD, PAD + 3.0, height - 14.5);
    draw(&mut o, "all", &root, PAD, 0, scale, total, height - 16.0, unit);
    o.push_str("</svg>\n");
    o
}

pub fn top_paths(m: &BTreeMap<String, u64>, n: usize) -> Vec<(String, u64, f64)> {
    let total = m.values().sum::<u64>().max(1) as f64;
    let mut v: Vec<(&String, &u64)> = m.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    v.into_iter().take(n).map(|(k, c)| (k.clone(), *c, (1000.0 * *c as f64 / total).round() / 10.0)).collect()
}

pub fn tree_text(m: &BTreeMap<String, u64>, max_depth: usize, min_pct: f64) -> String {
    let root = tree(m);
    let total = root.value.max(1) as f64;
    let mut o = String::new();
    fn walk(o: &mut String, n: &Node, depth: usize, max_depth: usize, total: f64, min_pct: f64) {
        let mut ch: Vec<(&String, &Node)> = n.children.iter().collect();
        ch.sort_by(|a, b| b.1.value.cmp(&a.1.value));
        for (name, c) in ch {
            let pct = 100.0 * c.value as f64 / total;
            if pct < min_pct { continue; }
            let _ = writeln!(o, "{}{pct:5.1}%  {name}", "  ".repeat(depth));
            if depth + 1 < max_depth { walk(o, c, depth + 1, max_depth, total, min_pct); }
        }
    }
    walk(&mut o, &root, 0, max_depth, total, min_pct);
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use fta_prof_model::*;
    fn f(m: &str, func: &str) -> Frame { Frame { module: m.into(), func: func.into(), ..Default::default() } }
    #[test]
    fn folded_svg_tree() {
        let mut s = Session::default();
        for i in 0..30 {
            let mut st = vec![f("k32", "start"), f("app", "main")];
            st.push(if i < 20 { f("app", "hot") } else { Frame { func: "step".into(), file: Some("C:/x/train.py".into()), line: Some(7), lang: Lang::Python, ..Default::default() } });
            s.cpu.push(CpuSample { ts_ns: i, thread: 1, state: if i == 29 { CpuState::Waiting { reason: "lock".into() } } else { CpuState::Running }, stack: st });
        }
        let m = folded_cpu(&s);
        assert_eq!(m["thread 1;k32!start;app!main;app!hot"], 20);
        assert_eq!(m["thread 1;k32!start;app!main;step (train.py:7)"], 9);
        assert_eq!(m["thread 1;k32!start;app!main;step (train.py:7);[wait: lock]"], 1);
        let txt = write_folded(&m);
        assert!(txt.lines().all(|l| l.rsplit_once(' ').unwrap().1.parse::<u64>().is_ok()));
        let svg = svg(&m, "CPU <flame>", "samples");
        assert!(svg.starts_with("<?xml") && svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("app!hot (20 samples, 66.67%)") && svg.contains("CPU &lt;flame&gt;"));
        assert_eq!(svg.matches("<rect").count(), 1 + 1 + 6);
        let t = tree_text(&m, 10, 1.0);
        assert!(t.starts_with("100.0%  thread 1"), "{t}");
        assert!(t.contains(" 66.7%  app!hot"));
        let p = top_paths(&m, 1);
        assert_eq!(p[0].1, 20);
    }

    #[test]
    fn frames_without_symbols_get_a_build_hint() {
        use fta_prof_model::CpuSample;
        let fr = |func: &str| Frame { module: "app.exe".into(), func: func.into(), file: None, line: None, lang: Lang::Native };
        let sess = |func: &str| Session { cpu: (0..10).map(|i| CpuSample { ts_ns: i, thread: 1, state: CpuState::Running, stack: vec![fr(func)] }).collect(), ..Default::default() };
        assert!(unsymbolized_note(&sess("+0x1a2b")).is_some_and(|n| n.contains("line-tables-only")));
        assert!(unsymbolized_note(&sess("gripper_gap")).is_none());
    }
}
