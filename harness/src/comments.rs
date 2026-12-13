use std::path::{Path, PathBuf};

pub const CODE_EXTS: &[&str] = &["rs", "cu", "cuh", "c", "cc", "cpp", "h", "hpp"];

pub fn strip(src: &str) -> (String, Vec<String>) {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut notes = vec![];
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == '"' || (c == 'r' && b.get(i + 1).is_some_and(|x| *x == '"' || *x == '#') && (i == 0 || !(b[i - 1].is_alphanumeric() || b[i - 1] == '_'))) {
            let start = i;
            if c == 'r' {
                let mut j = i + 1;
                let mut hashes = 0;
                while b.get(j) == Some(&'#') {
                    hashes += 1;
                    j += 1;
                }
                if b.get(j) == Some(&'"') {
                    j += 1;
                    loop {
                        if j >= b.len() {
                            break;
                        }
                        if b[j] == '"' && (0..hashes).all(|h| b.get(j + 1 + h) == Some(&'#')) {
                            j += 1 + hashes;
                            break;
                        }
                        j += 1;
                    }
                    out.extend(&b[start..j.min(b.len())]);
                    i = j;
                    continue;
                }
                out.push(c);
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < b.len() && b[j] != '"' {
                if b[j] == '\\' {
                    j += 1;
                }
                j += 1;
            }
            j = (j + 1).min(b.len());
            out.extend(&b[start..j]);
            i = j;
            continue;
        }
        if c == '\'' {
            let close = if b.get(i + 1) == Some(&'\\') { b[i + 2..].iter().take(10).position(|x| *x == '\'').map(|p| i + 2 + p) } else if b.get(i + 2) == Some(&'\'') { Some(i + 2) } else { None };
            if let Some(e) = close {
                out.extend(&b[i..=e]);
                i = e + 1;
                continue;
            }
            out.push(c);
            i += 1;
            continue;
        }
        if c == '/' && b.get(i + 1) == Some(&'/') {
            let mut j = i;
            while j < b.len() && b[j] != '\n' {
                j += 1;
            }
            notes.push(b[i..j].iter().collect::<String>());
            while out.ends_with(' ') || out.ends_with('\t') {
                out.pop();
            }
            i = j;
            continue;
        }
        if c == '/' && b.get(i + 1) == Some(&'*') {
            let mut j = i + 2;
            while j + 1 < b.len() && !(b[j] == '*' && b[j + 1] == '/') {
                j += 1;
            }
            let e = (j + 2).min(b.len());
            notes.push(b[i..e].iter().collect::<String>());
            i = e;
            continue;
        }
        out.push(c);
        i += 1;
    }
    let mut lines: Vec<&str> = vec![];
    let mut blank = 0;
    for l in out.lines() {
        if l.trim().is_empty() {
            blank += 1;
            if blank > 1 || lines.is_empty() {
                continue;
            }
        } else {
            blank = 0;
        }
        lines.push(l);
    }
    let mut s = lines.join("\n").trim_end().to_string();
    s.push('\n');
    (s, notes)
}

pub fn find(src: &str) -> Vec<(usize, String)> {
    let (_, notes) = strip(src);
    let mut v = vec![];
    let mut from = 0;
    for n in notes {
        if let Some(p) = src[from..].find(&n) {
            let at = from + p;
            v.push((src[..at].matches('\n').count() + 1, n.lines().next().unwrap_or("").chars().take(60).collect()));
            from = at + n.len();
        }
    }
    v
}

pub fn code_files(dir: &Path) -> Vec<PathBuf> {
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let n = e.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                if !["target", ".git", "fta-core", "fta-core-build", "fta-embed", "verify_in", "verify_out", "templates"].contains(&n.as_str()) {
                    walk(&p, out);
                }
            } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| CODE_EXTS.contains(&x.to_ascii_lowercase().as_str())) {
                out.push(p);
            }
        }
    }
    let mut v = vec![];
    walk(dir, &mut v);
    v.sort();
    v
}

pub fn scan_dir(dir: &Path) -> Vec<(PathBuf, usize, String)> {
    let mut v = vec![];
    for f in code_files(dir) {
        if let Ok(t) = std::fs::read_to_string(&f) {
            for (l, n) in find(&t) {
                v.push((f.clone(), l, n));
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strips_outside_strings() {
        let (s, n) = strip("let a = \"http://x\"; // note\n/* b */ let c = '/';\nlet r = r#\"//k\"#;\n");
        assert_eq!(n.len(), 2);
        assert!(s.contains("\"http://x\";") && s.contains("'/'") && s.contains("r#\"//k\"#"), "{s}");
        assert_eq!(find("x\n// y\n").first().map(|x| x.0), Some(2));
        assert!(find("let s = \"a//b\";").is_empty());
    }

    fn fta_code(root: &Path) -> Vec<PathBuf> {
        fn walk(d: &Path, out: &mut Vec<PathBuf>) {
            let Ok(rd) = std::fs::read_dir(d) else { return };
            for e in rd.flatten() {
                let p = e.path();
                let n = e.file_name().to_string_lossy().to_string();
                if p.is_dir() {
                    if !["target", ".git", "fixtures"].contains(&n.as_str()) {
                        walk(&p, out);
                    }
                } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| CODE_EXTS.contains(&x.to_ascii_lowercase().as_str())) {
                    out.push(p);
                }
            }
        }
        let mut v = vec![];
        for d in ["native", "harness/src", "harness/tests", "tools"] {
            walk(&root.join(d), &mut v);
        }
        v.sort();
        v
    }

    #[test]
    fn fta_code_has_no_comments() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let hits: Vec<String> = fta_code(root).iter().flat_map(|f| {
            let t = std::fs::read_to_string(f).unwrap_or_default();
            find(&t).into_iter().map(move |(l, n)| format!("{}:{l}: {n}", f.display()))
        }).collect();
        assert!(hits.is_empty(), "{} comments, first: {:?}", hits.len(), hits.iter().take(10).collect::<Vec<_>>());
    }
}
