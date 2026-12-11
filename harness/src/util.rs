//! Small self-contained helpers: sha256, base64, rng, shell-word split, process batch runner,
//! project-dir (.tfa) layout and the audit log. No extra crates.
use serde_json::{json, Value as J};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

pub type Res<T = ()> = std::result::Result<T, String>;

pub fn err<T>(s: impl Into<String>) -> Res<T> {
    Err(s.into())
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

// ------------------------------------------------------------------ sha256
pub fn sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

pub fn sha256_file(p: &Path) -> Option<String> {
    fs::read(p).ok().map(|b| sha256(&b))
}

// ------------------------------------------------------------------ base64
const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64_encode(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        s.push(B64[(n >> 18) as usize & 63] as char);
        s.push(B64[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    s
}

pub fn b64_decode(s: &str) -> Res<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let mut buf = 0u32;
    let mut bits = 0;
    for ch in s.bytes() {
        let v = match ch {
            b'A'..=b'Z' => ch - b'A',
            b'a'..=b'z' => ch - b'a' + 26,
            b'0'..=b'9' => ch - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return err(format!("bad base64 byte {ch}")),
        } as u32;
        buf = buf << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ rng (splitmix64)
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

// ------------------------------------------------------------------ shell words
/// Split a command string on whitespace, honouring '…' and "…" quotes.
pub fn shell_split(s: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut has = false;
    let mut q: Option<char> = None;
    for c in s.chars() {
        match (q, c) {
            (Some(qc), c) if c == qc => q = None,
            (Some(_), c) => cur.push(c),
            (None, '\'' | '"') => {
                q = Some(c);
                has = true
            }
            (None, c) if c.is_whitespace() => {
                if has || !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                    has = false;
                }
            }
            (None, c) => cur.push(c),
        }
    }
    if has || !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT").unwrap_or(".EXE;.CMD;.BAT".into()).split(';').map(|s| s.to_lowercase()).chain([String::new()]).collect()
    } else {
        vec![String::new()]
    };
    for dir in std::env::split_paths(&path) {
        for e in &exts {
            let p = dir.join(format!("{name}{e}"));
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Build a Command from a shell-ish string. On Windows, `.cmd`/`.bat` shims (npm) need cmd /C.
pub fn command_from(s: &str, dir: &Path) -> Res<Command> {
    let w = shell_split(s);
    if w.is_empty() {
        return err("empty command");
    }
    let mut c = Command::new(resolve_prog(&w[0]));
    c.args(&w[1..]).current_dir(dir);
    Ok(c)
}

pub fn resolve_prog(p: &str) -> PathBuf {
    if p.contains('/') || p.contains('\\') {
        return PathBuf::from(p);
    }
    which(p).unwrap_or_else(|| PathBuf::from(p))
}

pub fn run_shell(s: &str, dir: &Path) -> Res<(bool, String)> {
    let o = command_from(s, dir)?.output().map_err(|e| format!("{s}: {e}"))?;
    Ok((o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))))
}

/// JSONL batch protocol: the command reads one JSON input per line on stdin and writes one JSON
/// output per line on stdout. If it dies mid-batch, the input it died on is reported as `None`
/// (dropped) and a fresh process continues with the rest.
pub fn run_batch(cmd: &str, dir: &Path, inputs: &[J], env: &[(String, String)]) -> Res<Vec<Option<J>>> {
    let mut out: Vec<Option<J>> = Vec::with_capacity(inputs.len());
    let mut restarts = 0;
    while out.len() < inputs.len() {
        let start = out.len();
        let mut c = command_from(cmd, dir)?;
        c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        for (k, v) in env {
            c.env(k, v);
        }
        let mut child = c.spawn().map_err(|e| format!("cannot start `{cmd}`: {e}"))?;
        let mut stdin = child.stdin.take().unwrap();
        let payload: String = inputs[start..].iter().map(|v| format!("{v}\n")).collect();
        let writer = std::thread::spawn(move || {
            let _ = stdin.write_all(payload.as_bytes());
        });
        let stderr = child.stderr.take().unwrap();
        let errt = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = std::io::Read::read_to_string(&mut BufReader::new(stderr), &mut s);
            s
        });
        let rd = BufReader::new(child.stdout.take().unwrap());
        for line in rd.lines() {
            let Ok(line) = line else { break };
            let t = line.trim();
            if t.is_empty() || !(t.starts_with('{') || t.starts_with('[') || t.starts_with('"') || t == "null" || t.parse::<f64>().is_ok() || t == "true" || t == "false") {
                continue; // stray prints are ignored, only JSON lines count
            }
            match serde_json::from_str::<J>(t) {
                Ok(v) => out.push(Some(v)),
                Err(_) => continue,
            }
            if out.len() >= inputs.len() {
                break;
            }
        }
        let _ = writer.join();
        let _ = child.wait();
        let stderr_text = errt.join().unwrap_or_default();
        if out.len() < inputs.len() {
            if out.len() == start {
                // died on this input without answering
                out.push(None);
                restarts += 1;
                if restarts > 20 && out.iter().all(|o| o.is_none()) {
                    let tail: String = stderr_text.chars().rev().take(800).collect::<Vec<_>>().into_iter().rev().collect();
                    return err(format!("`{cmd}` produced no JSON output; stderr tail:\n{tail}"));
                }
            } else {
                out.push(None);
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ project layout
pub fn tfa_dir(project: &Path) -> PathBuf {
    project.join(".tfa")
}

pub fn unit_dir(project: &Path, unit: &str) -> PathBuf {
    tfa_dir(project).join("units").join(unit)
}

pub fn read_json(p: &Path) -> Res<J> {
    let s = fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))
}

pub fn write_json(p: &Path, v: &J) -> Res {
    if let Some(d) = p.parent() {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    fs::write(p, serde_json::to_string_pretty(v).unwrap()).map_err(|e| format!("{}: {e}", p.display()))
}

pub fn read_jsonl(p: &Path) -> Res<Vec<J>> {
    let s = fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    s.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", p.display()))).collect()
}

pub fn write_jsonl(p: &Path, rows: &[J]) -> Res {
    if let Some(d) = p.parent() {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let s: String = rows.iter().map(|r| format!("{r}\n")).collect();
    fs::write(p, s).map_err(|e| format!("{}: {e}", p.display()))
}

pub fn append_jsonl(p: &Path, row: &J) -> Res {
    if let Some(d) = p.parent() {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let mut f = fs::OpenOptions::new().create(true).append(true).open(p).map_err(|e| e.to_string())?;
    writeln!(f, "{row}").map_err(|e| e.to_string())
}

/// Append to .tfa/audit.jsonl. Every state-changing command calls this.
pub fn audit(project: &Path, cmd: &str, unit: Option<&str>, verdict: &str, details: J) {
    let row = json!({"ts": now(), "cmd": cmd, "unit": unit, "verdict": verdict, "tfa_version": env!("CARGO_PKG_VERSION"), "details": details});
    let _ = append_jsonl(&tfa_dir(project).join("audit.jsonl"), &row);
}

/// Truncate a string to n chars for display.
pub fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sha256_vectors() {
        assert_eq!(sha256(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let long = vec![b'a'; 1000];
        assert_eq!(sha256(&long), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    }
    #[test]
    fn b64_roundtrip() {
        for n in 0..20 {
            let d: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            assert_eq!(b64_decode(&b64_encode(&d)).unwrap(), d);
        }
        assert_eq!(b64_encode(b"hello"), "aGVsbG8=");
    }
    #[test]
    fn split_quotes() {
        assert_eq!(shell_split(r#"python "my file.py" -x 'a b' """#), vec!["python", "my file.py", "-x", "a b", ""]);
    }
}

/// Machine-wide GPU serialization: when `$FTA_GPU_LOCK` names a directory, every GPU run
/// (native `--fta-verify`, end measurement) creates it first (waiting while it exists) and removes
/// it when done. Parallel agents then never time each other's kernels or share the device mid-run.
pub struct GpuLock(Option<std::path::PathBuf>);

pub fn gpu_lock() -> GpuLock {
    let Some(p) = std::env::var_os("FTA_GPU_LOCK").filter(|v| !v.is_empty()).map(std::path::PathBuf::from) else { return GpuLock(None) };
    if std::env::var_os("FTA_GPU_LOCK_HELD").is_some() {
        return GpuLock(None); // a parent tfa process holds it already
    }
    loop {
        if std::fs::create_dir(&p).is_ok() {
            return GpuLock(Some(p));
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

impl Drop for GpuLock {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let _ = std::fs::remove_dir(p);
        }
    }
}
