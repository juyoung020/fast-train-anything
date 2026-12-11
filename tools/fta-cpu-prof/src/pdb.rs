//! Minimal PDB (MSF 7.0) reader: function symbols (S_GPROC32/S_LPROC32 in module streams and
//! S_PUB32 publics) → (rva, size, name). Enough to name native frames; no line tables.

pub struct FuncSym {
    pub rva: u32,
    pub size: u32,
    pub name: String,
}

struct Msf<'a> {
    data: &'a [u8],
    bs: usize,
    streams: Vec<(u32, Vec<u32>)>,
}

fn u16_at(d: &[u8], o: usize) -> Option<u16> { d.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]])) }
fn u32_at(d: &[u8], o: usize) -> Option<u32> { d.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])) }

impl<'a> Msf<'a> {
    fn open(data: &'a [u8]) -> Option<Self> {
        if !data.starts_with(b"Microsoft C/C++ MSF 7.00\r\n\x1aDS") { return None; }
        let bs = u32_at(data, 32)? as usize;
        let ndir = u32_at(data, 44)? as usize;
        let map_addr = u32_at(data, 52)? as usize;
        if bs == 0 { return None; }
        let nblocks = ndir.div_ceil(bs);
        let mut dir = Vec::with_capacity(ndir);
        for i in 0..nblocks {
            let b = u32_at(data, map_addr * bs + i * 4)? as usize;
            dir.extend_from_slice(data.get(b * bs..b * bs + bs)?);
        }
        dir.truncate(ndir);
        let n = u32_at(&dir, 0)? as usize;
        let mut sizes = Vec::with_capacity(n);
        for i in 0..n { sizes.push(u32_at(&dir, 4 + i * 4)?); }
        let mut o = 4 + n * 4;
        let mut streams = Vec::with_capacity(n);
        for &s in &sizes {
            let cnt = if s == u32::MAX { 0 } else { (s as usize).div_ceil(bs) };
            let mut blocks = Vec::with_capacity(cnt);
            for _ in 0..cnt { blocks.push(u32_at(&dir, o)?); o += 4; }
            streams.push((if s == u32::MAX { 0 } else { s }, blocks));
        }
        Some(Msf { data, bs, streams })
    }
    fn stream(&self, i: usize) -> Option<Vec<u8>> {
        let (size, blocks) = self.streams.get(i)?;
        let mut v = Vec::with_capacity(*size as usize);
        for &b in blocks { v.extend_from_slice(self.data.get(b as usize * self.bs..(b as usize + 1) * self.bs)?); }
        v.truncate(*size as usize);
        Some(v)
    }
}

fn cstr(d: &[u8], o: usize) -> String {
    let s = d.get(o..).unwrap_or(&[]);
    let n = s.iter().position(|&b| b == 0).unwrap_or(s.len());
    String::from_utf8_lossy(&s[..n]).into_owned()
}

/// `sections`: virtual addresses of the image's sections (segment k → sections[k-1]).
pub fn load_functions(data: &[u8], sections: &[u32]) -> Option<Vec<FuncSym>> {
    let msf = Msf::open(data)?;
    let dbi = msf.stream(3)?;
    let sym_rec_stream = u16_at(&dbi, 20)? as usize;
    let modinfo_size = u32_at(&dbi, 24)? as usize;
    let seg_rva = |seg: u16, off: u32| -> Option<u32> { sections.get((seg as usize).checked_sub(1)?).map(|va| va + off) };
    let mut out: Vec<FuncSym> = Vec::new();
    // module streams
    let mut o = 64;
    let end = 64 + modinfo_size;
    while o + 64 <= end && o + 64 <= dbi.len() {
        let stream = u16_at(&dbi, o + 34)?;
        let sym_bytes = u32_at(&dbi, o + 36)? as usize;
        let mut p = o + 64;
        for _ in 0..2 { while p < dbi.len() && dbi[p] != 0 { p += 1; } p += 1; }
        o = (p + 3) & !3;
        if stream == u16::MAX { continue; }
        let Some(ms) = msf.stream(stream as usize) else { continue };
        let lim = sym_bytes.min(ms.len());
        let mut q = 4;
        while q + 4 <= lim {
            let len = u16_at(&ms, q)? as usize;
            let kind = u16_at(&ms, q + 2)?;
            if len < 2 { break; }
            if matches!(kind, 0x1110 | 0x110F | 0x1147 | 0x1146) {
                let r = q + 4;
                let size = u32_at(&ms, r + 12).unwrap_or(0);
                let off = u32_at(&ms, r + 28).unwrap_or(0);
                let seg = u16_at(&ms, r + 32).unwrap_or(0);
                let name = cstr(&ms, r + 35);
                if let Some(rva) = seg_rva(seg, off) { out.push(FuncSym { rva, size, name }); }
            }
            q += len + 2;
        }
    }
    // publics (fallback for code without proc records)
    if let Some(sr) = msf.stream(sym_rec_stream) {
        let mut q = 0;
        while q + 4 <= sr.len() {
            let len = u16_at(&sr, q)? as usize;
            let kind = u16_at(&sr, q + 2)?;
            if len < 2 { break; }
            if kind == 0x110E {
                let flags = u32_at(&sr, q + 4).unwrap_or(0);
                let off = u32_at(&sr, q + 8).unwrap_or(0);
                let seg = u16_at(&sr, q + 12).unwrap_or(0);
                if flags & 2 != 0 || flags & 1 != 0 || true {
                    let name = demangle(&cstr(&sr, q + 14));
                    if let Some(rva) = seg_rva(seg, off) { out.push(FuncSym { rva, size: 0, name }); }
                }
            }
            q += len + 2;
        }
    }
    out.sort_by(|a, b| a.rva.cmp(&b.rva).then(b.size.cmp(&a.size)));
    out.dedup_by_key(|f| f.rva);
    Some(out)
}

/// Rust legacy mangling `_ZN3foo3bar17h0123456789abcdefE` → `foo::bar`; others unchanged.
pub fn demangle(s: &str) -> String {
    if let Some(v0) = s.strip_prefix("_R") { return demangle_v0(v0).unwrap_or_else(|| s.to_string()); }
    let Some(rest) = s.strip_prefix("_ZN").or_else(|| s.strip_prefix("__ZN")) else { return s.to_string() };
    let b = rest.as_bytes();
    let mut i = 0;
    let mut parts: Vec<&str> = vec![];
    while i < b.len() && b[i].is_ascii_digit() {
        let mut n = 0usize;
        while i < b.len() && b[i].is_ascii_digit() { n = n * 10 + (b[i] - b'0') as usize; i += 1; }
        if i + n > b.len() { return s.to_string(); }
        parts.push(&rest[i..i + n]);
        i += n;
    }
    if let Some(l) = parts.last() { if l.len() == 17 && l.starts_with('h') { parts.pop(); } }
    if parts.is_empty() { return s.to_string(); }
    parts.join("::").replace("$LT$", "<").replace("$GT$", ">").replace("$u20$", " ").replace("..", "::")
}

/// Approximate Rust v0 demangling: keep the identifiers of the path (and generic args), drop
/// crate disambiguators / back-references. `_RNvCs..._15fta_cpu_fixture16contended_worker` →
/// `fta_cpu_fixture::contended_worker`.
fn demangle_v0(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out: Vec<&str> = vec![];
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            let mut n = 0usize;
            while i < b.len() && b[i].is_ascii_digit() { n = n * 10 + (b[i] - b'0') as usize; i += 1; }
            if i < b.len() && b[i] == b'_' { i += 1; }
            if i + n > b.len() { return None; }
            out.push(&s[i..i + n]);
            i += n;
        } else if c == b's' || c == b'B' {
            while i < b.len() && b[i] != b'_' { i += 1; }
            i += 1;
        } else if c == b'.' {
            break; // ".llvm.123" suffix
        } else {
            i += 1;
        }
    }
    if out.is_empty() { None } else { Some(out.join("::")) }
}

pub fn lookup(t: &[FuncSym], rva: u32) -> Option<&FuncSym> {
    let i = t.partition_point(|f| f.rva <= rva);
    if i == 0 { return None; }
    let f = &t[i - 1];
    if f.size == 0 || rva < f.rva + f.size || rva - f.rva < 0x10000 { Some(f) } else { None }
}

#[cfg(test)]
mod tests {
    #[test]
    fn demangle_legacy() {
        assert_eq!(super::demangle("_ZN15fta_cpu_fixture13hot_busy_loop17h0123456789abcdefE"), "fta_cpu_fixture::hot_busy_loop");
        assert_eq!(super::demangle("RtlUserThreadStart"), "RtlUserThreadStart");
        assert_eq!(super::demangle("_RNvCshfoBSmvhBYN_15fta_cpu_fixture16contended_worker"), "fta_cpu_fixture::contended_worker");
        assert!(super::demangle("_RNvMNtNtNtNtCs6dJFaLZZr4u_3std3sys4sync5mutex5futexNtB2_5Mutex14lock_contended").ends_with("Mutex::lock_contended"));
    }
}
