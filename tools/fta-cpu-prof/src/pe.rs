//! Minimal PE32+ reader over target memory (`Mem`): sections, exports, .pdata, CodeView path.

use crate::pyframes::Mem;

#[derive(Debug, Clone, Default)]
pub struct Section {
    pub name: [u8; 8],
    pub va: u32,
    pub vsize: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RuntimeFunction {
    pub begin: u32,
    pub end: u32,
    pub unwind: u32,
}

#[derive(Debug, Clone, Default)]
pub struct PeInfo {
    pub sections: Vec<Section>,
    pub export_dir: (u32, u32),
    pub exception_dir: (u32, u32),
    pub debug_dir: (u32, u32),
}

pub fn read_pe(mem: &dyn Mem, base: u64) -> Option<PeInfo> {
    let mut dos = [0u8; 64];
    if !mem.read(base, &mut dos) || &dos[..2] != b"MZ" { return None; }
    let lfanew = u32::from_le_bytes(dos[0x3c..0x40].try_into().ok()?) as u64;
    let mut nt = [0u8; 24 + 240];
    if !mem.read(base + lfanew, &mut nt) || &nt[..4] != b"PE\0\0" { return None; }
    let nsec = u16::from_le_bytes([nt[6], nt[7]]) as usize;
    let opt_size = u16::from_le_bytes([nt[20], nt[21]]) as u64;
    let opt = &nt[24..];
    let magic = u16::from_le_bytes([opt[0], opt[1]]);
    let dd_off = if magic == 0x20b { 112 } else { 96 };
    let dd = |i: usize| -> (u32, u32) {
        let o = dd_off + i * 8;
        if o + 8 > opt.len() { return (0, 0); }
        (u32::from_le_bytes(opt[o..o + 4].try_into().unwrap()), u32::from_le_bytes(opt[o + 4..o + 8].try_into().unwrap()))
    };
    let mut secbuf = vec![0u8; nsec.min(96) * 40];
    if !mem.read(base + lfanew + 24 + opt_size, &mut secbuf) { return None; }
    let sections = secbuf.chunks(40).map(|c| Section {
        name: c[..8].try_into().unwrap(),
        vsize: u32::from_le_bytes(c[8..12].try_into().unwrap()),
        va: u32::from_le_bytes(c[12..16].try_into().unwrap()),
    }).collect();
    Some(PeInfo { sections, export_dir: dd(0), exception_dir: dd(3), debug_dir: dd(6) })
}

/// Sorted .pdata table.
pub fn read_pdata(mem: &dyn Mem, base: u64, pe: &PeInfo) -> Vec<RuntimeFunction> {
    let (rva, size) = pe.exception_dir;
    if rva == 0 || size == 0 || size > 64 << 20 { return vec![]; }
    let mut buf = vec![0u8; size as usize];
    if !mem.read(base + rva as u64, &mut buf) { return vec![]; }
    let mut v: Vec<RuntimeFunction> = buf.chunks_exact(12).map(|c| RuntimeFunction {
        begin: u32::from_le_bytes(c[0..4].try_into().unwrap()),
        end: u32::from_le_bytes(c[4..8].try_into().unwrap()),
        unwind: u32::from_le_bytes(c[8..12].try_into().unwrap()),
    }).filter(|r| r.end > r.begin).collect();
    v.sort_by_key(|r| r.begin);
    v
}

pub fn lookup_pdata(t: &[RuntimeFunction], rva: u32) -> Option<RuntimeFunction> {
    let i = t.partition_point(|r| r.begin <= rva);
    if i == 0 { return None; }
    let r = t[i - 1];
    if rva < r.end { Some(r) } else { None }
}

/// Exported functions as (rva, name), sorted by rva.
pub fn read_exports(mem: &dyn Mem, base: u64, pe: &PeInfo) -> Vec<(u32, String)> {
    let (rva, size) = pe.export_dir;
    if rva == 0 || size < 40 { return vec![]; }
    let mut d = [0u8; 40];
    if !mem.read(base + rva as u64, &mut d) { return vec![]; }
    let g = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    let (nfunc, nnames, afunc, anames, aord) = (g(20) as usize, g(24) as usize, g(28), g(32), g(36));
    if nfunc > 200_000 || nnames > 200_000 { return vec![]; }
    let mut funcs = vec![0u8; nfunc * 4];
    let mut names = vec![0u8; nnames * 4];
    let mut ords = vec![0u8; nnames * 2];
    if !mem.read(base + afunc as u64, &mut funcs) || !mem.read(base + anames as u64, &mut names) || !mem.read(base + aord as u64, &mut ords) { return vec![]; }
    let mut out = Vec::with_capacity(nnames);
    let mut sbuf = [0u8; 256];
    for i in 0..nnames {
        let nrva = u32::from_le_bytes(names[i * 4..i * 4 + 4].try_into().unwrap());
        let ord = u16::from_le_bytes([ords[i * 2], ords[i * 2 + 1]]) as usize;
        if ord >= nfunc { continue; }
        let frva = u32::from_le_bytes(funcs[ord * 4..ord * 4 + 4].try_into().unwrap());
        if frva >= rva && frva < rva + size { continue; } // forwarder
        if !mem.read(base + nrva as u64, &mut sbuf) {
            // name near the end of the mapping: retry shorter
            let mut small = [0u8; 32];
            if !mem.read(base + nrva as u64, &mut small) { continue; }
            sbuf[..32].copy_from_slice(&small);
            sbuf[32] = 0;
        }
        let n = sbuf.iter().position(|&b| b == 0).unwrap_or(sbuf.len());
        out.push((frva, String::from_utf8_lossy(&sbuf[..n]).into_owned()));
    }
    out.sort_by_key(|e| e.0);
    out
}

/// CodeView PDB path from the debug directory.
pub fn read_pdb_path(mem: &dyn Mem, base: u64, pe: &PeInfo) -> Option<String> {
    let (rva, size) = pe.debug_dir;
    if rva == 0 { return None; }
    let n = (size / 28).min(16) as usize;
    let mut d = vec![0u8; n * 28];
    if !mem.read(base + rva as u64, &mut d) { return None; }
    for e in d.chunks_exact(28) {
        let ty = u32::from_le_bytes(e[12..16].try_into().unwrap());
        let sz = u32::from_le_bytes(e[16..20].try_into().unwrap()) as usize;
        let at = u32::from_le_bytes(e[20..24].try_into().unwrap());
        if ty != 2 || sz < 25 || sz > 4096 { continue; }
        let mut cv = vec![0u8; sz];
        if !mem.read(base + at as u64, &mut cv) || &cv[..4] != b"RSDS" { continue; }
        let p = &cv[24..];
        let end = p.iter().position(|&b| b == 0).unwrap_or(p.len());
        return Some(String::from_utf8_lossy(&p[..end]).into_owned());
    }
    None
}

/// A PE file on disk viewed as if mapped at `base` (RVA → file offset via the section table),
/// so symbols can be read after the target exited.
pub struct FileImage {
    pub base: u64,
    data: Vec<u8>,
    secs: Vec<(u32, u32, u32, u32)>, // va, vsize, raw_ptr, raw_size
    hdr_size: u32,
}

impl FileImage {
    pub fn open(path: &str, base: u64) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        if data.len() < 64 || &data[..2] != b"MZ" { return None; }
        let lfanew = u32::from_le_bytes(data[0x3c..0x40].try_into().ok()?) as usize;
        let nsec = u16::from_le_bytes(data.get(lfanew + 6..lfanew + 8)?.try_into().ok()?) as usize;
        let opt = u16::from_le_bytes(data.get(lfanew + 20..lfanew + 22)?.try_into().ok()?) as usize;
        let hdr_size = u32::from_le_bytes(data.get(lfanew + 24 + 60..lfanew + 24 + 64)?.try_into().ok()?);
        let so = lfanew + 24 + opt;
        let mut secs = vec![];
        for i in 0..nsec {
            let c = data.get(so + i * 40..so + i * 40 + 40)?;
            let g = |o: usize| u32::from_le_bytes(c[o..o + 4].try_into().unwrap());
            secs.push((g(12), g(8), g(20), g(16)));
        }
        Some(FileImage { base, data, secs, hdr_size })
    }
}

impl Mem for FileImage {
    fn read(&self, addr: u64, buf: &mut [u8]) -> bool {
        let Some(rva) = addr.checked_sub(self.base) else { return false };
        let rva = rva as u32;
        let off = if rva < self.hdr_size { Some(rva as usize) } else {
            self.secs.iter().find(|s| rva >= s.0 && rva < s.0 + s.1.max(s.3)).and_then(|s| {
                let d = rva - s.0;
                if d < s.3 { Some((s.2 + d) as usize) } else { None }
            })
        };
        let Some(off) = off else { return false };
        match self.data.get(off..off + buf.len()) {
            Some(src) => { buf.copy_from_slice(src); true }
            None => {
                // allow short reads at the end of a section (names near the end)
                let Some(src) = self.data.get(off..) else { return false };
                let n = src.len().min(buf.len());
                buf[..n].copy_from_slice(&src[..n]);
                buf[n..].fill(0);
                n > 0
            }
        }
    }
}
