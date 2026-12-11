//! Minimal little-endian ELF64 reader, enough for CUDA cubins.

pub const EM_CUDA: u16 = 190;
pub const SHT_SYMTAB: u32 = 2;

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub sh_type: u32,
    pub flags: u64,
    pub offset: u64,
    pub size: u64,
    pub link: u32,
    pub info: u32,
}

#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub value: u64,
    pub size: u64,
    pub info: u8,
    pub other: u8,
    pub shndx: u16,
}

#[derive(Debug, Clone)]
pub struct Elf<'a> {
    pub data: &'a [u8],
    pub machine: u16,
    pub e_flags: u32,
    pub sections: Vec<Section>,
    pub symbols: Vec<Symbol>,
}

fn rd<const N: usize>(d: &[u8], off: usize) -> Option<[u8; N]> {
    d.get(off..off.checked_add(N)?)?.try_into().ok()
}
pub fn u16le(d: &[u8], o: usize) -> Option<u16> { rd::<2>(d, o).map(u16::from_le_bytes) }
pub fn u32le(d: &[u8], o: usize) -> Option<u32> { rd::<4>(d, o).map(u32::from_le_bytes) }
pub fn u64le(d: &[u8], o: usize) -> Option<u64> { rd::<8>(d, o).map(u64::from_le_bytes) }

fn cstr(d: &[u8], off: usize) -> String {
    let Some(s) = d.get(off..) else { return String::new() };
    let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
    String::from_utf8_lossy(&s[..end]).into_owned()
}

/// Total size of an ELF image starting at `d[0]` (max of section/header table ends).
pub fn image_len(d: &[u8]) -> Option<usize> {
    if d.len() < 64 || &d[..4] != b"\x7fELF" || d[4] != 2 || d[5] != 1 { return None; }
    let shoff = u64le(d, 0x28)? as usize;
    let shentsize = u16le(d, 0x3a)? as usize;
    let shnum = u16le(d, 0x3c)? as usize;
    let phoff = u64le(d, 0x20)? as usize;
    let phentsize = u16le(d, 0x36)? as usize;
    let phnum = u16le(d, 0x38)? as usize;
    let mut end = shoff + shentsize * shnum;
    end = end.max(phoff + phentsize * phnum);
    for i in 0..shnum {
        let b = shoff + i * shentsize;
        let ty = u32le(d, b + 4)?;
        if ty == 8 { continue; } // NOBITS
        let off = u64le(d, b + 0x18)? as usize;
        let sz = u64le(d, b + 0x20)? as usize;
        end = end.max(off + sz);
    }
    Some(end)
}

impl<'a> Elf<'a> {
    pub fn parse(d: &'a [u8]) -> Result<Self, String> {
        if d.len() < 64 || &d[..4] != b"\x7fELF" { return Err("not an ELF".into()); }
        if d[4] != 2 || d[5] != 1 { return Err("only ELF64 little-endian supported".into()); }
        let e = |what: &str| format!("truncated ELF ({what})");
        let machine = u16le(d, 0x12).ok_or_else(|| e("machine"))?;
        let e_flags = u32le(d, 0x30).ok_or_else(|| e("flags"))?;
        let shoff = u64le(d, 0x28).ok_or_else(|| e("shoff"))? as usize;
        let shentsize = u16le(d, 0x3a).ok_or_else(|| e("shentsize"))? as usize;
        let shnum = u16le(d, 0x3c).ok_or_else(|| e("shnum"))? as usize;
        let shstrndx = u16le(d, 0x3e).ok_or_else(|| e("shstrndx"))? as usize;
        if shentsize < 0x40 { return Err("bad shentsize".into()); }
        let mut raw = Vec::with_capacity(shnum);
        for i in 0..shnum {
            let b = shoff + i * shentsize;
            raw.push((
                u32le(d, b).ok_or_else(|| e("sh"))?,
                Section {
                    name: String::new(),
                    sh_type: u32le(d, b + 4).ok_or_else(|| e("sh"))?,
                    flags: u64le(d, b + 8).ok_or_else(|| e("sh"))?,
                    offset: u64le(d, b + 0x18).ok_or_else(|| e("sh"))?,
                    size: u64le(d, b + 0x20).ok_or_else(|| e("sh"))?,
                    link: u32le(d, b + 0x28).ok_or_else(|| e("sh"))?,
                    info: u32le(d, b + 0x2c).ok_or_else(|| e("sh"))?,
                },
            ));
        }
        let stroff = raw.get(shstrndx).map(|s| s.1.offset as usize).unwrap_or(0);
        let sections: Vec<Section> = raw
            .into_iter()
            .map(|(n, mut s)| { s.name = cstr(d, stroff + n as usize); s })
            .collect();
        let mut symbols = Vec::new();
        if let Some(st) = sections.iter().find(|s| s.sh_type == SHT_SYMTAB) {
            let strtab = sections.get(st.link as usize).map(|s| s.offset as usize).unwrap_or(0);
            let n = st.size as usize / 24;
            for i in 0..n {
                let b = st.offset as usize + i * 24;
                let Some(nm) = u32le(d, b) else { break };
                symbols.push(Symbol {
                    name: cstr(d, strtab + nm as usize),
                    info: d.get(b + 4).copied().unwrap_or(0),
                    other: d.get(b + 5).copied().unwrap_or(0),
                    shndx: u16le(d, b + 6).unwrap_or(0),
                    value: u64le(d, b + 8).unwrap_or(0),
                    size: u64le(d, b + 16).unwrap_or(0),
                });
            }
        }
        Ok(Elf { data: d, machine, e_flags, sections, symbols })
    }

    pub fn section(&self, name: &str) -> Option<&Section> { self.sections.iter().find(|s| s.name == name) }

    pub fn bytes(&self, s: &Section) -> &'a [u8] {
        if s.sh_type == 8 { return &[]; }
        let a = s.offset as usize;
        self.data.get(a..a.saturating_add(s.size as usize)).unwrap_or(&[])
    }

    /// SM version (e.g. 120) encoded in e_flags. Newer ABI (CUDA 12.x+) keeps it in
    /// bits 8..16, older ABI in bits 0..8.
    pub fn sm_arch(&self) -> u32 {
        let new = (self.e_flags >> 8) & 0xff;
        let old = self.e_flags & 0xff;
        if (20..=200).contains(&new) && !(20..=200).contains(&old) { new }
        else if (20..=200).contains(&old) && !(20..=200).contains(&new) { old }
        else if new >= 20 { new } else { old }
    }
}
