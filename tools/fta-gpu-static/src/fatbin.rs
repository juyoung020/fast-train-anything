//! Extract cubins from a raw cubin, a .fatbin, or any host binary (PE exe/dll, ELF so)
//! that embeds fatbin containers (section `.nv_fatbin` / `__nv_relfatbin`).
//!
//! Fatbin container layout (little endian, reverse engineered, stable since CUDA 4):
//!   header : u32 magic 0xBA55ED50, u16 version, u16 header_size, u64 payload_size
//!   entries: u16 kind (1 = PTX, 2 = ELF/cubin), u16 version, u32 header_size,
//!            u64 payload_size, ... u32 sm_arch @+0x1c, u64 flags @+0x28,
//!            u64 uncompressed_size @+0x38 (when compressed)
//!   flags & 0x2000 = payload compressed (LZ4 / zstd depending on toolkit)

use crate::elf;

pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
const KIND_ELF: u16 = 2;
const FLAG_COMPRESSED: u64 = 0x2000;

#[derive(Debug, Clone)]
pub struct Image {
    pub arch: u32,
    pub data: Vec<u8>,
    pub compressed: bool,
    /// human readable origin, e.g. "fatbin@0x20f00 #1"
    pub origin: String,
}

pub fn extract(bytes: &[u8]) -> Vec<Image> {
    // Raw cubin?
    if bytes.len() > 0x14 && &bytes[..4] == b"\x7fELF" {
        if elf::u16le(bytes, 0x12) == Some(elf::EM_CUDA) {
            let arch = elf::Elf::parse(bytes).map(|e| e.sm_arch()).unwrap_or(0);
            return vec![Image { arch, data: bytes.to_vec(), compressed: false, origin: "cubin".into() }];
        }
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 16 <= bytes.len() {
        // containers are 8-byte aligned in practice
        if elf::u32le(bytes, pos) == Some(FATBIN_MAGIC) {
            if let Some(consumed) = walk_container(bytes, pos, &mut out) {
                pos += consumed.max(8);
                pos = (pos + 7) & !7;
                continue;
            }
        }
        pos += 8;
    }
    out
}

fn walk_container(b: &[u8], base: usize, out: &mut Vec<Image>) -> Option<usize> {
    let hdr = elf::u16le(b, base + 6)? as usize;
    let size = elf::u64le(b, base + 8)? as usize;
    if hdr < 16 || hdr > 256 || base + hdr + size > b.len() { return None; }
    let end = base + hdr + size;
    let mut p = base + hdr;
    let mut n = 0;
    while p + 0x40 <= end {
        let kind = elf::u16le(b, p)?;
        let ehdr = elf::u32le(b, p + 4)? as usize;
        let payload = elf::u64le(b, p + 8)? as usize;
        if ehdr < 0x40 || p + ehdr + payload > end { break; }
        let arch = elf::u32le(b, p + 0x1c)?;
        let flags = elf::u64le(b, p + 0x28)?;
        if kind == KIND_ELF {
            n += 1;
            let data = b[p + ehdr..p + ehdr + payload].to_vec();
            let compressed = flags & FLAG_COMPRESSED != 0 || data.get(..4) != Some(b"\x7fELF");
            out.push(Image { arch, data, compressed, origin: format!("fatbin@{base:#x} #{n}") });
        }
        p += ehdr + payload;
    }
    Some(hdr + size)
}
