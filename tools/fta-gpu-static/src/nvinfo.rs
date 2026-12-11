//! `.nv.info` / `.nv.info.<kernel>` attribute stream decoder.
//!
//! Each record: u8 format, u8 attribute, then
//!   EIFMT_NVAL (1): u16 pad                (4 bytes total)
//!   EIFMT_BVAL (2): u8 value, u8 pad        (4 bytes total)
//!   EIFMT_HVAL (3): u16 value              (4 bytes total)
//!   EIFMT_SVAL (4): u16 size, `size` bytes

use crate::elf::{u16le, u32le};

pub const EIFMT_NVAL: u8 = 1;
pub const EIFMT_BVAL: u8 = 2;
pub const EIFMT_HVAL: u8 = 3;
pub const EIFMT_SVAL: u8 = 4;

// Attribute ids (EIATTR_*), as numbered by cuobjdump.
pub const MAX_THREADS: u8 = 0x05;
pub const PARAM_CBANK: u8 = 0x0a;
pub const REQNTID: u8 = 0x10;
pub const FRAME_SIZE: u8 = 0x11;
pub const MIN_STACK_SIZE: u8 = 0x12;
pub const KPARAM_INFO: u8 = 0x17;
pub const CBANK_PARAM_SIZE: u8 = 0x19;
pub const MAXREG_COUNT: u8 = 0x1b;
pub const EXIT_INSTR_OFFSETS: u8 = 0x1c;
pub const CRS_STACK_SIZE: u8 = 0x1e;
pub const MAX_STACK_SIZE: u8 = 0x23;
pub const LD_CACHEMOD_INSTR_OFFSETS: u8 = 0x25;
pub const REGCOUNT: u8 = 0x2f;
pub const CUDA_API_VERSION: u8 = 0x37;
pub const NUM_BARRIERS: u8 = 0x4c;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attr {
    pub fmt: u8,
    pub id: u8,
    /// BVAL/HVAL value (0 for NVAL/SVAL)
    pub val: u32,
    /// SVAL payload
    pub data: Vec<u8>,
}

impl Attr {
    pub fn u32_at(&self, i: usize) -> Option<u32> { u32le(&self.data, i * 4) }
    /// SVAL of shape (u32 symbol index, u32 value)
    pub fn sym_val(&self) -> Option<(u32, u32)> {
        if self.fmt == EIFMT_SVAL && self.data.len() == 8 { Some((self.u32_at(0)?, self.u32_at(1)?)) } else { None }
    }
    pub fn scalar(&self) -> u32 {
        match self.fmt {
            EIFMT_SVAL => self.u32_at(0).unwrap_or(0),
            _ => self.val,
        }
    }
}

pub fn parse(d: &[u8]) -> Result<Vec<Attr>, String> {
    let mut out = Vec::new();
    let mut p = 0;
    while p + 4 <= d.len() {
        let fmt = d[p];
        let id = d[p + 1];
        match fmt {
            EIFMT_NVAL => { out.push(Attr { fmt, id, val: 0, data: vec![] }); p += 4; }
            EIFMT_BVAL => { out.push(Attr { fmt, id, val: d[p + 2] as u32, data: vec![] }); p += 4; }
            EIFMT_HVAL => { out.push(Attr { fmt, id, val: u16le(d, p + 2).unwrap_or(0) as u32, data: vec![] }); p += 4; }
            EIFMT_SVAL => {
                let n = u16le(d, p + 2).unwrap_or(0) as usize;
                let data = d.get(p + 4..p + 4 + n).ok_or("truncated SVAL")?.to_vec();
                out.push(Attr { fmt, id, val: 0, data });
                p += 4 + n;
            }
            0 => { p += 4; } // padding
            _ => return Err(format!("bad nv.info format byte {fmt:#x} at {p:#x}")),
        }
    }
    Ok(out)
}

/// Per-kernel annotation list: records of (u32 kind, u32 code offset).
pub const ANNOTATIONS: u8 = 0x55;
/// Annotation kind printed by cuobjdump as "SpillRefill".
pub const ANNOT_SPILL_REFILL: u32 = 1;
