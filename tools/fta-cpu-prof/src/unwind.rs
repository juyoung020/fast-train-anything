//! Our own x64 Windows unwinder: interprets UNWIND_INFO from the target module's .pdata
//! (read once per module, cached), so a stack walk is a few remote reads per frame and no
//! DbgHelp call. Handles push/alloc/set-fpreg/save-nonvol/machframe codes and chained info.

use crate::pe::{lookup_pdata, RuntimeFunction};
use crate::pyframes::Mem;

pub const RSP: usize = 4;

#[derive(Clone, Copy, Default)]
pub struct Regs {
    pub rip: u64,
    pub r: [u64; 16],
}

/// Unwind one frame. `pdata` is the containing module's table, `base` its load address.
/// Returns false when the walk must stop.
pub fn step(mem: &dyn Mem, base: u64, pdata: &[RuntimeFunction], regs: &mut Regs) -> bool {
    let rva = (regs.rip - base) as u32;
    let Some(mut rf) = lookup_pdata(pdata, rva) else {
        // leaf function without unwind data: return address at [rsp]
        let Some(ra) = mem.u64(regs.r[RSP]) else { return false };
        regs.rip = ra;
        regs.r[RSP] += 8;
        return true;
    };
    let mut prolog_off = rva - rf.begin;
    let mut chain_guard = 0;
    let mut ub = [0u8; 4 + 2 * 256 + 12];
    loop {
        let ui = base + rf.unwind as u64;
        if !mem.read(ui, &mut ub[..4]) { return false; }
        let ver_flags = ub[0];
        let flags = ver_flags >> 3;
        let version = ver_flags & 7;
        let prolog_size = ub[1] as u32;
        let count = ub[2] as usize;
        let frame_reg = (ub[3] & 15) as usize;
        let frame_off = (ub[3] >> 4) as u64;
        let codes_len = count * 2 + if flags & 4 != 0 { (count & 1) * 2 + 12 } else { 0 };
        if codes_len > 0 && !mem.read(ui + 4, &mut ub[4..4 + codes_len]) { return false; }
        let code = |i: usize| -> (u8, u8, u8) { let o = 4 + i * 2; (ub[o], ub[o + 1] & 15, ub[o + 1] >> 4) };
        let slot = |i: usize| -> u16 { let o = 4 + i * 2; u16::from_le_bytes([ub[o], ub[o + 1]]) };
        let in_prolog = prolog_off < prolog_size;
        let mut i = 0;
        while i < count {
            let (off, op, info) = code(i);
            let applies = !in_prolog || (off as u32) <= prolog_off;
            let nslots = match op {
                1 => if info == 0 { 2 } else { 3 },
                4 => 2,
                5 => 3,
                6 => if version >= 2 { 2 } else { 2 },
                7 => 3,
                8 => 2,
                9 => 3,
                _ => 1,
            };
            if applies {
                match op {
                    0 => { // PUSH_NONVOL
                        let Some(v) = mem.u64(regs.r[RSP]) else { return false };
                        regs.r[info as usize] = v;
                        regs.r[RSP] += 8;
                    }
                    1 => { // ALLOC_LARGE
                        let sz = if info == 0 { slot(i + 1) as u64 * 8 } else { slot(i + 1) as u64 | (slot(i + 2) as u64) << 16 };
                        regs.r[RSP] += sz;
                    }
                    2 => regs.r[RSP] += info as u64 * 8 + 8, // ALLOC_SMALL
                    3 => regs.r[RSP] = regs.r[frame_reg].wrapping_sub(frame_off * 16), // SET_FPREG
                    4 => { // SAVE_NONVOL
                        let a = regs.r[RSP] + slot(i + 1) as u64 * 8;
                        let Some(v) = mem.u64(a) else { return false };
                        regs.r[info as usize] = v;
                    }
                    5 => {
                        let a = regs.r[RSP] + (slot(i + 1) as u64 | (slot(i + 2) as u64) << 16);
                        let Some(v) = mem.u64(a) else { return false };
                        regs.r[info as usize] = v;
                    }
                    10 => { // PUSH_MACHFRAME
                        let sp = regs.r[RSP] + if info != 0 { 8 } else { 0 };
                        let (Some(rip), Some(rsp)) = (mem.u64(sp), mem.u64(sp + 24)) else { return false };
                        regs.rip = rip;
                        regs.r[RSP] = rsp;
                        return true;
                    }
                    _ => {}
                }
            }
            i += nslots;
        }
        if flags & 4 != 0 && chain_guard < 32 {
            let o = 4 + ((count + 1) & !1) * 2;
            rf = RuntimeFunction {
                begin: u32::from_le_bytes(ub[o..o + 4].try_into().unwrap()),
                end: u32::from_le_bytes(ub[o + 4..o + 8].try_into().unwrap()),
                unwind: u32::from_le_bytes(ub[o + 8..o + 12].try_into().unwrap()),
            };
            prolog_off = u32::MAX; // chained parent: its prolog fully executed
            chain_guard += 1;
            continue;
        }
        break;
    }
    let Some(ra) = mem.u64(regs.r[RSP]) else { return false };
    regs.rip = ra;
    regs.r[RSP] += 8;
    true
}
