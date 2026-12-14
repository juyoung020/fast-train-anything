use crate::clock::GpuCal;
use fta_prof_model::RegionEvent;
use std::collections::HashMap;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"FTARG001";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RawRegion { pub t0: u64, pub t1: u64, pub region: u32, pub block: u32, pub smid: u32, pub warp: u32 }

#[derive(Debug, Clone, Default)]
pub struct RegionFile {
    pub pid: u32,
    pub names: HashMap<u32, String>,
    pub cal: GpuCal,
    pub recs: Vec<RawRegion>,
    pub dropped: u64,
    pub capacity: u32,
    pub sample_shift: u32,
}

fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u64le(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

pub fn read(path: &Path) -> Result<RegionFile, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&b)
}

pub fn parse(b: &[u8]) -> Result<RegionFile, String> {
    let mut f = RegionFile::default();
    let mut o = 0;
    let mut hdr = false;
    while b.len() - o >= 8 {
        let tag = u32le(b, o);
        let len = u32le(b, o + 4) as usize;
        if b.len() - o - 8 < len { break; }
        let p = &b[o + 8..o + 8 + len];
        o += 8 + len;
        match tag {
            0 => { if p.len() < 16 || &p[..8] != MAGIC || u32le(p, 12) != 32 { return Err("not an fta region file (or record size != 32)".into()); } f.pid = u32le(p, 8); hdr = true; }
            1 if p.len() >= 4 => { f.names.insert(u32le(p, 0), String::from_utf8_lossy(&p[4..]).into_owned()); }
            2 if p.len() >= 24 => f.cal.samples.push((u64le(p, 0), u64le(p, 8) as i64 as f64, u64le(p, 16) as f64)),
            3 => {
                f.recs.reserve(p.len() / 32);
                for c in p.chunks_exact(32) {
                    f.recs.push(RawRegion { t0: u64le(c, 0), t1: u64le(c, 8), region: u32le(c, 16), block: u32le(c, 20), smid: u32le(c, 24), warp: u32le(c, 28) });
                }
            }
            4 if p.len() >= 16 => { f.dropped += u64le(p, 0); f.capacity = u32le(p, 8); f.sample_shift = u32le(p, 12); }
            _ => {}
        }
    }
    if !hdr { return Err("region file has no header".into()); }
    f.cal.samples.sort_by_key(|s| s.0);
    Ok(f)
}

impl RegionFile {
            pub fn events(&self, max: usize) -> Vec<RegionEvent> {
        let mut recs: Vec<&RawRegion> = self.recs.iter().filter(|r| r.t1 >= r.t0 && r.t0 != 0).collect();
        recs.sort_by_key(|r| r.t0);
        let skip = recs.len().saturating_sub(max) / 2;
        let mut v: Vec<RegionEvent> = recs.into_iter().skip(skip).take(max).map(|r| RegionEvent {
            region: self.names.get(&r.region).cloned().unwrap_or_else(|| format!("region{}", r.region)),
            block: r.block, sm: r.smid, warp: r.warp, start_ns: self.cal.to_host(r.t0), end_ns: self.cal.to_host(r.t1),
        }).collect();
        v.sort_by_key(|e| e.start_ns);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_synthetic() {
        let mut b = Vec::new();
        let fr = |b: &mut Vec<u8>, t: u32, p: &[u8]| { b.extend_from_slice(&t.to_le_bytes()); b.extend_from_slice(&(p.len() as u32).to_le_bytes()); b.extend_from_slice(p); };
        let mut h = MAGIC.to_vec(); h.extend_from_slice(&7u32.to_le_bytes()); h.extend_from_slice(&32u32.to_le_bytes());
        fr(&mut b, 0, &h);
        let mut n = 3u32.to_le_bytes().to_vec(); n.extend_from_slice(b"load");
        fr(&mut b, 1, &n);
        let mut c = 1_000_000u64.to_le_bytes().to_vec(); c.extend_from_slice(&(-500i64).to_le_bytes()); c.extend_from_slice(&40u64.to_le_bytes());
        fr(&mut b, 2, &c);
        let mut r = Vec::new();
        for x in [2000u64, 2600] { r.extend_from_slice(&x.to_le_bytes()); }
        for x in [3u32, 9, 4, 1] { r.extend_from_slice(&x.to_le_bytes()); }
        fr(&mut b, 3, &r);
        let f = parse(&b).unwrap();
        let e = f.events(100);
        assert_eq!(e.len(), 1);
        assert_eq!((e[0].region.as_str(), e[0].start_ns, e[0].end_ns, e[0].sm, e[0].block), ("load", 1500, 2100, 4, 9));
    }
}
#[cfg(test)]
mod sampling {
    use super::*;
    #[test]
    fn capped_events_keep_every_region_of_a_repeating_pattern() {
        let mut f = RegionFile::default();
        for r in 0..3u32 { f.names.insert(r, format!("r{r}")); }
        for l in 0..1000u64 { for r in 0..3u32 { f.recs.push(RawRegion { t0: 1 + l * 10 + r as u64, t1: 2 + l * 10 + r as u64, region: r, block: 0, smid: 0, warp: 0 }); } }
        let e = f.events(300);
        assert_eq!(e.len(), 300);
        for r in 0..3 { assert!(e.iter().filter(|x| x.region == format!("r{r}")).count() >= 99); }
    }
}
