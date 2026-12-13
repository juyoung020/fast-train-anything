pub const ST_RUNNING: u8 = 0;
pub const ST_READY: u8 = 1;
pub const ST_WAITING: u8 = 2;

pub const GIL_UNKNOWN: u8 = 0;
pub const GIL_HELD: u8 = 1;
pub const GIL_NOT_HELD: u8 = 2;
pub const NO_WAKER: u32 = u32::MAX;

#[derive(Clone, Copy, Default, Debug)]
pub struct RawSample {
    pub ts_ns: u64,
    pub tid: u32,
    pub state: u8,
        pub wait: u8,
    pub nframes: u16,
        pub gil: u8,
        pub waker: u32,
    slot: u32,
}

pub struct SampleRing {
    samples: Vec<RawSample>,
    frames: Vec<u32>,
    max_frames: usize,
    head: usize,
    len: usize,
    dropped: u64,
}

impl SampleRing {
    pub fn new(capacity: usize, max_frames: usize) -> Self {
        let capacity = capacity.max(1);
        SampleRing { samples: vec![RawSample::default(); capacity], frames: vec![0u32; capacity * max_frames], max_frames, head: 0, len: 0, dropped: 0 }
    }
    pub fn max_frames(&self) -> usize { self.max_frames }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn dropped(&self) -> u64 { self.dropped }

        #[inline]
    pub fn push(&mut self, ts_ns: u64, tid: u32, state: u8, wait: u8, frames: &[u32]) {
        let cap = self.samples.len();
        let idx = (self.head + self.len) % cap;
        if self.len == cap {
            self.head = (self.head + 1) % cap;
            self.dropped += 1;
        } else {
            self.len += 1;
        }
        let n = frames.len().min(self.max_frames);
        let base = idx * self.max_frames;
        self.frames[base..base + n].copy_from_slice(&frames[..n]);
        self.samples[idx] = RawSample { ts_ns, tid, state, wait, nframes: n as u16, gil: GIL_UNKNOWN, waker: NO_WAKER, slot: idx as u32 };
    }

        #[inline]
    pub fn annotate_last(&mut self, gil: u8, waker: u32) {
        if self.len == 0 { return; }
        let cap = self.samples.len();
        let s = &mut self.samples[(self.head + self.len - 1) % cap];
        s.gil = gil;
        s.waker = waker;
    }

    pub fn iter(&self) -> impl Iterator<Item = &RawSample> {
        let cap = self.samples.len();
        (0..self.len).map(move |i| &self.samples[(self.head + i) % cap])
    }

        pub fn for_each_mut(&mut self, mut f: impl FnMut(&mut RawSample, &[u32])) {
        let cap = self.samples.len();
        for i in 0..self.len {
            let s = &mut self.samples[(self.head + i) % cap];
            let base = s.slot as usize * self.max_frames;
            f(s, &self.frames[base..base + s.nframes as usize]);
        }
    }

        pub fn frames(&self, s: &RawSample) -> &[u32] {
        let base = s.slot as usize * self.max_frames;
        &self.frames[base..base + s.nframes as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring_overwrites_oldest() {
        let mut r = SampleRing::new(3, 4);
        for i in 0..5u32 {
            r.push(i as u64, i, ST_RUNNING, 0, &[i, i + 1, i + 2, i + 3, 99]);
        }
        assert_eq!(r.len(), 3);
        assert_eq!(r.dropped(), 2);
        let ts: Vec<u64> = r.iter().map(|s| s.ts_ns).collect();
        assert_eq!(ts, vec![2, 3, 4]);
        let s = r.iter().next().unwrap();
        assert_eq!(r.frames(s), &[2, 3, 4, 5]);
    }
}
