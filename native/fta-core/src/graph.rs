//! CUDA Graph capture of the whole training iteration and replay. (Task A1)
//!
//! `Graph::capture(ctx, stream, arena, |s| enqueue one step)` records everything the closure
//! enqueues (on `stream` and on side streams joined by events) into one executable graph and
//! stores the arena census (base pointer + offsets). `launch` replays it with one API call;
//! debug builds assert the arena census is unchanged before each launch. Capture refuses an
//! unfrozen arena. CPU contexts have no graphs: the runner calls the step directly.
use crate::arena::Arena;
use crate::guard::{self, Kind};
use crate::stream::{Ctx, Stream};
use crate::types::*;

pub struct Graph {
    exec: *mut std::ffi::c_void,
    pub nodes: usize,
    census: u64,
}
unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}

impl Graph {
    /// Capture one step. The closure must only enqueue work (no sync, no allocation, no host read).
    #[track_caller]
    pub fn capture(ctx: &Ctx, s: &Stream, arena: &Arena, f: impl FnOnce(&Stream) -> Res<()>) -> Res<Graph> {
        if ctx.is_cpu() {
            crate::fta_bail!("graph: CPU context has no CUDA graphs (call the step directly)");
        }
        if !arena.frozen() {
            crate::fta_bail!("graph: capture before arena.freeze() (addresses would move after capture)");
        }
        #[cfg(fta_cuda)]
        {
            ck(unsafe { sys::fta_capture_begin(s.raw()) }, "cudaStreamBeginCapture")?;
            let r = {
                let _scope = guard::step_scope();
                f(s)
            };
            if let Err(e) = r {
                unsafe { sys::fta_capture_abort(s.raw()) };
                return Err(e);
            }
            let mut exec = std::ptr::null_mut();
            let mut nodes = 0usize;
            ck(unsafe { sys::fta_capture_end(s.raw(), &mut exec, &mut nodes) }, "capture end/instantiate (a call in the step is not capturable)")?;
            Ok(Graph { exec, nodes, census: arena.census() })
        }
        #[cfg(not(fta_cuda))]
        {
            let _ = (s, f);
            unreachable!()
        }
    }

    /// Replay the captured step (one API call, counted as one launch).
    pub fn launch(&self, s: &Stream) -> Res<()> {
        guard::note(Kind::Launch);
        #[cfg(fta_cuda)]
        ck(unsafe { sys::fta_graph_launch(self.exec, s.raw()) }, "cudaGraphLaunch")?;
        let _ = s;
        Ok(())
    }

    /// Launch after asserting the arena did not move since capture (debug builds check; release
    /// builds skip the hash).
    pub fn launch_checked(&self, s: &Stream, arena: &Arena) -> Res<()> {
        if cfg!(debug_assertions) && arena.census() != self.census {
            crate::fta_bail!("graph: arena base/layout changed since capture (re-capture or keep buffers fixed)");
        }
        self.launch(s)
    }
    pub fn census(&self) -> u64 {
        self.census
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        #[cfg(fta_cuda)]
        if !self.exec.is_null() {
            unsafe { sys::fta_graph_destroy(self.exec) };
        }
    }
}
