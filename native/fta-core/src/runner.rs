//! Graph-captured runner (A4). (in progress)
use crate::stream::{Ctx, Stream};
use crate::types::*;
/// Advance the device step counter (capturable; last node of every step).
pub fn step_advance(ctx: &Ctx, s: &Stream, ctl: Dev<StepCtl>) -> Res<()> {
    if ctx.is_cpu() {
        unsafe { ctl.host_mut()[0].step += 1 };
        return Ok(());
    }
    #[cfg(fta_cuda)]
    ck(unsafe { sys::fta_step_advance(ctl.raw(), s.raw()) }, "step_advance")?;
    let _ = s;
    Ok(())
}
