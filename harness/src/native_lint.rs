//! `tfa native lint` — Task E4 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, NativeLintArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &NativeLintArgs) -> Res<Outcome> {
    not_built("native lint")
}
