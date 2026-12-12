//! `tfa native new` — Task D2 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, NativeNewArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &NativeNewArgs) -> Res<Outcome> {
    not_built("native new")
}
