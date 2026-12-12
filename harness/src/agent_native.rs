//! `tfa go --flow native` — Task H1 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, GoNativeArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &GoNativeArgs) -> Res<Outcome> {
    not_built("go --flow native")
}
