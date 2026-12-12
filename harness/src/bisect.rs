//! `tfa bisect` — Task F2 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, BisectArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &BisectArgs) -> Res<Outcome> {
    not_built("bisect")
}
