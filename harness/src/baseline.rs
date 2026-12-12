//! `tfa baseline` — Task C2 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, BaselineArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &BaselineArgs) -> Res<Outcome> {
    not_built("baseline")
}
