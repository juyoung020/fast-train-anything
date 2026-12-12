//! `tfa verify` — Task F1 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, VerifyArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &VerifyArgs) -> Res<Outcome> {
    not_built("verify")
}
