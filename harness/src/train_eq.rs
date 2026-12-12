//! `tfa train-eq` — Task F3 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, TrainEqArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &TrainEqArgs) -> Res<Outcome> {
    not_built("train-eq")
}
