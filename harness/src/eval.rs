//! `tfa eval` — Task H3 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, EvalArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &EvalArgs) -> Res<Outcome> {
    not_built("eval")
}
