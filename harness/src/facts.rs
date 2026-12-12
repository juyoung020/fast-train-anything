//! `tfa facts` — Task E2 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, FactsArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &FactsArgs) -> Res<Outcome> {
    not_built("facts")
}
