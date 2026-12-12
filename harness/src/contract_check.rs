//! `tfa contract check` — Task D1 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, ContractCheckArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &ContractCheckArgs) -> Res<Outcome> {
    not_built("contract check")
}
