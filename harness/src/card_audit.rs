//! `tfa card audit` — Task E3 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, CardAuditArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &CardAuditArgs) -> Res<Outcome> {
    not_built("card audit")
}
