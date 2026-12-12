//! `tfa card init` / `tfa card check` — Task E2 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, CardCheckArgs, CardInitArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn init(_env: &Env, _a: &CardInitArgs) -> Res<Outcome> {
    not_built("card init")
}

pub fn check(_env: &Env, _a: &CardCheckArgs) -> Res<Outcome> {
    not_built("card check")
}
