//! `tfa spec ask` — owner assigned by the revised plan (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, Env, SpecAskArgs};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &SpecAskArgs) -> Res<Outcome> {
    not_built("spec ask")
}
