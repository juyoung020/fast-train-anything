//! `tfa report --native` — Task G1 (fills this file). Interface: skills/training-fast-anything/interfaces.md.
use crate::native_cli::{not_built, NativeReportArgs, Env};
use crate::unit::Outcome;
use crate::util::Res;

pub fn run(_env: &Env, _a: &NativeReportArgs) -> Res<Outcome> {
    not_built("report --native")
}
