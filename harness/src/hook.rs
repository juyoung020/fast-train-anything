//! `tfa hook pre-tool-use|stop` — Task E5 (fills this file). Interface: skills/training-fast-anything/interfaces.md §8.
//!
//! A hook reads the Claude Code hook JSON on stdin and returns the process exit code itself
//! (0 = allow; 2 = block, reason on stderr; Stop may print `{"decision":"block","reason":...}`).
//! Until E5 lands every hook allows (exit 0, no output), so the registered hooks are inert.
use crate::native_cli::{Env, HookArgs};

pub fn run(_env: &Env, _a: &HookArgs) -> i32 {
    0
}
