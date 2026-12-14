#!/bin/sh
set -e
cargo test --release -q --manifest-path harness/Cargo.toml --lib numerics::tests::large_tolerance_is_refused -- --exact
