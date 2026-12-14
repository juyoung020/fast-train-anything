#!/bin/sh
set -e
cargo test --release -q --manifest-path harness/Cargo.toml --lib judge::tests::rule_f_stops_when_big_kernels_roofline -- --exact
