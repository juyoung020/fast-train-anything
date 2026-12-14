#!/bin/sh
set -e
cargo test --release -q --manifest-path harness/Cargo.toml --test hook measurement_blocks_have_no_side_doors -- --exact
