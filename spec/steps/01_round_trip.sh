#!/bin/sh
set -e
cargo test --release -q --manifest-path harness/Cargo.toml --test contract round_trip_has_no_side_doors -- --exact
