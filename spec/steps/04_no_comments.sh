#!/bin/sh
set -e
cargo test --release -q --manifest-path harness/Cargo.toml --lib comments::tests::fta_code_has_no_comments -- --exact
