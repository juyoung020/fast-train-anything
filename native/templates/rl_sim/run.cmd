@echo off
cargo run --quiet --release --manifest-path "%~dp0Cargo.toml" -p fta-app -- %*
