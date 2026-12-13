# b14ckyy/Kite-GC analysis

- Commit 142fe50cf0ecef338daa438e64b49e487161ee80 / 133 stars / Rust+Svelte / relevance: none
- Cross-platform ground control (Tauri). Unrelated to training or simulation speedup.
- Techniques for reference: 10 Hz indexing + full-resolution disposable-cache re-parsing (`src-tauri/src/flightlog/hires.rs`), SQLite WAL and incremental_vacuum (`db.rs`), comparison tests against the INAV decoder (`inav/compare_test.rs`).
- Source: https://github.com/b14ckyy/Kite-GC/blob/142fe50cf0ecef338daa438e64b49e487161ee80/src-tauri/src/flightlog/hires.rs , https://github.com/b14ckyy/Kite-GC/blob/142fe50cf0ecef338daa438e64b49e487161ee80/src-tauri/src/flightlog/db.rs
