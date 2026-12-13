# Rerun the real workload and record up to 500 real calls of the hot function (`recorded-call-replay-parity`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 2

Also known as: Rerun the real workload and record up to 500 real calls of the hot function, add edge cases answered by the original (NaN, ±inf, -0.0, empty, non-ASCII, shrunk inputs), then replay on the release build / Run the original on generated inputs + real calls, record results, exceptions, mutated args and stdout to cases.jsonl, and replay against the port

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/python/runner.py · edges / derive_edges / same](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/python/runner.py), [src/pipeline.rs · verify](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/pipeline.rs)
- Use in training: Sample env step calls during a real training run and use them as validation inputs for a new kernel
- Pitfalls: recordings hold real args/returns, so use a synthetic workload for sensitive data
- Pitfalls: self-referential values and lone surrogates drop only that call from recording

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/recording.rs · record / fingerprint](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/recording.rs), [src/mismatch.rs · mismatch grouping (likely-cause labels)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/mismatch.rs)
- Use in training: When porting env step/reward functions to C++/CUDA, record original Python calls and replay them on the new implementation to show equivalence
- Pitfalls: No editing records: FNV-1a + per-file sha256 fingerprints in recorded-from.json detect original changes and case edits
- Pitfalls: Functions that read env/module state or take callbacks pass even with a 'do-nothing port', so keep them in the original

