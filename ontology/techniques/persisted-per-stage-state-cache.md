# Store per-feature results/state in the design file to skip timeline re-evaluation on open; shared bodies saved once, thin state when large (`persisted-per-stage-state-cache`)

- Category: `postprocessing-reduction`
- Bottleneck: `memory-capacity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Save per-feature results and state in the design file so opening skips timeline re-evaluation, shared bodies stored once, and state thinned out if large

## Cases

### [tangency-labs/solidcraft](../../analyses/tangency-labs__solidcraft.md)

- Evidence: [crates/doc/src/model_cache.rs · SavedModel / SavedModel::thinned](https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/crates/doc/src/model_cache.rs)
- Use in training: For long preprocessing pipelines (dataset generation, feature extraction), save per-stage results with content sharing so a restart skips recomputation.
- Pitfalls: Thinned-out state is re-evaluated on open

