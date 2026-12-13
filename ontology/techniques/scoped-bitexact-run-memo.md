# Within one edit solve scope memoize LM runs by a hash of all inputs read (sketch, placement, values, start-point bits, iteration cap) (`scoped-bitexact-run-memo`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Remember, only within one edit-solve scope, by a hash of every input the LM run reads (sketch, placement, values, start-point bits, iteration cap), at most 512 entries, all forgotten at scope end (including panic)

## Cases

### [tangency-labs/solidcraft](../../analyses/tangency-labs__solidcraft.md)

- Evidence: [crates/sketch/src/lm_memo.rs · scope / MEMO / MAX_ENTRIES](https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/crates/sketch/src/lm_memo.rs)
- Effect: claim: Repeated sub-runs were most of the failed-edit time - removed by the memo; source: crates/sketch/src/lm_memo.rs; conditions: Large sketches where the continuation fallback occurs
- Use in training: Continuation and curriculum retries that increase the step count repeat the earlier attempt's sub-runs identically - erase them with a scope-limited bit-key memo.
- Pitfalls: The start point must go into the key bit by bit for results to be exactly equal
- Pitfalls: thread_local + a Drop guard prevent leaks outside the scope and contamination after a panic

```
//! stepped there by continuation, and when that fails, by [`super::solve_in_steps`] in 2, 4, 8
//! and 16 steps: each try starts from the same stored state, and its first sub-steps are runs the
//! tries before it already made, on the same values from the same start. On a sketch whose edit
//! fails that way, those repeats were most of the time
```

