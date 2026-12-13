# Compare QP Hessian pattern and values fully via to_bits and reuse the Cholesky factor when equal; promote pre-rotation inverses to cache only after cross-call reuse is confirmed (`bitwise-key-factor-reuse`)

- Category: `warm-start-continuation`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Fully compare QP Hessian pattern and values via to_bits and reuse the Cholesky factorization if identical; promote the pre-rotation inverse to cache only after cross-call reuse is confirmed

## Cases

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- Evidence: [crates/activeset/src/lib.rs · Work::load (hessian_key, factor_reused, initial_j)](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/activeset/src/lib.rs)
- Effect: claim: qp-box 34.2x, qp-zero 13.3x, qp-free-dense 5.9x; source: docs/performance-30/RESULTS.md; conditions: Repeated-Hessian QP batch
- Use in training: For repeated solves with the same matrix (fixed mass matrix, linear MPC Hessian), reuse the factorization keyed on input bits and invalidate immediately when the key differs.
- Pitfalls: Bitwise comparison, not approximate comparison, is required to keep results unchanged
- Pitfalls: The inverse cache is not built until reuse is confirmed, to avoid the cost in use-once cases

```
self.factor_reused = self.factor_valid
    && self.hessian_key.as_ref().is_some_and(|key| {
        key.pattern == h.pattern
            && key.values.len() == h.values.len()
            && key.values.iter().zip(&h.values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    });
if !self.factor_reused {
    // Invalidate before loading any changed or unverified Hessian.
```

