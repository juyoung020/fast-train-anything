# Batch circulation (gamma) and 5 stability derivatives (alpha (`batched-primal-derivative-contraction`)

- Category: `vectorization`
- Bottleneck: `memory-bandwidth`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Pack circulation (gamma) and 5 stability derivatives (alpha, beta, p, q, r) into a (k, N) matrix and evaluate simultaneously with a single Biot-Savart geometry pass and einsum

## Cases

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- Evidence: [flightlab/vlm/nearfield.py · _stack_gamma](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/nearfield.py), [flightlab/vlm/nearfield.py · near_field_forces](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/nearfield.py), [flightlab/vlm/induced.py · induced_velocity](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py)
- Use in training: In physics sims dominated by geometric kernel evaluation, bundle primal state and multiple sensitivities (tangent derivatives) into one geometry pass, saving nearly 6x compute.
- Pitfalls: Reuses the per-chunk geometric influence tensor Vb, so more derivatives give more gain, but calls not needing derivatives should use derivatives=False for the k=1 path

```
rows = [gamma] + [dgamma[name] for name in DERIVS]
# inside induced_velocity chunk loop:
out[:, a:b, :] += np.einsum("mnk,gn->gmk", Vb, Gj)
```

