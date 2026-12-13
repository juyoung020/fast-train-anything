# Fully vectorized NumPy Biot-Savart influence assembly with 32 MiB working-memory chunking and tolerated shared-edge duplication (`memory-bounded-chunked-vlm`)

- Category: `vectorization`
- Bottleneck: `memory-capacity`, `python-overhead`
- Repositories: 1

Also known as: Fully vectorized NumPy Biot-Savart influence-coefficient assembly with 32 MiB working-memory chunking and tolerated duplicate shared edges

## Cases

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- Evidence: [flightlab/vlm/induced.py · _chunk_rows](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py), [flightlab/vlm/induced.py · _ring_block](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py), [flightlab/vlm/induced.py · influence_coefficients](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py)
- Use in training: Keep BLAS/SIMD vectorization while preventing O(N^2) intermediate-tensor memory blowup in Python/NumPy N-body, panel and kernel matrix assembly.
- Pitfalls: Shared edges of adjacent panels are evaluated twice, slightly raising arithmetic vs a Julia scalar loop, but a tradeoff that fully removes Python interpreter loop overhead

```
_CHUNK_BYTES = 32 << 20
def _chunk_rows(n_send: int) -> int:
    per_row = max(1, n_send * 3 * 8 * 8)  # ~8 live temporaries of (N,3)
    return max(1, min(4096, _CHUNK_BYTES // per_row))
```

