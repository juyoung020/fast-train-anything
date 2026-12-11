# 32 MiB 작업 메모리 상한 청킹과 공유변 중복 허용으로 NumPy 전면 벡터화 Biot-Savart 영향계수 조립 (`memory-bounded-chunked-vlm`)

- 분류: `vectorization`
- 병목: `memory-capacity`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- 근거: [flightlab/vlm/induced.py · _chunk_rows](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py), [flightlab/vlm/induced.py · _ring_block](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py), [flightlab/vlm/induced.py · influence_coefficients](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py)
- 학습에 쓰는 법: Python/NumPy 기반 N-body·패널·커널 행렬 조립에서 O(N^2) 중간 텐서 메모리 폭증을 막으면서 BLAS/SIMD 벡터화를 유지한다.
- 함정: 인접 패널 공유변을 중복 평가하므로 Julia 스칼라 루프 대비 산술 연산량은 다소 증가하지만 Python 인터프리터 루프 오버헤드를 완전히 제거하는 절충임

```
_CHUNK_BYTES = 32 << 20
def _chunk_rows(n_send: int) -> int:
    per_row = max(1, n_send * 3 * 8 * 8)  # ~8 live temporaries of (N,3)
    return max(1, min(4096, _CHUNK_BYTES // per_row))
```

