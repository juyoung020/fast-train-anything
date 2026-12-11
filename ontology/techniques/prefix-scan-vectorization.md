# 순차 재귀를 누적 XOR(scan) 한 번으로 벡터화 (`prefix-scan-vectorization`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- 근거: [src/pysampling/algorithms/sobol.py · SobolSampling._sample](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/sobol.py)
- 학습에 쓰는 법: 결합법칙이 성립하는 순차 갱신(할인 누적 보상, GAE 의 일부)은 accumulate/associative_scan 으로 바꾼다.
- 함정: highest_bit 는 여전히 파이썬 루프(점마다) — 남은 병목 추정

```
# _X[i, j] = _X[i-1, j] ^ V[C[i-1]] is a cumulative XOR down the
# column ... XOR-accumulate the per-step generators in one vectorized pass
_X[1:, j] = np.bitwise_xor.accumulate(V[C[: n_sequence - 1]])
```

