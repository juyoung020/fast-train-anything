# 축약 순서를 모든 rank·배치에서 고정해 비트 동일 결과 보장 (`fixed-order-reduction-determinism`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/custom_all_reduce.cuh · cross_device_reduce_1stage](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/custom_all_reduce.cuh), [benchmarks/benchmark_batch_invariance.py · main](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/benchmarks/benchmark_batch_invariance.py)
- 학습에 쓰는 법: RL 에서 추론 엔진 로그확률과 학습기 로그확률이 어긋나는 문제(off-policy 오차)를 줄이려면 배치 불변·결정적 커널을 쓴다
- 함정: 순서 고정은 일부 성능을 포기한다(주소 회전으로 링크 부하 분산을 못 함)

```
// note: we don't reorder the address so the accumulation order is the same
// for all ranks, ensuring bitwise identical results
```

