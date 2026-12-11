# 축약 순서를 모든 rank·배치에서 고정해 비트 동일 결과 보장 (`deterministic-reduction`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 3개

다른 이름: atomicAdd 대신 공유메모리 블록 트리 축소 + 2단 reduce 로 비트 결정적 합 / 전역 합을 블록 1개로만 수행해 원자연산 순서 비결정성 제거(기울기 노름) / 축약 순서를 모든 rank·배치에서 고정해 비트 동일 결과 보장

## 사례

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/pufferl.cu · block_reduce_sum](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu), [src/algo.cu · ppo_loss_compute -> ppo_loss_reduce<<<1, LOSS_N>>>](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu)
- 학습에 쓰는 법: 손실·통계 축소를 결정적으로 만들어 실행 간 비트 비교·회귀 테스트 가능

```
for (int s = nthreads / 2; s > 0; s >>= 1) {
    if (tid < s) smem[c * nthreads + tid] += smem[c * nthreads + tid + s];
    __syncthreads();
}
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/cuda_utils.cuh · global_sum_single_block_kernel / global_sum_deterministic](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh), [train_gpt2.cu · gpt2_calculate_grad_norm](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu)
- 학습에 쓰는 법: 재현성 디버깅이 필요한 학습은 축소를 2단(블록 부분합 → 단일 블록)으로 고정.
- 함정: 블록 1개라 큰 배열엔 느림 — 블록별 부분합을 먼저 만든 뒤 마지막 단계에만 쓴다.

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/custom_all_reduce.cuh · cross_device_reduce_1stage](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/custom_all_reduce.cuh), [benchmarks/benchmark_batch_invariance.py · main](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/benchmarks/benchmark_batch_invariance.py)
- 학습에 쓰는 법: RL 에서 추론 엔진 로그확률과 학습기 로그확률이 어긋나는 문제(off-policy 오차)를 줄이려면 배치 불변·결정적 커널을 쓴다
- 함정: 순서 고정은 일부 성능을 포기한다(주소 회전으로 링크 부하 분산을 못 함)

```
// note: we don't reorder the address so the accumulation order is the same
// for all ranks, ensuring bitwise identical results
```

