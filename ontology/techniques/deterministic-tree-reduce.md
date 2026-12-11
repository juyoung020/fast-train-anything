# atomicAdd 대신 공유메모리 블록 트리 축소 + 2단 reduce 로 비트 결정적 합 (`deterministic-tree-reduce`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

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

