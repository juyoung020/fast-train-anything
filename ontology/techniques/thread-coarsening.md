# 스레드당 COARSE_FACTOR개 원소를 먼저 누적한 뒤 블록 축약 (`thread-coarsening`)

- 분류: `kernel-structure`
- 병목: `instruction-throughput`, `thread-oversubscription`
- 사용 저장소: 2개

다른 이름: 스레드 하나가 여러 원소를 먼저 누적한 뒤 트리 축약(스레드 거칠게 하기) / 스레드당 COARSE_FACTOR개 원소를 먼저 누적한 뒤 블록 축약

## 사례

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [03_sum/README.md · v3 (thread coarsening)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/03_sum/README.md)
- 효과: claim: 26.05 → 15.36 us (PyTorch 대비 64% → 106%); source: 03_sum/README.md; conditions: 4070Ti SUPER, M=64 N=32000
- 학습에 쓰는 법: 보상·이점 정규화 축약에서 블록 수를 줄이고 스레드당 일을 늘림
- 함정: 이후 워프 셔플·cooperative groups·벡터 적재는 1~2%만 추가

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- 근거: [lecture_009/reduce_coarsening.cu · CoarsenedReduction](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/reduce_coarsening.cu), [lecture_008/coarsening.cu · VecAddCoarsened](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/coarsening.cu)
- 학습에 쓰는 법: 리턴·이점 축약에서 블록 수와 __syncthreads 횟수를 줄인다
- 함정: vecadd 같은 메모리 한계 커널에서는 coarsening 효과 미미 — 축약처럼 동기화 비용이 있을 때 효과

```
for (unsigned int tile = 0; tile < COARSE_FACTOR; ++tile) {
    unsigned int index = i + tile * blockDim.x;
    if (index < size) sum += input[index];
}
input_s[t] = sum; __syncthreads();
```

