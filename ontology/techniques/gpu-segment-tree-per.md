# 우선순위 리플레이 합/최소 세그먼트 트리를 CUDA 로 — 질의·하한 탐색은 질의당 스레드, 갱신은 레벨별 커널 (`gpu-segment-tree-per`)

- 분류: `data-pipeline`
- 병목: `host-sync`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/csrc/cuda_segment_tree.cu · QueryKernel, ScanLowerBoundKernel, RecomputeTree (RecomputeLevelKernel per level), SetLeavesKernel](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/csrc/cuda_segment_tree.cu), [torchrl/csrc/segment_tree.h · CPU 구현](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/csrc/segment_tree.h)
- 학습에 쓰는 법: 우선순위 샘플링을 GPU 에 두어 리플레이 샘플·우선순위 갱신의 CPU 왕복 제거
- 함정: SetLeavesKernel 은 단일 스레드 순차 루프(중복 인덱스 순서 보장용), RecomputeTree 는 갱신 개수와 무관하게 트리 전체를 log₂(capacity) 회 커널로 재계산 — 갱신이 적으면 경로만 갱신하는 편이 쌈(추정)

```
int64_t index = 1;
while (index < capacity) {
  index <<= 1; T left_value = tree[index];
  if (current_value > left_value) { current_value -= left_value; index |= 1; }
}
out[i] = index ^ capacity;
```

