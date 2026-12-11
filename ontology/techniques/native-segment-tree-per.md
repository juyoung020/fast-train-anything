# 우선순위 리플레이 합/최소 세그먼트 트리를 C++(및 CUDA) 확장으로 (`native-segment-tree-per`)

- 분류: `data-pipeline`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/data/replay_buffers/samplers/prioritized.py · SumSegmentTreeFp32 / CudaMinSegmentTreeFp32](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/data/replay_buffers/samplers/prioritized.py)
- 학습에 쓰는 법: PER 의 O(log N) 갱신·샘플을 네이티브로 해 파이썬 트리 순회를 없앤다.
- 함정: 확장 미빌드 시 None 으로 대체

