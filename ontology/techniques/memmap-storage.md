# LazyMemmapStorage - 디스크 메모리맵 텐서 리플레이 저장소 (`memmap-storage`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/data/replay_buffers/storages/tensor.py · TensorStorage / MemoryMappedTensor](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/data/replay_buffers/storages/tensor.py)
- 학습에 쓰는 법: 픽셀 관측 수백만 전이 리플레이를 RAM 대신 memmap 에 두고 프로세스 간 공유한다.
- 함정: 임시 memmap 디렉터리 정리를 atexit·시그널 핸들러로 보장(_cleanup_all_memmap_storages)

