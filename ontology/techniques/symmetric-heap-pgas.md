# 모든 GPU 가 같은 오프셋에 버퍼를 잡는 대칭 힙으로 원격 주소 계산을 오프셋 덧셈으로 (`symmetric-heap-pgas`)

- 분류: `memory-layout`
- 병목: `communication`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nvshmem](../../analyses/NVIDIA__nvshmem.md)

- 근거: [README.md · symmetric memory for one-sided transfers](https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/README.md)
- 학습에 쓰는 법: 다중 GPU 시뮬 헤일로 버퍼를 대칭 할당하면 커널에서 이웃 GPU 메모리를 직접 put 할 수 있다
- 함정: 대칭 할당은 집합 호출이라 모든 PE 가 같은 순서로 할당해야 함

