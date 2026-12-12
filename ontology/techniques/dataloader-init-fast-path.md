# 인덱스 캐시를 공유 경로에 미리 만들고 fast_cache_load로 파일 존재 검사·랭크 간 배리어 생략 (`dataloader-init-fast-path`)

- 분류: `preprocessing-reduction`
- 병목: `host-sync`, `lock-contention`, `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: 인덱스 캐시를 공유 경로에 미리 만들고 fast_cache_load로 파일 존재 검사·랭크 간 배리어 생략, defer_npy_index_mmap으로 mmap을 첫 접근까지 지연, 초기 캐시 구축은 멀티스레드

## 사례

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- 근거: [docs/performance-guide.md · Dataloader Initialization Performance (fast_cache_load, defer_npy_index_mmap, num_dataset_builder_threads)](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- 학습에 쓰는 법: 대규모 데이터 혼합의 시작 지연(수 분)을 제거 — 랭크 간 배리어부터 의심.
- 함정: 모든 캐시가 이전 실행에서 만들어져 있어야 함.
- 함정: 지연 mmap은 num_workers>0 프리페치와 함께.

