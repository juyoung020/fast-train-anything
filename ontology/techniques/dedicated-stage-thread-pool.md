# CPU 무거운·큰 버퍼 할당 단계에 전용 스레드 풀을 줘 공유 풀 경합과 jemalloc 아레나 간 페이지 폴트를 줄임 (`dedicated-stage-thread-pool`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `memory-capacity`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- 근거: [docs/source/optimization_techniques/dedicated_stage_threads.rst · Examples from production pipelines](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/dedicated_stage_threads.rst), [docs/source/optimization_techniques/jemalloc.rst · Thread pools and arenas](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/jemalloc.rst)
- 효과: claim: 로더 A 에폭 9.6% 단축, 변환 마이너 폴트/행 152.5→90.3, 로더 B 최대 익명 메모리 751→583 GiB; source: docs/source/optimization_techniques/dedicated_stage_threads.rst; conditions: 운영 파이프라인, 다른 최적화 적용 상태
- 학습에 쓰는 법: 큰 배치 버퍼를 만드는 collate 단계는 같은 스레드에서 반복 실행되게 해 메모리 재사용
- 함정: 가벼운 단계(분할·결합·I/O 대기)는 전용 풀 이득 없음
- 함정: jemalloc 은 8MiB 초과 할당을 즉시 반환하는 전용 아레나로 보내 재사용 시 항상 페이지 폴트

