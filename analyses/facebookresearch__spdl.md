# facebookresearch/spdl 분석

커밋 84fdf21ea03aa687436f824571b9555684502374 · relevance core

## 개요
Meta 의 데이터 로딩 라이브러리 + 최적화 방법론 문서. 스레드·락·메모리·CPU 여유 관점에서 이 영역 최고의 자료.

## 속도 주장
| 항목 | 공유 풀 | 전용 풀 |
|---|---|---|
| 로더 A 에폭 | 2,444 s | 2,229 s (−9.6%) |
| 로더 A 변환 폴트/행 | 152.5 | 90.3 |
| 로더 B 최대 익명 메모리 | 751 GiB | 583 GiB |

## 기법
1. **단계별 동시성 (per-stage-concurrency-pipeline)**: 프로세스당 전체 파이프라인 → 단계별 스레드 동시성, 배치는 끝에서.
2. **전용 스레드 풀 (dedicated-stage-thread-pool)** + **jemalloc 아레나 이해**: 공유 풀에서는 다음 배치가 다른 스레드(다른 아레나)에서 할당돼 새 페이지 폴트. 8MiB 초과 할당은 즉시 반환 아레나.
3. **CPU 40% 상한 (cpu-headroom-noisy-neighbour)**: CPU 가 바쁘면 GPU 커널 실행 지연.
4. **헤드스페이스 (cache-upper-bound-headspace)**: 캐시로 로딩 0 상한을 먼저.
5. **직접 collate (direct-collate-into-output)**: `torch.stack(parts, out=out)` 를 공유메모리 아레나에.
6. **큐 통계 (queue-stats-bottleneck-locate)**.

## 측정 방법
여러 실행 평균, 워밍 에폭, 실행 간 편차 이내 차이는 무시.

## 반면교사
"CPU 를 데이터 로딩에 최대로" — 반패턴.

## 출처
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/migration/paradigm_shift.rst
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/dedicated_stage_threads.rst
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/jemalloc.rst
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_guide/noisy_neighbour.rst
- https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/direct_allocations.rst
