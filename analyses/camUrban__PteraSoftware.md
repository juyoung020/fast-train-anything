# camUrban/PteraSoftware

## 개요
날갯짓 비행용 VLM/UVLM 파이썬 패키지. 핵심은 Numba `@njit(cache=True, parallel=True)` Biot-Savart 커널과 **커널 호출 단위 스레드 수 관리**. relevance: partial (CPU 스레드 동기화 비용 관리 사례로 가치).

## 속도 주장
| 출처 | 내용 |
|---|---|
| README | 정상 대부분 1초 미만, 비정상 1분 미만 |
| solver_run_time.csv (Ryzen 9 9950X) | 5.2.0 vs 5.1.0: 4E12 평가 UVLM 1,614 s(1.11배), 작은 정상 2E05 평가 0.0054 s(0.80배, 회귀) |

## 기법
1. **GRAIN=10,000 평가/스레드** — `threads_for_launch`: 작은 호출은 단일 스레드, 점 개수 상한. 호출 전후 `numba.set_num_threads` 설정·복원.
2. **풀 폭 3/4 상한** — 전 코어 사용 시 배경 작업 하나가 closing barrier 를 지연(주석: 비유휴 조건 전부 최속).
3. **workqueue 레이어 경고** — TBB/OpenMP 없으면 모든 호출에 큰 고정 비용.
4. **점별 카운터 후 직렬 합산** — prange 안 경합 제거.
5. **불변량 직렬 사전 패스** — 와류별 c1, c2 를 병렬 루프 밖으로; free-flight sub-iteration 은 wake 유도속도를 스텝당 1회 계산 후 재사용.
6. **스텝별 wake 배열 사전 할당**, 7. **내용 해시 JSON 풀이 캐시**(스키마 버전 10).
8. **벤치 출처 기록**: 출시일 스택 재구성, 동일 호스트만, headline 평균 금지.

## 검증
CI 단위 테스트 + NUMBA_JIT_COVERAGE, Katz-Plotkin 교재 재현, Yeo 2011 실험 대조.

## 반면교사
작은 구성 회귀(0.80배)는 평균만 보면 묻힘 — 구성별 차트로 드러남. 추정: 매 스텝 조밀 `np.linalg.solve`.

## 출처
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_unsteady_ring_vortex_lattice_method.py
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_convergence_cache.py
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/docs/website/performance.md
- https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/docs/_static/benchmarks/solver_run_time.csv
