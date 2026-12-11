# jbussemaker/adsg-core 분석

## 개요
DLR의 Design Space Graph(DSG) 라이브러리. 선택·연결·추가 설계변수로 이루어진 계층적 아키텍처 설계공간을 방향 그래프로 모델링하고, 이를 최적화 문제(설계벡터 → 아키텍처 → 평가)로 바꾼다. 최적화 알고리즘 자체는 SBArchOpt에 맡긴다. relevance: partial (수학적 최적화의 "문제 인코딩" 쪽).

## 속도 주장
| 주장 | 출처 |
|---|---|
| 발표 수치 없음 | - |

## 기법
### 1. 시간 상한 안에서 인코더 자동 선택 (encoder-auto-selection-timeboxed)
- 병목: 연결 선택(할당 문제)의 인코딩 방식에 따라 설계벡터 크기·낭비율이 크게 달라지고, 일부 인코딩은 만드는 것 자체가 지수적으로 비싸다.
- 구현: `selector.py` `EncoderSelector._get_best_assignment_manager` — 패턴 인코더 → (행렬 수 ≤ 1e3이면) eager 전부 + lazy → 아니면 lazy만. 후보마다 `run_timeout(0.25 s)`, Timeout/MemoryError면 버림. imputation 비율 1, 거리 상관 ≥ 0.95면 즉시 종료.
- 함정: 스레드 강제 종료가 비동기 예외 주입이라 C 코드 안에서는 늦게 멈춤.
- 학습에 쓰는 법: 행동공간 인코딩 후보를 시간 상한 안에서 자동 채점·선택.

### 2. imputation 비율로 인코딩 채점 (imputation-ratio-encoding-metric)
- 설계벡터 조합 수 / 실제 유효 아키텍처 수. 크면 최적화기가 같은 것을 반복 평가. `Encoder.with_early_detect_high_imp_ratio`로 큰 값은 조기 중단.

### 3. numba njit(parallel) + 워밍업 (numba-jit-enumeration)
- `matrix.py` `_validate_matrix`, `yield_matrices`, `_branch_matrices`(parallel=True). `initialize_numba`가 2×2 문제로 먼저 컴파일해 시간 상한 판정에 컴파일 시간이 섞이지 않게 함.

### 4. 설정 해시 디스크 캐시 (persistent-disk-result-cache)
- `MatrixGenSettings.get_cache_key`: src/tgt/제외/존재 패턴 + cache_version → md5. `user_cache_dir('ADSG')`에 pickle. `func_cache.cached_function`은 객체 __dict__에 pickle+md5 키로 저장(직렬화 가능) + lru_cache.

### 5. 빠른/완전 분석기 분리 (fast-vs-complete-analyzer)
- `FastHierarchyAnalyzer`는 상호작용 대부분 무시, 조합 수는 데카르트 곱 상한.

## 검증·측정
- pytest, GitHub Actions(ubuntu/windows, 3.10/3.12), 느린 테스트 별도 워크플로. 성능 벤치마크 없음.

## 반면교사
- 시간 기반 선택에 JIT 시간이 섞이는 문제 → 워밍업으로 해결한 사례.

## 출처
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/selector.py
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/time_limiter.py
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/matrix.py
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/func_cache.py
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/hierarchy/fast.py
