# optiland/optiland

## 개요
광학 설계·최적화(NumPy/PyTorch 백엔드, 미분 가능 광선 추적). 학습 도메인은 아니지만 **고속화 공학 규율**이 이 배치에서 가장 뛰어나다. `docs/developers_guide/performance_internals.rst`가 "범용 참조 코드 하나 + 영역 한정 고속 경로, 비트 동일" 원칙과 각 경로의 영역·끄는 법·확인 지점을 표로 관리한다.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 100만 광선 추적 약 3배 (분할 추적) | performance_internals.rst | Windows 한정, Linux는 1.4~1.6배 느려 비활성 |
| 안 쓰는 코드가 루프에 있으면 5~7% 느림 | 같은 문서 | Cooke triplet, 3만·20만 광선 |

## 기법
1. **영역 한정 고속 경로** (`_trace_plan.py::trace_with_plan`): `type(x) is T` 정확 검사, 영역 밖이면 False → 범용 경로.
2. **비트 동일 테스트** (`tests/utils.py::assert_bits_equal`): NaN 위치·부호비트까지. 연산 순서 동일, `x**2`는 배열이면 `x*x`, 스칼라면 `pow`.
3. **계획 표 + 단일 numba 커널** (`_trace_kernel.py::_trace_blocks`): 매 추적마다 int/float 표 생성, 캐시 안 함.
4. **256광선 블록 캐시 상주**: 블록이 모든 면을 통과하는 동안 L1/L2.
5. **두 커널 특수화** (`trace_basic_plan`/`trace_plan`, 플래그 per_ray·newton).
6. **nogil 동적 조각 스케줄** (`_run_parts`): 공유 카운터, 스레드당 약 4조각.
7. **CUDA 호스트 값 일괄 복사** (`_host_values.py`): `bool()`/`isinf` 검사값을 D2H 한 번으로.
8. **평가 epoch 메모** (`_epoch.py`): 128광선 이하에선 epoch 관리 비용이 더 커서 안 씀(측정값).
9. **연속 구간 중복 제거** (`fields/field_types/_runs.py`): 비트로 구간 판정(-0.0 구분).
10. **할당기 임계 분할** (`_chunked_trace.py`): Windows VirtualAlloc 페이지 폴트 회피.
11. **슈퍼 번들 평가기** (`optimization/batched_evaluator.py`).
12. **A/B 교차 상대 게이트** (`benchmarks/perf_regression.py`).

학습에 쓰는 법: 생성된 시뮬레이터 커널에 그대로 적용 가능 — (a) 원본 경로를 참조로 남기고 고속 경로는 영역 한정 + 비트 대조, (b) 분기용 스칼라 읽기를 스텝당 1회 D2H로, (c) 드문 기능은 특수화 플래그로 기본 커널에서 제거, (d) 성능 판정은 같은 기계 A/B 교차 + A/A 잡음 바닥.

## 검증·측정
- 고속 경로 켬/끔 비트 비교, GPU 없이 CPU로 호스트 값 스코프 경로 시험.
- 성능 게이트: 두 ref 교대, 새 인터프리터, 워밍업, `gc.collect()+gc.freeze()`, 최소값, fail-ratio + min-delta(기본 40 ms 미만은 min-delta가 결정), 느린 것만 재확인 10회. 같은 코드도 GitHub 러너에서 1.22/0.80 비율이 나왔다는 기록.

## 반면교사
- 실행 안 되는 코드도 루프 중첩에 있으면 기계어가 바뀌어 5~7% 손해.
- 분할 추적은 OS별로 효과가 반대 — 측정 없이 일반화 금지.

## 출처
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/docs/developers_guide/performance_internals.rst
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/benchmarks/perf_regression.py
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/backend/numpy_backend/_trace_kernel.py
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_trace_plan.py
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/_host_values.py
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/optimization/batched_evaluator.py
