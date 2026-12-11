# LuoXueling/MechFoundry

## 개요
LLM 에이전트가 형상 생성→하중·재료 지정→비선형 신-후크 FEM(diffuse Nitsche, 비정합 옥트리)→형상/위상 최적화까지 돌리는 시스템. 수치 코어는 `src/warp_wrapper/core/`(NVIDIA Warp 커널 + AMGX/JAX-AMG + 자체 GMG). PR #4가 성능 최적화의 교과서.

## 속도 주장 (PR #4, RTX A6000, main 대비 번갈아 측정)
| 항목 | 전 → 후 |
|---|---|
| 전방 풀이(벤치 부분집합) | 112 → 12.7 s (약 9배) |
| 준비 | 29.4 → 8.2 s (3.6배) |
| 형상/위상 최적화 | 236→89 s / 239→92 s (2.6배) |
| 접선 조립(깊이 8) | 1.35 → 0.03 s |
| 최대 GPU 메모리 | 11.9 → 4.1 GB |
| GMG vs AMGX | 뉴턴 반복당 2–10배 |

## 기법
1. **값만 쓰는 고정 패턴 조립** (`fast_assembly.py`): 패턴은 연결성에서 메쉬당 1회, 반복마다 qp→element→gather 커널. gather 는 블록당 스레드 1개가 고정 순서로 합산 → 원자 연산 없음, 비트 재현·정확 대칭. 상삼각만 계산. 함정: 값 기반 0블록 prune 은 패턴을 바꿈.
2. **옥트리 GMG** (`gmg.py`): 격자 패리티로 보간(점 탐색 없음), A_c=RAP 의 bsr_mm 을 "compact"(기호)로 1회 후 "masked"(값 gather)로 반복. Chebyshev(블록 Jacobi) 평활, Lanczos 로 고유값 추정, 최조밀 레벨 FP64 Cholesky.
3. **AMG 재사용 문턱** (`jax_amg_solver.py` `REBUILD_THRESHOLD=500`), AMGX 싱글턴 풀(`amgx_solver.py`).
4. **캐시 키 양자화**: 허용오차를 10^k 로 내려 jaxamg 설정 문자열 캐시 적중 유지.
5. **정밀도별 허용오차**: f64 1e-6, 혼합 2e-4 등, 성분별(축별) 판정.
6. **DLPack 무복사 연동**: Warp BSR → JAX CSR, 값만 GPU gather.
7. **하이브리드 접선**: 전방 Gauss-Newton, 수반 정확.
8. **조밀 표→키 탐색**, 불변 스텝 재구축 생략.
9. 설정 스윕: AMGX selector/smoother/sweep 수를 벽시계로 선택 — SIZE_2 는 반복은 적지만 32% 느림.

학습에 쓰는 법: 미분 가능 물리 환경의 스텝 비용을 줄이는 법(패턴/값 분리, 전처리기 재사용, 무원자 결정성)과 프레임워크 간 무복사.

## 검증·측정
- fem.integrate 대조, 참조 사례 8개 잡음 이내, 테스트 884+982개, 두 트리 번갈아 측정, `profile_phases` 단계 타이머.

## 반면교사
- 반복 수만 보고 전처리기 고르기(SIZE_2), float16 SDF 4.6% 위치 오차.

## 출처
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/fast_assembly.py
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/gmg.py
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/amgx_solver.py
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py
- https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/condensation.py
- https://github.com/LuoXueling/MechFoundry/pull/4
