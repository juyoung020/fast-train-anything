# ECLIPSE-AI4Science/gradsolve

## 개요
JAX GPU ODE 앙상블 풀이기 + 정확한 역방향 기울기. 융합 CUDA(생성)·Warp 커널 + 순수 JAX 재생 adjoint. 미분 가능 시뮬 기반 학습의 모범.

## 속도 주장
| 원문 | 장비 | 조건 |
|---|---|---|
| Lorenz 앙상블 역방향 기울기 diffrax 대비 5.6–14.1배 쌈 | A100/H100/RTX 4090 | FP64, 같은 달성 오차, diffrax 최속 체크포인트 설정 |

## 기법
1. **스레드=궤적, DIM 컴파일 상수** (`kernels/tsit5_template.cu.in`): 상태 배열 레지스터 상주, FSAL. `dispatch.py` `NVAR_CEILING=64`, `DECISION_MAP` 으로 엔진 라우팅.
2. **전치 SoA** `y0[i*n+tid]`.
3. **워프=궤적** (`cuda_rodas5p.build(layout="warp")`, opt-in).
4. **launch 합치기** `parlaunch.py::build_parallel`, `onelaunch.py` — "두 launch = 가장 느린 궤적 합, 한 launch = 더 큰 쪽".
5. **기록-재생 adjoint** `solvers/tsit5_replay.py` (+rodas5p, vern7): dt 열 기록 → `lax.scan` 재생. 파라미터 근처에서만 유효.
6. **코드 생성** `_codegen.py`(@TABLEAU@/@FIELD@), `_scalar_ir.py`, `_scalar_ad.py`, `_sparse_lu.py`(정적 무피벗 LU 펼침), `_lanes.py` 잔차 검사.
7. **정밀도 스위치** fmad, `-DCHEAP_CTRL`(비트 일치 깸).
8. **CPU 빌드 검증**: 같은 `.cu.in` 을 host main 으로.

## 검증·측정
- oracle 대조, fmad·토큰 동일성 테스트. 벤치는 달성 오차 매칭 + 보간, warm-up 제외 최선값, 커널/API/기록 비용 분리.

## 반면교사
- 적응 루프 직접 미분.

## 출처
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/dispatch.py
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/parlaunch.py
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/solvers/tsit5_replay.py
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/benchmarks/README.md
