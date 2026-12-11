# ECLIPSE-AI4Science/gradsolve

- 분야: GPU ODE 앙상블 풀이 + 정확한 역방향 기울기 / JAX + Warp + 생성 CUDA
- 라이선스: MIT, 별 44, 저자 1명

## 속도 주장
| 항목 | 값 |
|---|---|
| 원문 | Lorenz 앙상블 역방향 기울기가 diffrax checkpointed adjoint보다 **5.6~14.1배** 쌈 |
| 장비 | A100, H100, RTX 4090 |
| 조건 | double 정밀도, **같은 달성 오차** |
| 주의 | 커밋된 노트북 결과는 H200 한 대 |

## 속도를 낸 방법
1. **스레드 1개 = 궤적 1개, 차원은 컴파일 상수** (`gradsolve/cuda/kernels/tsit5_template.cu.in`의 `tsit5_fwd_one`): "DIM a compile-time literal so ptxas keeps the state arrays in registers under #pragma unroll". FSAL(`k1 = k7`)로 f 호출 1회 절약. dim ≤ 64일 때만 융합 커널로 라우팅 (`dispatch.py`의 `DECISION_MAP`)
2. **전치 SoA 입출력** (같은 파일 `tsit5_kernel`):
   ```
   for (int i = 0; i < DIM; ++i) yloc[i] = y0[i * n + tid];   // transposed-SoA load
   for (int i = 0; i < DIM; ++i) yf[i * n + tid] = yfl[i];    // store
   ```
   레이아웃 `[DIM, n]` → 이웃 스레드가 연속 주소. 호스트 기본 `(n, dim)`이라 전치 비용 별도
3. **큰 상태는 궤적당 워프 1개** (`gradsolve/cuda/cuda_rodas5p.py` `build(layout="warp")`): 32 lane이 벡터 연산 분담, 공유메모리 `WarpShared`. "opt-in, spike"
4. **실행 합치기** (`gradsolve/cuda/parlaunch.py::build_parallel`): 독립 빌드 K개를 한 launch로 — "two launches cost the sum of their slowest trajectories; one launch costs about the larger". `build_chain`, `onelaunch.py::build_onelaunch`는 한 궤적의 여러 단계를 커널 안에서 이어 붙임
5. **고정 스텝 경로** `solvers/fixed_step_tsit5.py`
6. **정밀도·FMA 스위치**: `-DCHEAP_CTRL`(스텝마다 FP64 `pow`를 FP32 근사로, "opt-in, NOT oracle-bit-parity"), `cuda_rodas5p.build`의 `fmad=True/False`(기준은 `--fmad=false`), `precision="float32"`, `tan_precision="mixed"`
7. **모델 정의에서 커널 생성**: `_codegen.py`가 `.cu.in`에 `@TABLEAU@`(계수표는 JAX 솔버와 단일 출처)·`@FIELD@` 삽입, `_scalar_ir.py`·`_scalar_ad.py`가 JAX 식 → 스칼라 C + Jacobian, `_sparse_lu.py`는 피벗 없는 정적 sparse LU를 직선 코드로 펼침(잔차 검사 `_lanes.py`, 생성 코드 해시 바뀌면 가장 엄격한 검사로 자동 복귀), `warp/jax_field.py::register_jax_field`
8. **기록 후 재생 adjoint** (`solvers/tsit5_replay.py`): `record_tsit5_jax`가 받아들인 dt 열 기록(가장 긴 궤적에 맞춰 패딩) → `make_tsit5_frozen_mesh_closure`가 `lax.scan`으로 재생(`warp/warp_replay.py::replay_solve_jax`)

## 검증
- 테스트 약 80개, oracle 대조(`tests/_oracles/`), `test_cuda_rodas5p_fmad.py`, `test_cuda_rodas5p_token_identity.py`, CI
- 같은 `.cu.in`이 `#ifdef __CUDACC__`가 아니면 stdin을 읽는 host `main`으로 빌드 → GPU 없이 커널 로직 테스트

## 벤치마크 방법 (`benchmarks/README.md`) — 모범
- 요청 오차가 아니라 **실제 달성 오차**(scipy DOP853 rtol 1e-11 기준)로 맞추고 상대 비용은 보간해 읽음
- diffrax는 체크포인트 3설정 중 가장 빠른 값
- warm-up 1회 제외, 여러 번 중 최선
- 시간 경계 명시: 커널만(GPU 상주) / 공개 API(복사 포함) 따로, 기록 일회성 비용 따로

## 주의할 점
- 기울기는 기록한 파라미터 근처에서만 유효("valid near params0")
- CUDA tsit5 템플릿은 궤적당 스칼라 파라미터 하나만
