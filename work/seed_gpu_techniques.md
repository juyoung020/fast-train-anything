# GPU 시뮬레이터 고속화 기법 모음

32개 저장소 코드 조사([README](README.md), [repos/](repos/))에서 뽑은 기법을 **병목별로** 정리했다. 기법마다 무엇을 푸는지, 어떻게 하는지, 실제 사례와 효과, 함정을 적었다. 효과 수치는 각 저장소가 스스로 발표한 값이다.

순서: 0 진단 → 1 커널 구조 → 2 메모리 → 3 레지스터·occupancy → 4 정밀도 → 5 분기 → 6 실행 오버헤드 → 7 학습 루프 → 8 코드 생성 → 9 큰 선형계 → 10 다중 GPU → 11 미분 → 12 측정 → 13 검증 → 체크리스트

---

## 0. 먼저 병목을 잰다

- **물리 시간과 전체 시간을 따로 잰다.** playground는 물리 SPS와 env SPS를 나눠 "framework overhead %"를 낸다. 물리가 전체의 p만큼이면 물리를 아무리 빨리 해도 전체는 최대 1/(1−p)배 빨라진다(jsbsim-f16-cuda의 Amdahl 계산). 실제로 jsbsim-f16-cuda는 물리를 CUDA 커널로 바꾼 뒤 물리 비중이 0.2 %가 됐고, 그때부터 병목은 정책·관측·보상 쪽이다.
- **프로파일은 계층으로 내려간다**(Newton `docs/guide/performance.rst`):
  1. 벽시계로 단계별 시간
  2. Nsight Systems로 GPU 유휴 구간, 커널 launch 간격
  3. Nsight Compute로 커널 하나의 SOL, wave 수, 레지스터·스필. `--graph-profiling node`로 그래프 안 커널을 개별로 본다
- **커널 속성을 코드로 뽑는다**: `cuFuncGetAttribute`로 레지스터·local·const 크기, `cuOccupancyMaxActiveBlocksPerMultiprocessor`로 occupancy를 구한다(AI Pilot 1위 `tests/profile_kernel.py`).
- **메모리 대역폭에 묶인 코드는 T_eff로 본다**(ParallelStencil): T_eff = 실제로 읽고 쓴 바이트 / 시간. 이것을 memcopy 상한과 비교한다. P100에서 상한의 70 %를 냈다.

## 1. 커널 구조: 메가커널

**1-1. 스레드 1개 = 개체 1개(비행기·드론·궤적·world)**
- 푸는 문제: 개체끼리 독립이면 동기화와 통신이 필요 없다.
- 사례: jsbsim-f16-cuda, AI Pilot 1위, gradsolve, DiffEqGPU `EnsembleGPUKernel`.
- 함정: 개체끼리 상호작용(충돌, 미사일)이 생기면 스레드 사이 동기화가 필요하다.

**1-2. 하위 스텝 루프를 커널 안에 넣는다**
- 상태를 처음에 한 번 읽고, 레지스터에서 N 스텝을 돌린 뒤 끝에 한 번 쓴다.
  ```c
  FdmState s = st[a];
  for (int i = 0; i < substeps; i++) fdm_step(&s, ...);
  st[a] = s;
  ```
- 효과: jsbsim-f16-cuda는 같은 수식을 torch 연산 + CUDA graph로 돌릴 때보다 87~227배 빨랐다.
- JAX에서는 같은 일을 `jax.jit` + `lax.scan(length=n_sub)`로 한다(crazyflow `build_step_fn`, AeroPlanax). `unroll`을 키우면 융합이 늘지만 컴파일 시간도 늘어난다.
- 함정: 하위 스텝마다 외부 입력이 바뀌어야 하면 쓸 수 없다.

**1-3. 연산마다 커널을 부르지 말고 풀이 전체를 커널 하나로**
- DiffEqGPU의 핵심 교훈이다.
  - `EnsembleGPUArray`는 연산마다 배열 커널을 부르고, 배치 전체가 dt를 공유해서 가장 어려운 궤적이 모두를 끌어내린다.
  - `EnsembleGPUKernel`은 풀이 전체가 커널 하나이고, 궤적마다 dt를 따로 적응한다.
- PyTorch·JAX 텐서 연산으로 짠 시뮬(NeuralPlane, rotorpy 배치판)이 느린 이유가 이것이다.

**1-4. 큰 상태는 개체 1개당 워프 1개**
- 상태 차원이 커서 레지스터에 다 안 들어가면, 워프의 32 lane이 벡터 연산을 나눠 맡는다(gradsolve `build(layout="warp")`, 공유메모리 `WarpShared`).
- 기준: gradsolve는 dim ≤ 64이면 스레드 1개, 그보다 크면 워프 방식으로 보낸다(`dispatch.py`).

**1-5. 부가 계산은 필요할 때만**
- crazyflow는 충돌(MJX)을 매 스텝 하지 않는다. 플래그만 세우고 `contacts()`나 `render()`를 부를 때 동기화한다.
- nexus는 고장 주입 단계를 첫 고장이 들어올 때만 그래프에 붙인다. 주입이 없으면 비용이 0이다.

## 2. 메모리

**2-1. SoA(필드별 배열)**
- 이웃 스레드가 연속 주소를 읽게 해서 메모리 접근을 coalesce한다.
- 사례: jsbsim-f16-cuda는 `pos, uvw, quat…` 필드별 배열에 `__restrict__`를 붙인다. gradsolve는 `[DIM, n]` 전치 레이아웃으로 `y0[i*n + tid]`를 읽는다.
- 반례: AI Pilot 1위는 808 B AoS 구조체를 통째로 로드한다. 하위 스텝이 많으면 연산이 지배해서 차이가 작아지지만, 하위 스텝이 1이면 손해가 크다(추정).
- 함정: 호스트 쪽 레이아웃이 `(n, dim)`이면 전치 비용이 따로 든다.

**2-2. 테이블 보간**
- 위치 찾기: 선형 탐색 `while(x[r]<key) r++`은 스레드마다 루프 횟수가 달라 분기가 갈라진다(AI Pilot 1위). 이분 탐색이나 searchsorted(jsbsim-f16-cuda `bracket`, AeroPlanax)를 쓴다. 균등 격자라면 나눗셈 한 번으로 끝난다.
- 같은 축을 쓰는 계수는 인덱스를 한 번만 계산해서 공유한다(jsbsim-f16-cuda `a1i`, `a2rt`).
- 상수: 작은 상수는 `__constant__`에 둔다. 스레드마다 다른 인덱스로 읽는 큰 테이블은 constant cache에서 직렬화되므로 global이나 `__ldg`가 낫다(추정).
- 반례: NeuralPlane은 테이블을 작은 MLP로 근사했다. 오차가 생기고, 계수마다 작은 GEMM이 따로 돌아 오히려 느릴 수 있다.
- 함정: 축 순서가 틀리면 조용히 틀린 물리가 나온다. AeroPlanax는 (DH, beta, alpha) 순서 테이블에 인자를 잘못 넣는 버그가 있었다. 테이블 조회도 반드시 참조와 대조한다.

**2-3. 고정 용량 버퍼 + overflow 플래그**
- 개체마다 개수가 다른 것(접촉 등)은 전체 공용 풀을 미리 할당하고 `atomic_add`로 append한다(MJWarp `_add_geom_pair`). 그래프 캡처가 가능해지는 전제 조건이기도 하다.
- 함정: 한도를 넘은 항목은 조용히 버려진다. 개체마다 overflow 비트를 두고, 측정 결과에 "overflow 0"을 함께 출력한다.

**2-4. dense와 sparse를 자동 선택**
- 차원이 크면 CSR로 바꾼다. MJWarp는 nv > 60에서 CSR을 써서 408 MB를 84 MB로 줄였다. XCALibre는 CSC를 CSR로 바꾸고 커널을 행 기준으로 다시 짜서 단일코어 대비 17배가 됐다.
- GPU에서는 대체로 dense, TPU에서는 sparse가 유리하다(MJX 문서).

**2-5. 공유메모리 캐시는 재서 확인한다**
- ParallelStencil `memopt`처럼 스텐실 이웃 값을 재사용할 때는 효과가 크다.
- MJWarp는 EFC 데이터를 shared tile에 캐시해 봤지만 효과가 없었다. 재사용이 없으면 소용없다.

## 3. 레지스터·occupancy

**3-1. 레지스터 상한 스윕**
- 방법: `CU_JIT_MAX_REGISTERS`(또는 `__launch_bounds__`, `-maxrregcount`)를 None/144/128/112/96/88로 바꿔 가며 레지스터 수, 스필, occupancy, 처리량을 표로 뽑는다(AI Pilot 1위 `tests/profile_regcap.py`).
- 효과: FP64 커널의 occupancy가 17 %(255 레지스터)에서 42 %(96)로 올랐고, 처리량이 +24 %(하위 스텝 1), +12 %(하위 스텝 4) 늘었다.
- 함정: 너무 낮추면 local memory로 스필이 생겨 오히려 느려진다. GPU와 정밀도마다 최적값이 달라 매번 다시 스윕한다.

**3-2. 차원과 설정을 컴파일 상수로**
- `#pragma unroll` 아래에서 상태 배열이 레지스터에 남는다(gradsolve "DIM a compile-time literal"). PyFR은 차원 수·변수 수·정밀도를 템플릿으로 박는다.

**3-3. 블록 크기와 wave**
- world당 스레드 수를 occupancy로 정한다(MJWarp `efc_threads_per_world()`, 6 waves).

## 4. 정밀도

**4-1. 소비자 GPU에서는 FP32가 기본**
- 소비자 GPU의 FP64 처리량은 FP32의 1/64이다. AI Pilot 1위는 FP32가 FP64보다 7.3배 빨랐다.
- 정책을 명시한다: crazyflow는 기본 float32이고 `freq > 10_000`일 때만 x64를 요구한다.
- FP64 + `torchdiffeq`인 rotorpy 배치판이 반면교사다.

**4-2. 큰 절대좌표는 FP32에 두지 않는다**
- ECI 절대좌표를 FP32로 두면 6초에 43 ft씩 위치가 흐른다(AI Pilot 1위 `TOL_FP32`).
- 국소 원점 기준 상대좌표를 쓰거나, 위치만 FP64로 둔다(추정).

**4-3. 소스 하나에서 두 정밀도를 생성**
- AI Pilot 1위 `to_fp32()`: 검증된 FP64 소스의 리터럴에 `f`를 붙이고 `double`을 `float`로 치환한다. jsbsim-f16-cuda는 코드 생성 단계의 `REAL` 타입으로 정한다.
- 함정: 리터럴에 `f`가 빠지면 조용히 FP64로 승격된다.

**4-4. 혼합 정밀도 반복 개선**(반복 솔버)
- 잔차와 갱신은 FP64로, 행렬·전처리·Krylov는 FP32로 한다. 반복당 메모리 트래픽이 절반이 된다(XCALibre `MixedF32`).
- 함정: FP32로 한 번 풀어서는 잔차를 약 1e-5 이상 줄이지 못한다. rtol까지 보정을 반복한다.

**4-5. 비싼 수학 함수 근사**
- gradsolve `-DCHEAP_CTRL`은 FP64 `pow`를 FP32 근사로 바꾼다. 비트 대조가 깨진다고 명시하고 opt-in으로 둔다.

**4-6. FMA**
- 검증 빌드는 `--fmad=false`로 CPU·torch 참조와 비트 수준으로 대조한다(jsbsim-f16-cuda: 상대 차이 5.3e-14, AI Pilot 1위: 위치 차이 0 ft).
- 검증이 끝난 학습 빌드는 FMA를 켜도 된다. 단, 속도 차이를 잰 저장소는 없으니 직접 재 본다.

## 5. 분기(divergence)

**5-1. 설정 분기는 컴파일 시점에 없앤다**
- 제어 모드·적분기·스킴은 템플릿, `constexpr`, NVRTC 특수화로 커널을 따로 만든다.
- JAX: 파이썬 `match`와 static 인자로 trace 시점에 고른다(crazyflow, AeroJAX `static_argnames`).
- MJWarp는 `cone_type`과 `ls_iterations`를 factory 인자로 받아 분기를 없애고 루프를 펼친다.
- 함정: 설정이 바뀔 때마다 재컴파일된다.

**5-2. 데이터 분기는 마스크로**
- 리셋: `jnp.where(mask, init, state)`(crazyflow `pytree_replace`). CUDA라면 스텝 커널 안에서 `done[i] ? init[i] : s[i]`로 한다.
- 다중 주기: 500 Hz 물리와 100 Hz 제어를 "이번 스텝에 갱신하나" 마스크로 한 커널에서 돌린다(crazyflow `controllable`).
- 함정: 마스크가 거의 다 false여도 전체 메모리를 읽고 쓰는 대역폭 비용이 든다.

**5-3. 고정 스텝**
- RL 시뮬은 고정 dt가 기본이다. 분기가 갈라지지 않고 결정론적이다. 적응 스텝은 가장 느린 개체가 실행 하나의 시간을 결정한다(DiffEqGPU, gradsolve).
- 적응형 `solve_ivp(RK45)`를 쓰는 rotorpy 순차판이 반면교사다.

**5-4. 반복 수가 개체마다 다르면**
- 수렴한 개체는 빠지고, 남은 개체만 megakernel로 처리한다(MJWarp `_solve_megakernel_round`: "no world waits for the slowest one").
- 끝난 env는 그 자리에서 리셋해 lane이 놀지 않게 한다(자동 리셋, 7-2).
- 독립 작업 K개를 launch 하나로 합친다(gradsolve `build_parallel`: 두 번 launch하면 각 실행에서 가장 느린 것의 합, 한 번이면 둘 중 큰 쪽).

## 6. 실행 오버헤드와 동기화

**6-1. CUDA Graph**
- 스텝 하나의 커널 묶음을 녹화해 한 번에 재생한다(MJWarp `wp.ScopedCapture`, PyFR `cuGraphCreate`, jsbsim-f16-cuda torch 백엔드).
- 효과: torch 백엔드 18.9 M → 33.8 M(1.8배), nexus PID 루프 약 19배. 이미 커널이 하나로 융합돼 있으면 효과가 거의 없다.
- 함정:
  - 캡처 전에 모든 버퍼를 할당하고 eager warm-up을 1회 한다.
  - 캡처 영역 안에서는 동기화, 동적 shape, 호스트 분기를 쓸 수 없다.
  - dt나 launch 크기가 바뀌면 다시 캡처한다.
  - 같은 버퍼를 재사용하므로 난수 시드는 그래프 안의 장치 카운터로 바꾼다(nexus: 안 바꾸면 PX4가 "멈춘 센서"로 본다).
  - double-buffer를 홀수 하위 스텝으로 돌리면 버퍼 교대가 꼬인다(Newton).

**6-2. 조건부 그래프 노드**
- 수렴 루프를 `capture_while`과 장치 쪽 카운터로 처리하면 호스트 동기화가 없어진다(MJWarp, CUDA 12.4 이상).
- JAX에서는 `lax.while_loop`/`fori_loop`가 같은 역할이다(jax-rans GMRES).

**6-3. 호스트 동기화를 없앤다**
- 금지 목록: `.item()`, `.tolist()`, `nonzero()`, 매 스텝 `print`, 매 스텝 `synchronize`.
- AI Pilot 1위도 첫 reset 경로에 `nonzero().tolist()`가 남아 있었다.

**6-4. 호스트 단계가 꼭 필요하면 그 지점에서만 그래프를 자른다**
- nexus 예: `graph(…step→imu) host(truth) graph(record)`.

**6-5. 의존성 없는 단계는 side stream으로**
- 캡처 중에 두 번째 스트림으로 갈랐다가 `wait_stream`으로 합친다(MJWarp `side_stream()`).

## 7. 학습 루프 전체

**7-1. 관측·보상·종료 계산을 커널로 융합**
- AI Pilot 1위 `gen/obs_kernel.cu`는 env 1개를 스레드 1개가 맡는다. RL 한 스텝이 50 ms에서 3.68 ms로 줄었고(13.6배), 학습 작업 전체는 180 s에서 2 s로 줄었다(90배).
- 함정: 보상을 바꿀 때마다 CUDA를 고쳐야 한다. CPU 참조와 1e-13까지 대조하는 테스트를 같이 둔다(`tests/obs_reward_val.py`). 보상·관측을 원본에서 생성하면 이 부담이 줄어든다(8장).

**7-2. 호스트 없는 자동 리셋**
- 초기조건 풀을 GPU에 한 번 올려 두고, `randint`로 고른 뒤 `torch.where(done, pool[pick], state)`로 바꾼다(AI Pilot 1위 `_ensure_ic_pool`). jsbsim-f16-cuda `reset(mask=)`도 그래프 안에 넣을 수 있다.
- 함정: 풀이 작으면 초기조건 다양성이 줄어든다.

**7-3. 에피소드 위상 엇갈림**
- 시작할 때 env마다 무작위 길이로 워밍업한다. 리셋이 한꺼번에 몰리는 것과 데이터 상관을 막는다(AI Pilot 1위 `reset(stagger=True)`). 워밍업 중에는 관측 계산을 건너뛴다.

**7-4. GPU 상주 롤아웃 버퍼**
- 롤아웃, GAE, PPO 업데이트, 상대 정책 추론까지 전부 GPU 텐서로 처리한다(AI Pilot 1위 `ppo_gpu.py`).
- 효과: jsbsim-f16-cuda 사례에서 CPU 파이프라인 대비 end-to-end 125배. 대부분은 수만 개 병렬 env와 큰 미니배치 덕분이다.
- 함정: 메모리가 T × env 수에 비례한다.

**7-5. 핫루프에서 안 쓰는 계산을 뺀다**
- 롤아웃에서는 엔트로피를 계산하지 않는다. 그리고 그것을 테스트로 고정한다(AI Pilot 1위 `hotloop_val.py`, `patch(side_effect=AssertionError)`).

**7-6. 준비와 피드백 분리**
- 관측과 무관한 계산은 다음 관측이 오기 전에 미리 끝낸다(acados RTI의 PREPARATION/FEEDBACK).

## 8. 코드 생성

**8-1. 모델 데이터에서 상수·테이블·커널을 생성한다**
- 사례: jsbsim-f16-cuda(f16.xml → npz → CUDA 소스), AI Pilot 1위(`gen_c_fdm.py` → `f16_gen.cuh` "AUTO-GENERATED"), gradsolve(계수표 단일 출처 → `.cu.in`의 `@TABLEAU@`/`@FIELD@`), acados(CasADi + tera 템플릿), crocoddyl(CppADCodeGen).
- 효과: 숫자가 두 군데에 있는 문제와 손 포팅 오류가 사라진다.

**8-2. 템플릿 DSL로 백엔드별 커널 생성**
- PyFR은 Mako 템플릿에 `pyfr.ndrange`로 완전 언롤하고, generator가 `__restrict__`·launch bounds·공유메모리를 붙여 NVRTC로 컴파일한다. CUDA/HIP/Metal/OpenCL/OpenMP를 같은 소스로 낸다.
- Julia: `@generated`로 방정식 항을 컴파일 타임에 펼쳐 셀당 커널 하나로 만든다(XCALibre), `@parallel` 매크로(ParallelStencil).

**8-3. 상수 행렬은 값을 코드에 박고 후보 중 자동 튜닝**
- PyFR GiMMiK: 행렬 값을 박은 matmul 후보 10개를 만들고, 각각 5회 실측해 가장 빠른 것을 고른다. 작고 상수이고 희소한 행렬에서는 cuBLAS보다 빠르다.

**8-4. NVRTC 런타임 컴파일 + 디스크 캐시**
- 빌드 단계가 없어진다(jsbsim-f16-cuda, AI Pilot 1위, PyFR).
- 함정: 첫 컴파일에 수 초가 걸린다. 캐시 키에 GPU arch, 옵션, 정밀도를 반드시 넣는다.

**8-5. 생성기에도 안전장치**
- 피벗 없는 LU를 생성하면 잔차 검사를 붙인다. 생성 코드의 해시가 바뀌면 가장 엄격한 검사로 자동 복귀한다(gradsolve `_lanes.py`).

## 9. 큰 선형계·암시적 솔버

- **행렬 없는 Newton-Krylov**: `jax.linearize`로 JVP를 한 번 만들어 Krylov 전체가 재사용한다(jax-rans).
- **전처리는 분해와 적용을 분리**: 분해는 Newton 스텝당 1회, 적용은 반복마다 한다. 적용 1회가 9 ms에서 0.5 ms가 됐다(jax-rans).
- **순차 알고리즘의 병렬판**: Thomas 알고리즘 대신 순환 축소를 써서 Newton 스텝이 136 ms에서 21.5 ms가 됐다(jax-rans). 긴 지평선은 시간축 병렬 condensing으로 나눈다(aligator).
- **작은 블록은 GEMM 대신 원소곱**: 8×8 이하는 `sum(block * v)`로 쓴다. 배치 dot은 벤더 GEMM을 따로 launch하지만 원소곱은 XLA가 융합한다(jax-rans `SMALL_BLOCK=8`).
- **tile 연산**: 작은 dense Cholesky는 공유메모리 tile에서 처리하고(`wp.tile_cholesky_inplace`), 리덕션은 tile_reduce로 묶는다(MJWarp).
- **구조를 활용한 Riccati + 소형 행렬 커널**: fatrop, acados(HPIPM/BLASFEO), 부분 condensing.
- **수렴 판정을 목적량으로**: 잔차 대신 힘 계수로 판정해 반복이 6000에서 940으로 줄었다(841 s → 57 s, jax-rans). slipstream은 자동 정지로 30–40 %를 줄였다.

## 10. 다중 GPU

- **개체 축 샤딩**: 개체끼리 통신이 없으면 GPU별로 나누기만 하면 된다(crazyflow `NamedSharding`, 파라미터는 복제).
- **헤일로 교환**: `shard_map` 안에서 `lax.ppermute`(jax-rans)를 쓴다. V100 4장에서 1.8배였다. 성능보다 메모리 용량 확보 목적에 가깝다.
- **통신 숨기기**: 경계를 먼저 계산하고 MPI 교환을 내부 계산과 겹친다(ParallelStencil `@hide_communication`). GPU 1024장까지 거의 이상적으로 확장됐다.

## 11. 시뮬레이터를 통과하는 미분 (필요할 때만)

- JAX로 짜면 `jax.grad`가 공짜로 따라온다(crazyflow, AeroJAX, AeroPlanax).
- **기록 후 재생 adjoint**: 순방향에서 dt와 분기를 기록하고, 역방향은 고정 길이 `lax.scan`으로 다시 돈다. diffrax보다 5.6~14.1배 싸다(gradsolve). 기록한 파라미터 근처에서만 유효하다.
- `lax.while_loop`는 역방향 미분이 안 된다. 고정 길이 scan으로 바꾼다(OpenSCvx 주의 사항).
- 그래프 캡처와 미분의 공통 전제는 "호스트 경계를 넘지 않는 것"이다(nexus, Warp tape).

## 12. 측정 방법

1. **단위를 고정하고 정의를 적는다**: "한 스텝"에 무엇이 들어 있는지(물리 하위 스텝인지 제어 스텝인지, env 하나가 비행기 몇 대인지) 적는다. 개체 수 × 스텝 / 초. 비교할 때는 물리 시간 기준(초당 시뮬하는 개체·초)으로 환산한다.
2. **warm-up과 컴파일을 뺀다.** 최대/최소 시간비가 10배를 넘으면 JIT 컴파일이 섞였다고 경고한다(crazyflow). startup과 steady-state는 따로 보고한다(Newton). 앞 250 스텝을 버린다(nexus).
3. **동기화는 배치 앞뒤로만 한다**: warm-up → sync → N 스텝 → sync. 매 스텝 sync는 지연을 처리량에 섞는다(MJWarp `cli.unroll`의 약점). sync가 아예 없으면 비동기라 시간이 과소 측정된다(NeuralPlane의 약점).
4. **측정 루프 안에 다른 일을 넣지 않는다**: 상태 복사(AI Pilot 1위), print(NeuralPlane의 JSBSim 비교)가 섞이면 안 된다.
5. **시간 경계를 밝힌다**: 커널만(GPU 상주)인지, 공개 API(복사 포함)인지, 일회성 비용(컴파일·기록)인지 따로 보고한다(gradsolve).
6. **같은 정확도에서 비교한다**: 요청 오차가 아니라 실제 달성 오차를 맞추고, 상대 도구는 가장 빠른 설정으로 돌린다(gradsolve).
7. **반복과 분산**: 여러 번 재서 최선이나 중앙값을 쓰고 분산을 기록한다. 1000틱 창 단위 분산도 쓴다(nexus).
8. **정상 동작인지 같이 출력한다**: "터지거나 접촉을 버린 run은 빨라 보인다"(Newton). 발산 0, overflow 0, 수렴한 world 수를 함께 출력한다(MJWarp).
9. **결과를 바꾸는 최적화를 구분한다**: 결과 보존형(그래프, sync 제거)과 결과 변경형(반복 수·하위 스텝·정밀도 축소)으로 나누고, 결과 변경형은 정확도 지표로 같이 판정한다(Newton).
10. **기록을 남긴다**: 결과 JSON에 git 리비전, 장비, 환경을 저장한다(jax-rans `--batches`). 장면과 설정은 dict로 선언하고, 고정 제어열 replay와 asset 커밋 해시를 쓴다(MJWarp `BENCHMARKS`).
11. **CI 성능 게이트**: 고정 하드웨어 기준값과 비교해 회귀를 막는다(nexus A10G, Newton PR마다 ASV compare). 반복 횟수 평균·최대도 지표로 추적한다.

## 13. 검증 (빠른데 틀리면 소용없다)

- **참조 구현과 필드별 대조**: MJWarp는 CPU MuJoCo와 `assert_allclose`를 하고 모듈마다 테스트를 짝으로 둔다. jsbsim-f16-cuda는 JSBSim과 1프레임씩 대조한다. AI Pilot 1위는 6초 golden 궤적에서 위치 오차 0.036 ft였다.
- **검증기 자체를 검증**: 버그를 일부러 되살렸을 때 실패하는지 본다(jsbsim-f16-cuda `--negative`).
- **같은 소스를 CPU로도 빌드**: GPU 없이 커널 로직을 테스트한다(gradsolve `.cu.in` → host `main`). Warp CPU 백엔드로 CI를 돌린다(MJWarp).
- **비트 결정성 테스트**: 같은 입력으로 두 번 돌려 비트를 비교한다(MJWarp `determinism_test.py`). atomic 없이 개체당 스레드 1개 구조면 비트 결정론까지 가능하다. atomic을 쓰면 CPU 단일 스레드를 비트 기준으로 두고 GPU는 허용오차로 판정한다(nexus).
- **정적 분석**: atomic 사용 등을 PR에서 표시한다(MJWarp `kernel_analyzer`). 범위 밖 접근은 디버그 모드로 검사한다.
- **validation 폴더**: 케이스마다 `case.json`, `numerical.json`, `reference.json`(출처·허용오차)을 두고, 원본 데이터는 `references/<출처>/`에 둔다. 솔버는 케이스를 모르게 한다. unit / verification / validation 3단으로 나눈다(jax-rans).
- **수렴 차수 확인**: dt를 절반씩 줄여 관측 차수가 이론값(Euler 1.0, CN 2.0)과 맞는지 본다(XCALibre).
- **실기 대조**: 제어기를 실제 펌웨어 바인딩과 퍼징으로 비교한다(crazyflow `cffirmware`). 파라미터는 비행 로그로 식별한다.

---

## 적용 체크리스트

**진단**
- [ ] 물리 시간 / 전체 시간 비율을 쟀다 (Amdahl 상한 계산)
- [ ] Nsight Systems로 GPU 유휴·launch 간격을 확인했다
- [ ] 커널별 레지스터·스필·occupancy를 뽑았다

**커널**
- [ ] 개체 1개 = 스레드 1개 (큰 상태면 워프 1개)
- [ ] 하위 스텝 루프를 커널 안에 넣고 상태는 레지스터에 둔다
- [ ] 연산별 텐서 커널이 아니라 메가커널이다
- [ ] 상태는 SoA, `__restrict__`
- [ ] 테이블은 이분 탐색이나 균등 격자 인덱스, 같은 축 인덱스는 공유한다
- [ ] 설정·차원은 컴파일 상수(템플릿/NVRTC 특수화)
- [ ] 레지스터 상한을 스윕했다
- [ ] FP32 기본, 큰 절대좌표는 상대좌표나 FP64
- [ ] 고정 dt, 데이터 분기는 마스크

**루프**
- [ ] 호스트 동기화 0 (`.item()`, `.tolist()`, `nonzero()`, print 없음)
- [ ] 쪼개진 커널 경로는 CUDA Graph로, 난수 시드는 장치 카운터로
- [ ] 관측·보상·종료·리셋을 커널로 융합하고 CPU 참조와 대조한다
- [ ] 초기조건 풀 + 마스크 리셋, 에피소드 위상 엇갈림
- [ ] 롤아웃 버퍼·GAE·업데이트는 GPU 상주
- [ ] 핫루프 미사용 계산 제거 + 계약 테스트

**생성**
- [ ] 상수·테이블·보상·관측은 원본에서 생성한다 (손 포팅 금지)
- [ ] NVRTC 캐시 키에 arch·옵션·정밀도를 넣었다

**측정·검증**
- [ ] warm-up 제외, 배치 앞뒤 sync, 여러 번 측정
- [ ] 단위와 "한 스텝"의 정의, 장비, 정밀도, 배치 크기를 함께 기록
- [ ] 발산 0·overflow 0을 같이 출력
- [ ] 결과 변경형 최적화는 정확도 지표로 판정
- [ ] 참조 구현과 필드별·비트 대조, negative 검사
- [ ] 결과 JSON에 git 리비전, CI 성능 게이트
