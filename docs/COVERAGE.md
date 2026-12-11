# 커버리지

- 저장소 기록: 241개
- 기법: 1039개 (씨앗 목록 66개)
- 속도 주장: 114개

## 관련도

- core: 97
- none: 31
- partial: 113

## 분야

- math-optimization: 37
- gpu-kernels: 29
- surrogate-uq: 26
- aerodynamics: 22
- cfd: 22
- drone: 22
- robotics: 22
- aircraft-design: 21
- distributed-training: 21
- gpu-programming: 21
- rl-env: 21
- compiler-dsl: 20
- black-box-optimization: 18
- ode-dae: 18
- dev-tooling: 16
- flight-dynamics: 16
- gpu-simulation: 16
- sciml-pinn: 16
- llm-inference: 15
- physics-engine: 15
- gnc-autopilot: 14
- quantization: 14
- multiphysics: 13
- optimal-control: 13
- pde: 13
- reduced-order-model: 13
- edge-deploy: 12
- fem-structures: 12
- visualization: 12
- profiling: 11
- system-identification: 11
- trajectory-optimization: 11
- llm-training: 10
- mesh: 10
- ml-framework: 10
- agent-skills: 9
- cpu-simd: 9
- rl-algorithm: 9
- rl-system: 9
- dataset: 8
- mpc: 8
- dl-optimizer: 7
- ml-compiler: 7
- propulsion-thermo: 7
- education-reference: 6
- radar-sensing: 6
- ground-station: 5
- hpc-scheduling: 5
- linear-algebra-lib: 5
- awesome-list: 4
- cad-geometry: 4
- llm-finetuning: 4
- other: 3
- symbolic-regression: 3
- battery: 2
- rocketry: 2
- data-loading: 1
- reverse-engineering: 1

## 씨앗 목록에 없는 기법 (병합 검토 대상)

| id | 이름 | 분류 | 저장소 |
|---|---|---|---|
| `aa-inplace-streaming` | 격자 볼츠만 AA 패턴 — 버퍼 하나로 충돌과 스트리밍을 제자리에서 | memory-layout | tangency-labs/fieldcraft |
| `acceptance-ratio-trust-region-autotune` | 실제/예측 감소 비율 4구간으로 근접(trust-region) 가중치를 순수 함수로 자동 조정 | convergence-control | OpenSCvx/OpenSCvx |
| `accuracy-driven-int8-quantization` | 정확도 기준 자동 튜닝 INT8 양자화(Intel Neural Compressor, QDQ) | quantization | onnx/models |
| `activation-checkpoint-cpu-offload` | 그래디언트 체크포인트 경계 활성을 CPU 로 비동기 내리고 역전파 때 올리기 | memory-saving | unslothai/unsloth |
| `activation-offload-saved-tensor-hooks` | saved_tensors_hooks 로 활성을 CPU 로 내리고 별도 스트림으로 전송 겹치기 | memory-saving | huggingface/trl |
| `active-set-species-pruning` | 몰분율이 임계(-log tolMoles) 아래인 미량종을 반복 중 계에서 제거해 행렬 축소 | problem-structure | CombustionToolbox/combustion_toolbox |
| `active-subspace-reduction` | 기울기 공분산 고유분해로 능동 부분공간을 찾아 입력 차원 축소 | model-reduction | mathLab/ATHENA |
| `acv-multifidelity-allocation` | 근사 제어변량(ACV)·MLMC·MFMC — 모델 비용·공분산으로 고/저충실도 표본 수를 예산 하 분산 최소화로 배분 | problem-structure | sandialabs/pyapprox |
| `ad-constraint-jacobians` | 다물체 구속조건 야코비안을 JAX jacfwd/jacrev 로 자동 생성 | differentiation | ImperialCollegeLondon/sharpy |
| `ad-preparation-reuse` | AD 준비물(prepare_gradient/jacobian/hessian)을 한 번 만들어 모든 평가에 재사용 | differentiation | SciML/Optimization.jl |
| `ad-prepare-cache` | DifferentiationInterface prepare_* 로 AD 준비물·작업 버퍼 1회 생성 후 재사용 | memory-layout | JuliaControl/ModelPredictiveControl.jl |
| `ad-response-sensitivity` | 응답 전체를 JAX AD 로 미분, 유한차분과 대조 검증 | differentiation | ImperialCollegeLondon/FENIAX |
| `ad-tape-codegen-compiled-lib` | CppAD 테이프를 C 소스로 생성해 -Ofast 컴파일한 동적 라이브러리로 평가 | codegen | stack-of-tasks/pinocchio |
| `adam-then-bfgs-polyalgorithm` | 결정론적 손실이면 Adam으로 거칠게 → BFGS로 마무리하는 폴리알고리즘 | algo-selection | SciML/Optimization.jl |
| `adaptive-loop-scan-saveat` | 저장점 축은 scan, 각 구간은 while_loop 거절 루프 + 보간으로 저장점에 정확히 맞춤 | jit-compilation | pnkraemer/probdiffeq |
| `adaptive-mesh-refinement` | 필요한 곳만 정밀화하는 적응 격자 | algo-selection | DLR-AMR/t8code |
| `adaptive-penalty-update` | ADMM 벌점 rho를 스펙트럼(최대·최소 고유값)/OSQP/선형 규칙으로 적응 갱신 | convergence-control | stack-of-tasks/pinocchio |
| `adaptive-proposal-scaling` | 수락률에 따라 제안 공분산 자동 조정 | convergence-control | nasa/SMCPy |
| `adaptive-step-continuation` | 갱신 크기 기반 적응 Δt·파라미터 임베딩(성공 ×1.2, 실패 ×0.5), Newton 감쇠 1.0에서 ×1.2 성장 | warm-start-continuation | WIAS-PDELib/VoronoiFVM.jl |
| `adaptive-tempering-ess-bisection` | ESS 목표로 다음 템퍼링 지수를 이분법 선택 | convergence-control | nasa/SMCPy |
| `additive-codebook-quantization` | 가중치 묶음(in_group 8)을 M개 코드북 항목의 합으로 표현하고 코드는 빔서치로(가중치 MSE 또는 XᵀX 가중 활성 MSE) 최적화 | quantization | Vahe1994/AQLM |
| `adjoint-gradient` | 이산 adjoint 로 형상·운용 변수 기울기, 복소 단계 결과와 대조 | differentiation | OpenVSP/OpenVSP |
| `agent-rules-file` | 사용자 교정을 rust/RULES.md 에 한 문장 규칙으로 쌓아 모든 에이전트 프롬프트에 포함, 정체(stall) 감지 시 멈추고 사용자에게 질문 | verification | erkamyaman/rust-anything |
| `agglomerated-multipole-interaction` | 격자 응집 계층을 내려가며 충분히 먼 루프는 거친 레벨 하나로 영향 계산(AGMP) | problem-structure | OpenVSP/OpenVSP |
| `algo-selection-optimize-vs-rootfind` | 정방계면 fsolve, 아니면 SLSQP 로 임무 풀이 선택 | algo-selection | leadsgroup/RCAIDE_LEADS |
| `algo-variant-per-size` | 메시지 크기·토폴로지별로 all-pair 패킷 / NVLS / rsag 파이프라인 / zero-copy 변형 커널을 따로 둠 | algo-selection | microsoft/mscclpp |
| `all-to-all-megabatch-unshard` | 샤딩된 행렬 묶음을 all-to-all 한 번으로 '모으기+분배' 하고 랭크마다 다른 행렬 전체를 계산 | communication-overlap | microsoft/dion |
| `allocation-count-diagnostics` | 조립 루프를 @allocations 로 감싸 할당 수를 매번 측정·경고(희소 패턴 성장 중·병렬 고정비는 제외) | diagnose | WIAS-PDELib/VoronoiFVM.jl |
| `alm-penalty-tolerance-schedule` | 증강 라그랑지안/페널티 외부 루프 — 페널티 ×5 증가, 내부 허용오차 ε←max(ε, βε) 점진 강화 | convergence-control | alphaville/optimization-engine |
| `alpha-beta-cost-model-select` | 프로토콜 후보마다 성능 함수(지연+크기/대역폭)를 추정해 크기 구간별로 최적 프로토콜 선택 | algo-selection | NVIDIA/nccl, openucx/ucx |
| `amortize-model-selection` | 모델 선택(교차검증 격자)은 끄거나 k 세대마다만 | hyperparameter-optimization | the-dual-space/pysamoo |
| `amortized-preconditioner-refresh` | 비싼 전처리(행렬 역근·고유분해)를 N 스텝마다만 갱신, 시작 전엔 grafting 방법으로 | optimizer-design | facebookresearch/optimizers |
| `amp-dtype-per-device` | CUDA는 fp16+GradScaler, CPU는 bf16(스케일러 없음), MPS는 끔 | precision | PINNeAPPle-Labs/PINNeAPPle |
| `amp-gradscaler-optional` | 선택적 AMP(autocast+GradScaler), 스케일러 상태로 클리핑 전 unscale | precision | meco-group/campd |
| `analytic-gradient-for-scipy` | SSE 목적함수의 해석 기울기를 scipy minimize 에 제공 | gradient-based | nasa/SROMPy |
| `analytic-gradient-vectorized` | 불확실성 기울기를 해석식 + einsum 으로 질의점 일괄 계산 | vectorization | DLR-RM/CAPOF |
| `analytic-initial-guess` | 진공(무항력) 해석해로 초기값 → LM 소수 반복 | warm-start-continuation | YudoTLE/openballistics |
| `analytic-jacobian-for-stiff-solver` | 모터·부하가 해석적 야코비안을 제공하면 자동으로 암시적(LSODA/Radau/BDF) 솔버에 전달 | differentiation | upb-lea/gym-electric-motor |
| `analytic-search-space-pruning` | GEMM 타일 탐색 공간을 레지스터 용량(최대 출력 타일)·공유메모리(최대 K 타일·단계)·산술강도 대비 ridge point(워프 수)로 잘라 측정 후보를 줄임 | autotuning | openxla/xla |
| `analytic-sm-qp-count` | 통신 커널이 쓸 SM 수·QP 수를 토폴로지와 통신량으로 해석적으로 계산(자동 튜닝 제거) | autotuning | deepseek-ai/DeepEP |
| `analytic-sparse-partials` | 컴포넌트마다 해석적 편미분 + 희소 패턴(rows/cols) 선언 | differentiation | mdolab/openconcept |
| `analytical-first-denoise-step` | 가장 시끄러운 첫 스텝은 망 평가 없이 스케줄러 공식으로(eps≈x_T) | model-reduction | meco-group/campd |
| `analytical-rbd-derivatives` | 동역학 알고리즘의 해석적 미분(RNEA/ABA/접촉 동역학 미분, 2차 미분) | differentiation | stack-of-tasks/pinocchio |
| `anderson-acceleration` | 고정점 반복(ADMM)에 Anderson 가속 + 악화 시 이력 리셋 안전장치 | convergence-control | stack-of-tasks/pinocchio |
| `anti-cheat-port-checks` | 기록값 하드코딩·원본 실행·다른 프로그램 실행·기록 파일 읽기·테스트/assert 감소·unwrap/panic·과대 줄 수를 gate 에서 거부 | verification | erkamyaman/rust-anything |
| `aosoa-batch32` | 제약 32개를 한 배치 구조체에 [32] 배열로 넣고 128/256바이트 정렬 — 레인 i가 원소 i | memory-layout | NVIDIA-Omniverse/PhysX |
| `aot-export-structural-hash-cache` | 기호 AST 구조 해시를 키로 jax.export 직렬화 산출물을 디스크 캐시 | jit-compilation | OpenSCvx/OpenSCvx |
| `approximate-jacobian-preconditioner` | 근사(저차) 야코비안 dRdWTPC 로 ASM+ILU(k) 전처리, GMRES | linear-algebra | mdolab/dafoam |
| `approximate-minimum-degree-ordering` | 블록 그래프에 블록 크기 가중 근사 최소 차수(AMD) 소거 순서, 몫 그래프로 fill 을 명시적으로 만들지 않음 | linear-algebra | meco-group/fatrop |
| `arc-length-continuation` | 원통형/지라섹 호장 연속법 + 판별식 음수 시 호장 반감 | warm-start-continuation | ONSAS/ONSAS |
| `arena-allocator-no-malloc-hotpath` | 단일 arena를 head(비영구)·temporary(범위)·tail(영구) 세 구역으로 — 런타임 malloc 없음 | memory-layout | Simple-Robotics/aligator, tensorflow/tflite-micro |
| `async-activity-buffer-tracing` | CUPTI 활동 레코드를 고정 크기 비동기 버퍼로 받아 계측 오버헤드 최소화 | diagnose | pytorch/kineto |
| `async-batched-collector` | 환경 워커가 독립 진행하고 추론 서버가 준비된 요청을 min/max/timeout 으로 배치 | async-pipelining | pytorch/rl |
| `async-checkpoint-writer` | 최고 모델 체크포인트를 크기 1 큐 데몬 스레드로 비동기 저장 | data-pipeline | TensorAeroSpace/TensorAeroSpace |
| `async-dispatch-no-sync` | 비동기 디스패치로 파이썬 오버헤드 숨기기, 측정은 block_until_ready | launch-sync | jax-ml/jax |
| `async-distributed-evaluation` | 평가 분산 백엔드(multiprocessing/joblib/dask/ray), 비동기형은 끝나는 대로 처리 | cpu-parallel | gfo-project/Gradient-Free-Optimizers |
| `async-output-copy-stream` | 출력 GPU→CPU 복사를 별도 스트림·고정 메모리 non_blocking 으로, 이벤트로 준비 확인 | launch-sync | vllm-project/vllm |
| `async-parallel-trial-workers` | dask 워커에 시행을 비동기 제출, 첫 완료 시 다음 제안 | cpu-parallel | automl/SMAC3 |
| `async-partial-batch-recv` | num_envs 중 먼저 끝난 batch_size 개만 모아 반환(비동기 배치) | env-vectorization | sail-sg/envpool |
| `async-prefetch-overlap` | 리플레이 버퍼 다음 배치를 스레드 풀로 미리 샘플(+pin_memory) | data-pipeline | JustVugg/colibri, pytorch/rl |
| `async-retry-exponential-backoff` | 재시도 가능한 오류만 지수 백오프로 재시도 | data-pipeline | llnl/hubcast |
| `async-rollout-off-policy` | 롤아웃 생성을 별도 프로세스·큐로 학습과 동시에 돌리고 정책 버전을 기록 | async-pipelining | huggingface/trl |
| `async-subprocess-vecenv-shared-memory` | 하위 프로세스 벡터 환경, 관측은 공유 메모리에 직접 쓰고 파이프로는 스칼라(보상·비용·종료)만 | env-vectorization | PKU-Alignment/safety-gymnasium, learnsyslab/safe-control-gym, pytorch/rl |
| `atomic-order-nondeterminism-budget` | GPU atomicAdd 순서 차이는 ~1e-15 로 허용, 비트 일치는 별도 빌드 옵션 | verification | radarsimx/radarsimpy |
| `atomic-ring-slot-reservation` | 공유 링 버퍼 슬롯을 atomicAdd 한 번으로 연속 예약, 마지막 슬롯 가용만 확인 | memory-layout | NVIDIA/nvshmem |
| `auto-reset-in-worker` | 종료된 환경은 다음 send 때 워커 안에서 자동 리셋 | training-loop | sail-sg/envpool |
| `auto-stiffness-switching` | 고유값 추정으로 강성 감지해 양해↔음해 솔버 자동 전환(연속 횟수 히스테리시스) | algo-selection | SciML/OrdinaryDiffEq.jl |
| `autodiff-objective-gradient` | 추정기 분산을 torch autograd 로 미분해 SLSQP 에 jac 제공 | differentiation | nasa/MXMCPy |
| `autotune-config-sweep` | 타일 상수 격자 탐색 자동 튜닝(유효 조건 사전 필터) | autotuning | NVIDIA/cutlass, siboehm/SGEMM_CUDA, triton-lang/triton |
| `autotune-runtime-feedback` | 자동 튜닝 후보 생성기에 직전 후보의 실측 시간·레지스터·스필을 되먹임 | codegen | PyFR/PyFR |
| `backfill-scheduling` | 높은 우선순위 작업의 예약 시작을 늦추지 않는 범위에서 짧은 작업을 빈칸에 채우기 | scheduling-batching | SchedMD/slurm |
| `background-lz4-stream-compression` | 수집 스레드가 고정 프레임 단위로 LZ4 스트림 압축해 전송(호출 스레드와 분리) | data-pipeline | wolfpld/tracy |
| `bagged-ensemble-validation` | 부트스트랩 SINDy 앙상블(20개) + 검증 데이터 MSE 로 발산 멤버 제외, 평균/중앙값/무작위 계수 선택 | verification | nzolman/SINDy-RL_3DAirfoil, nzolman/sindy-rl |
| `bagging-ensemble-sparse-regression` | 데이터 배깅·라이브러리 앙상블로 희소 모델 강건화 | verification | dynamicslab/pysindy |
| `bagging-warm-start-parallel` | BOP-DMD 부트스트랩 시도를 초기 해로 warm start, Dask 로 병렬 | warm-start-continuation | PyDMD/PyDMD |
| `barrier-parallel-postupdate` | PostUpdate 시스템별 상주 스레드 + 시작/종료 배리어 | cpu-parallel | gazebosim/gz-sim |
| `batch-fitness-evaluator` | 알고리즘과 분리된 배치 적합도 평가기(bfe) — 결정벡터 묶음을 한 번에 프로세스 풀로 | cpu-parallel | esa/pygmo2 |
| `batch-seqlen-schedule` | 배치 크기·최대 시퀀스 길이·어텐션 창을 학습 진행에 따라 키우는 스케줄 | training-loop | KellerJordan/modded-nanogpt |
| `batch-size-kernel-switch` | 배치가 작으면 압축 가중치에서 바로 matvec, 크면(학습·프리필) 한 번 역양자화 후 cuBLAS matmul 로 런타임 자동 전환 | algo-selection | Vahe1994/AQLM |
| `batch-with-per-slice-fallback` | 일괄 연산 먼저, 실패하면 조각별로 재시도해 불가능 조각만 표시 | divergence | the-dual-space/pysurrogate |
| `batched-cfg-doubling` | 분류기 없는 안내(CFG)의 조건·무조건 두 번 평가를 배치 두 배 한 번으로 | vectorization | meco-group/campd |
| `batched-element-matrices-einsum` | 요소별 국소 강성·변환을 루프 대신 (요소, 12, 12) 배치 einsum으로 | vectorization | LSDOlab/aframe |
| `batched-frequency-linear-solve` | 주파수 축 전체를 einsum 교차스펙트럼 + 배치 np.linalg.solve 한 번 | vectorization | sandialabs/sdynpy |
| `batched-hyperparameter-population-eval` | 하이퍼파라미터 후보 J개를 쌓아 한 번의 일괄 Cholesky/GLS 로 평가 | vectorization | the-dual-space/pysurrogate |
| `batched-lbfgs-free-constants` | 후보 식의 자유 상수를 torch L-BFGS 소수 스텝·초저 허용오차로 맞춤 | gradient-based | WassimTenachi/PhySO |
| `batched-paged-ingestion` | 페이지 토큰 단위 배치 수집 + 배치 내 중복 제거 후 일괄 쓰기 | data-pipeline | DLR-SC/VESA2 |
| `batched-small-system-team-per-cluster` | 지역 소형 선형계 수천 개를 팀(블록) 하나당 하나로 배치 풀이 | kernel-structure | precice/precice |
| `batched-stateless-evaluate` | 인스턴스 상태 변경 없는 배치 평가 경로(fast_evaluate)로 객체 갱신 오버헤드 제거 | vectorization | CoolProp/CoolProp |
| `batched-sweep-single-call` | 격자 전체 조건을 한 배열로 쌓아 해석 한 번에 평가 | vectorization | leadsgroup/RCAIDE_LEADS |
| `bcl-tolerance-schedule` | 증강 라그랑지안 외부 루프의 BCL식 허용오차·벌점 스케줄 | convergence-control | Simple-Robotics/aligator |
| `beat-baseline-perf-test` | 성능 회귀 테스트 = 감싼 기준 알고리즘보다 큰 여유로 더 좋아야 통과 | verification | the-dual-space/pysamoo |
| `benchmark-gated-fusion` | 융합 후보를 실제로 컴파일·측정해 빨라질 때만 융합(템플릿 에필로그 포함) | autotuning | pytorch/pytorch |
| `bf16-autocast-inference` | CUDA 에서만 bf16 autocast 추론, CPU 는 명시적 무효 | low-precision-training | NVIDIA/physicsnemo-cfd |
| `bf16-autocast-no-scaler` | bf16 autocast (지수 범위가 FP32와 같아 grad scaler 불필요), fp16 거부 | low-precision-training | llnl/professor |
| `bf16-matmul` | A100 이후 GPU 에서 Dense 층 bfloat16 | low-precision-training | jax-ml/jax |
| `bf16-obs-storage` | 관측을 bf16 으로 저장(상위 16비트 절단), AVX2 로 8개씩 변환 | precision | PufferAI/PufferLib |
| `bfd-sequence-packing` | Best-Fit Decreasing 빈 패킹으로 여러 시퀀스를 한 행에(넘치면 분할) | data-pipeline | huggingface/trl |
| `binary-format-io` | 필드를 이진(tobytes)으로 쓰기, 압축 선택 | data-pipeline | gerlero/foamlib |
| `binned-memory-pool` | 크기를 지수+상위 비트(가수) 빈으로 나눠 해제 블록을 재사용하는 장치 메모리 풀 | memory-layout | inducer/pyopencl |
| `biobjective-sorted-sweep` | 2목적은 사전식 정렬 후 두 번째 목적 최소값 스윕으로 전선 배정 | problem-structure | the-dual-space/pymoo |
| `bit-accurate-python-golden-model` | RTL 고정소수점 연산을 파이썬 정수로 그대로 흉내 낸 비트 정확 참조 모델로 공동 시뮬레이션 | verification | NawfalMotii79/PLFM_RADAR |
| `block-size-specialized-kernels` | 블록 크기(1~6,8)마다 완전 언롤한 BCSR 분해·곱 커널을 따로 둠 | registers-occupancy | smdogroup/tacs |
| `block-thread-split` | 패널을 블록으로 나눠 블록당 std::thread, join 후 부분합 | cpu-parallel | techwinder/flow5 |
| `block-triangular-decomposition` | Dulmage-Mendelsohn·블록 삼각화로 방정식계를 강연결 성분으로 나눠 작은 블록부터 순차 풀이 | problem-structure | Pyomo/pyomo |
| `block-tridiag-iterative-refinement` | condensed 블록 삼중대각 해에 잔차 기반 반복 정제 | linear-algebra | Simple-Robotics/aligator |
| `blocked-preconditioner-max-dim` | 큰 파라미터를 max_preconditioner_dim 블록으로 쪼개고 작은 차원은 병합(merge_small_dims) | optimizer-design | facebookresearch/optimizers |
| `blockwise-8bit-optimizer-state` | Adam 1·2차 모멘트를 블록별 동적 분위수 8비트로 저장하고 커널 안에서 풀고 다시 양자화 | memory-saving | bitsandbytes-foundation/bitsandbytes |
| `bootstrap-uncertainty-ranges` | 부트스트랩으로 고유값·부분공간 거리 신뢰 구간 | verification | mathLab/ATHENA |
| `bounded-search-budget` | 한 주기 검사 작업 수·시간 상한(bf_max_job_test=500, bf_max_time) | convergence-control | SchedMD/slurm |
| `bucketed-grad-reduce-overlap` | 파라미터·기울기를 연속 버퍼로 두고 버킷 단위로 기울기가 준비되는 즉시 async reduce-scatter/all-reduce 발행(_coalescing_manager) | communication-overlap | NVIDIA/Megatron-LM |
| `buffer-donation` | donate_argnums 로 입력 버퍼를 출력에 재사용 | memory-saving | jax-ml/jax |
| `build-mode-optimization-flags` | 빌드 모드별 최적화 플래그(standard -O1, release -O3, release_native -O3 -march=native) | codegen | meco-group/impact |
| `bus-bandwidth-metric` | 집합 통신 시간을 연산별 계수 2(n-1)/n 등으로 보정한 버스 대역폭으로 보고해 하드웨어 상한과 직접 비교 | measurement | NVIDIA/nccl-tests |
| `cache-aware-scheduling` | 대기열을 캐시 접두사 일치 길이 순(LPM)·DFS 가중치로 정렬해 캐시 적중을 최대화 | scheduling-batching | sgl-project/sglang |
| `cache-hint-loads` | 무작위 코드북 조회는 ld.cg(L1 우회, L2 캐시)로 — 재사용 없는 스트리밍이 L1 을 오염시키지 않게(주석상 2배 이상) | memory-layout | NVIDIA-Omniverse/PhysX, Vahe1994/AQLM |
| `cache-hint-loads-stores` | 다시 안 읽을 데이터는 __ldcs/__stcs(streaming), L2에만 둘 데이터는 __stcg로 캐시 오염 방지 | memory-layout | karpathy/llm.c |
| `cache-key-quantization` | 캐시 키(허용오차)를 10의 거듭제곱으로 내림해 콜드 셋업 방지 | jit-compilation | LuoXueling/MechFoundry |
| `cache-rho-at-insertion` | rho=1/s·y 를 쌍 삽입 시 한 번 계산해 순환 버퍼에 저장 | memory-layout | PatWie/CppNumericalSolvers |
| `cache-size-tile-selection` | 실행 시 읽은 L2 캐시 크기로 GEMM 타일 M/N/K 결정, K는 균등 분할 | cache-blocking | Tencent/ncnn |
| `cached-sparse-total-jacobian` | 점 집합별 희소 Jacobian(JT)을 캐시하고 설계변수 바뀔 때만 무효화, 여러 목적의 역전파를 행렬곱 한 번에 | differentiation | mdolab/pygeo |
| `calibrated-auto-offload` | 원소당·FLOP당 CPU 비용 상수를 보정·디스크 저장하고 크기 임계로 CPU/GPU 자동 배치 | scheduling-batching | runmat-org/runmat |
| `calibration-absmax-hooks` | forward hook 으로 모든 Linear 입력의 채널별 max\|X\| 를 보정 데이터 512개에 걸쳐 누적 | diagnose | mit-han-lab/smoothquant |
| `candidate-subsampling-acquisition` | SMBO 획득함수는 전체 격자 대신 표본 후보(기본 random 1,000,000, max_sample_size)에서만 최대화 | surrogate-optimization | gfo-project/Gradient-Free-Optimizers |
| `casadi-jit-helper-functions` | CasADi 도우미 함수 JIT(-O3, ccache gcc) | jit-compilation | jgillis/fatrop_demo |
| `case-sharded-eval` | 평가 케이스를 (rank, world_size) 로 나눠 실행 후 결과 dict 병합 | parallelism-data | NVIDIA/physicsnemo-cfd |
| `causal-time-weighting` | 앞선 시간 구간 누적 잔차로 뒷구간 가중 exp(-ε ΣL_j) (인과 학습) | training-loop | PINNeAPPle-Labs/PINNeAPPle |
| `changed-only-sync` | 물리 엔진이 보고한 변경 링크만 ECM 에 반영(없으면 전수 비교) | data-pipeline | gazebosim/gz-sim |
| `channels-last-cudnn-benchmark` | channels_last 메모리 형식 + cudnn.benchmark (환경변수로 켜는 실험 토글) | memory-layout | llnl/professor |
| `cheap-feasibility-precheck` | 비싼 해석 전에 기하 제약 검사로 무효 설계 배제, 속도 줄여 재시도 | lazy-auxiliary-compute | jxjo/Xoptfoil2 |
| `cheap-model-budget-matching` | 예산에 맞춰 대리모델 종류 선택(작은 예산=RBF, 비싼 평가=Kriging) | algo-selection | gfo-project/Gradient-Free-Optimizers, the-dual-space/pysamoo |
| `check-out-of-bound-debug` | 디버그 모드에서 컴파일러가 모든 전역 인덱스에 범위 검사 삽입 | verification | taichi-dev/taichi |
| `checkpoint-restart-optimizer` | 매 배치 평가 결과 pickle 저장 → 이전 결과로 재시작 | data-pipeline | jbussemaker/SBArchOpt |
| `cholesky-gls-likelihood` | 상관행렬 촐레스키 한 번 + 삼각 풀이·경제형 QR 로 축약 우도 계산, 조건수 검사 | problem-structure | SMTorg/smt |
| `chunked-aosoa-autovec` | 고정 폭(8) 청크 배열(AoSoA) + 패딩으로 컴파일러 자동 벡터화 유도 | simd-intrinsics | PsuAeroacoustics/OpenCOPTER |
| `chunked-assembly` | 메모리 상한을 두고 셀을 묶음 단위로 조립 | memory-layout | precise-simulation/featool-multiphysics |
| `chunked-broadcast-geometry-queries` | 점×면 브로드캐스트 계산을 메모리 상한(약 5e5 원소) 크기 덩어리로 나눠 처리 | memory-layout | LSDOlab/lsdo_geo |
| `chunked-cosim-steps` | 외부 시뮬과의 왕복을 K 스텝 묶음으로 줄여 IPC 비용 분할 상환 | training-loop | LeonardoAVONI/WingLoop |
| `chunked-lm-head-logprob` | 은닉→어휘 투영을 어휘 타일별로 하며 온라인 logsumexp 통계만 누적(전체 로짓 미생성) | kernel-fusion | huggingface/trl |
| `chunked-prefill-token-budget` | 스텝마다 토큰 예산을 정하고 긴 프리필을 잘라 디코드와 한 배치에 섞음 | scheduling-batching | vllm-project/vllm |
| `chunked-vocab-logsumexp` | 큰 어휘 교차 엔트로피를 어휘 청크별 logsumexp 후 재축약 | kernel-fusion | unslothai/unsloth |
| `coarse-probe-then-dense` | 거친 각도 격자 탐침 후 점유 셀만 조밀 광선 | algo-selection | radarsimx/radarsimpy |
| `coarse-solve-then-refine-restart` | 거친 메시 1차 풀이 → 장(field) 매핑 → 세분화 → 재스냅 후 2차 풀이 | warm-start-continuation | airshaper/adaptive-mesh-refinement |
| `collective-combine-threshold` | all-gather/reduce-scatter/all-reduce 결합 임계 바이트 조정 | communication-overlap | jax-ml/jax |
| `collective-pipeliner-next-iter` | 층 반복 while 루프에서 집합통신을 다음 반복으로 밀어 다음 층 계산 전체와 겹침(루프 peeling) | communication-overlap | openxla/xla |
| `colored-partition-parallel-assembly` | 격자 파티션을 색칠해 같은 색 파티션끼리만 Threads.@threads 로 동시 조립(쓰기 경쟁 없음) | cpu-parallel | WIAS-PDELib/VoronoiFVM.jl |
| `comm-comp-overlap-ratio` | 통신 커널 시간 중 계산과 겹친 비율을 누적 상태 스윕으로 계산 | diagnose | facebookresearch/HolisticTraceAnalysis |
| `comm-compute-reorder` | 컴파일러 스케줄러가 집합통신을 앞당기고 wait 를 늦춰 독립 계산과 겹침(최대 메모리 증가 시 중단) | communication-overlap | pytorch/pytorch |
| `commit-pinned-bench-options` | 커밋 타임스탬프별로 옵션을 바꿔 과거 릴리스와 같은 장면을 재현하는 벤치 | measurement | Genesis-Embodied-AI/Genesis |
| `common-subexpression-elimination-model` | YAML 인라인 모델 식을 casadi.cse 로 공통 부분식 제거 | codegen | meco-group/impact |
| `compensated-state-accumulation` | 시간 적분 상태 갱신을 TwoSum 보상 합(하이·로 레지스터)으로 | precision | PyFR/PyFR |
| `compile-ocp-once-to-function` | OCP 를 to_function 으로 한 번 함수화해 매 주기 set_value+solve 재구성 비용 제거 | jit-compilation | meco-group/CCTA-impact-2026 |
| `compile-step-not-loop` | 적분 한 스텝만 torch.compile(dynamic=False), 지평선 루프는 파이썬에 두어 커리큘럼에도 재컴파일 없음 | jit-compilation | clementdumeril/WingJEPA |
| `compile-time-constant-precompute` | jax.ensure_compile_time_eval로 연산자 상수(고유값·역행렬)를 추적 밖에서 한 번만 계산 | jit-compilation | dynamicslab/hydrogym |
| `compiled-hotspot-with-python-fallback` | 핫 함수는 Cython(C++) 판과 순수 파이썬 판을 같은 이름표로 등록, 자동 선택 | codegen | the-dual-space/pymoo |
| `compiled-objective-reactant` | 목적함수·도함수를 Reactant(XLA)로 추적 컴파일하고 서명별 thunk 캐시 | jit-compilation | SciML/Optimization.jl |
| `complex-step-derivative` | 복소수 스텝 미분 | differentiation | ONSAS/ONSAS, turbo-sim/turboflow |
| `complex-step-derivative-check` | 복소 스텝 빌드(TacsScalar=complex)로 기계 정밀도 미분 검증 | verification | mdolab/pygeo, smdogroup/tacs |
| `complexity-continuation-schedule` | 메시 복잡도를 단계별로 고정→점진 전이(2배)하는 연속법 일정 | warm-start-continuation | nasa/pyrefine |
| `const-jacobian-entry-folding` | (t, y, ẏ, 입력)과 무관함이 증명된 야코비안 원소는 컴파일 때 상수로 접어 매 평가에서 제외 | differentiation | pybamm-team/PyBaMM |
| `constant-kkt-prefactor` | KKT 행렬이 설계변수와 무관하면 설정 시 한 번 역행렬, 이후 matvec 한 번으로 내부 문제 풀이(뉴턴 0회) | problem-structure | LSDOlab/lsdo_geo |
| `constant-liar-batch` | Constant Liar 로 비동기 병렬 제안 | gradient-free | bayesian-optimization/BayesianOptimization |
| `contact-reduction-binning` | 메시 접촉을 법선 bin×공간 극단·bin별 최대 깊이·복셀별 최대 깊이 슬롯으로 대표 부분집합만 유지 | memory-layout | newton-physics/newton |
| `content-hash-build-cache` | 입력 콘텐츠 해시(+타입·속성)로 빌드 키를 만들어 산출물이 완전하면 재빌드 생략 | data-pipeline | DroneDB/DroneDB |
| `continuous-batching` | 스텝 단위 연속 배칭 | scheduling-batching | NVIDIA/TensorRT-LLM, sgl-project/sglang, vllm-project/vllm |
| `conv-algorithm-variants` | 같은 층에 여러 구현(6중 루프, im2col+GEMM nn/nt/tn/tt, 채널 블록 직접, 간접 GEMM, Winograd F(2,2,3,3))을 두고 versions로 선택 | algo-selection | onera/acetone |
| `conv1d-discounted-return` | GAE/TD(λ) 를 궤적 분할·패딩 후 (γλ)^k 필터 conv1d 한 번으로 벡터화 | vectorization | pytorch/rl |
| `converged-quantity-triggered-refinement` | 관심 출력(CD·CL 등)이 직전 2단계 대비 상대 1 % 안에 들면 다음 해상도로(최대 단계 수 상한) | convergence-control | nasa/pyrefine |
| `convert-once-columnar-cache` | 원본(CSV·엑셀 등)을 한 번 Parquet 로 변환, 있으면 건너뜀, 압축은 lz4(속도)/zstd(크기) 선택 | data-pipeline | ImperialCollegeLondon/PyProBE |
| `coop-lanes-obs-write` | 시뮬은 lane 0 이 하고 관측 쓰기는 env 당 8 lane 이 나눠 coalesced 기록 | memory-layout | PufferAI/PufferLib |
| `cooperative-time-slicing` | 핫루프에서 10 ms 마다 이벤트 루프에 양보 | cpu-parallel | radarsimx/radarsimapp |
| `coordinate-descent-autotune` | 휴리스틱 최선 설정에서 출발해 블록 크기·워프·단계를 한 축씩 이웃값으로 바꿔 0.1% 이상 빨라질 때만 이동 | autotuning | pytorch/pytorch |
| `copy-volume-sampling` | memcpy 복사 바이트를 샘플링해 줄별 복사량(MB/s)으로 숨은 데이터 복사 노출 | diagnose | plasma-umass/scalene |
| `cost-aware-adaptive-refinement` | 희소격자 적응 세분 우선순위 = 잉여(surplus)/점당 비용 | surrogate-optimization | sandialabs/pyapprox |
| `cost-model-priority-fusion` | 생산자를 모든 소비자에 융합했을 때 절약되는 예상 실행시간(unfused-fused)을 우선순위로 탐욕 융합, 이웃 우선순위 동적 갱신 | kernel-fusion | openxla/xla |
| `counter-based-rng` | 카운터 기반 Philox/Threefry 난수(키+카운터, 상태 저장 없음) | training-loop | inducer/pyopencl |
| `cpu-budget-async-case-runner` | asyncio Condition 으로 CPU 예산 안에서 케이스 동시 실행 | scheduling-batching | gerlero/foamlib |
| `cpu-gpu-correlation-linking` | CPU 런치와 GPU 실행을 correlation id·외부 correlation으로 이어 연산자별 GPU 시간 귀속 | diagnose | pytorch/kineto |
| `cpu-offload-optimizer` | FP32 마스터·Adam 상태를 핀 CPU 메모리(또는 NVMe)에 두고 CPU Adam으로 갱신, BF16 사본만 GPU로 복사 | memory-saving | deepspeedai/DeepSpeed |
| `crossing-cost-split` | bench 가 함수별로 원본 ns, 이식본 단독(port_ns), 경계 횡단(crossing_ns)을 나눠 '느린 이식 vs 비싼 횡단'을 구분하고 판정(ship/keep/speed up/port bigger) | measurement | erkamyaman/rust-anything |
| `csr-row-kernels` | 희소행렬 CSC→CSR 전환 + 행(셀) 기준 커널 | memory-layout | mberto79/XCALibre.jl |
| `cuda-device-rust-nvptx-link` | 실험적 cuda-device: no_std Rust 장치 함수를 rustc --target=nvptx64-nvidia-cuda 로 PTX→ptxas cubin, nvcc 커널 래퍼와 --device-link 로 cubin 생성(런치 파라미터는 앱이 유지) | codegen | EL4CTEO/fast-anything |
| `custom-allreduce-p2p` | NVLink P2P IPC 버퍼로 작은 메시지는 1단(one-shot), 큰 메시지는 2단(reduce-scatter+all-gather) all-reduce | multi-device | vllm-project/vllm |
| `custom-kernel-dsl` | Pallas 로 블록 단위 사용자 커널(+비용 추정) | kernel-fusion | jax-ml/jax |
| `cyclic-half-sweep-gpu` | GPU 에서 대칭 절반 쌍을 순환 오프셋으로 스레드 균등 분배 + 공유메모리 교환 | kernel-structure | trixi-framework/Trixi.jl |
| `cython-unchecked-indexing` | Cython 경계검사·음수인덱스·0나눗셈 검사 끄기 + C++ vector | codegen | the-dual-space/pymoo |
| `dataset-checksum-verify` | 데이터셋 내려받기 후 md5/sha256 체크섬으로 입력 동일성 검증 | verification | mlcommons/training |
| `daveml-to-code` | DAVE-ML 공력 데이터·식을 파이썬 모듈로 변환(표는 ndsplines 보간) | codegen | nasa/simupy-flight |
| `ddp-no-sync-grad-accumulation` | 기울기 누적 중간 스텝은 DDP no_sync 로 all-reduce 생략 | parallelism-data | llnl/professor |
| `decimated-rendering` | 렌더링은 물리보다 낮은 주기로만 | training-loop | tayalmanan28/MuJoCo-Tutorial |
| `decision-variable-scaling` | 파라미터를 초기값 크기로 나눈 무차원 공간에서 최적화(diff_step·경계도 같은 공간) | problem-structure | alphabench/aeroid, leadsgroup/RCAIDE_LEADS, turbo-sim/turboflow |
| `declared-sparse-partials` | 희소 편미분 패턴(rows/cols) 사전 선언 + 중복 인덱스 제거 | problem-structure | mdolab/OpenAeroStruct |
| `decoupled-render-threads` | 솔버·렌더·지표를 별도 스레드로, 공유메모리 제로카피 버퍼 | async-pipelining | arriemeijer-creator/AeroJAX |
| `decoupled-weight-decay-matrix-optimizer` | 직교화 옵티마이저에도 decoupled weight decay(대규모 학습 안정성) | optimizer-design | MoonshotAI/Moonlight |
| `defect-and-change-tolerance` | 잔차·해 변화 두 기준 동시 종료 판정 | convergence-control | precise-simulation/featool-multiphysics |
| `deferred-epilogue-overlap` | 통신을 먼저 발행하고 결과가 필요한 지점에서 wait 할 때 에필로그(복사·감산)를 실행 | communication-overlap | deepseek-ai/DeepEP |
| `deferred-register-shuffle` | 의존 스톨 생기는 레지스터 재배치를 다른 메모리 요청 발행 뒤로 미뤄 지연 숨김 | registers-occupancy | NVIDIA/nccl |
| `delegate-to-native-library` | 비지배 정렬·하이퍼볼륨을 C 라이브러리(moocore)에 위임, 한도 밖만 자체 구현 | algo-selection | the-dual-space/pymoo |
| `demote-loop-unique-atomics` | 루프 인덱스로 유일하게 접근되는 주소의 원자 연산을 load-add-store로 강등 | kernel-structure | taichi-dev/taichi |
| `dense-lu-cusolver` | 조밀 영향행렬 LU 를 cuSOLVER getrf/getrs 로(작업버퍼 1회 할당) | linear-algebra | samayala22/tinyvlm |
| `dense-output-root-search` | 재적분 없이 조밀 출력 보간 위에서 1차원 최소화(Brent) | algo-selection | YudoTLE/openballistics |
| `dependency-slimming-load-time` | 재수출 의존성 정리로 로드 시간 절반 | jit-compilation | SciML/DifferentialEquations.jl |
| `dequant-scratch-buffer-reuse` | 4비트 가중치 역양자화를 장치별 전역 버퍼 하나에 덮어쓰기 | memory-saving | unslothai/unsloth |
| `derivative-check-utility` | 사용자 기울기·Hessian 을 유한차분과 대조하는 유틸 | verification | PatWie/CppNumericalSolvers |
| `design-variable-scaling` | 변수·제약·목적 스케일링으로 조건수 개선 | convergence-control | mdolab/pyoptsparse |
| `deterministic-atomics-scatter-sort` | 부동소수 원자 누적은 scatter-sort-reduce로, 카운터 할당 원자는 기록→정렬→scan→실행 2패스로 바꿔 실행마다 비트 동일 | verification | NVIDIA/warp |
| `deterministic-per-particle-rng` | 병렬 영역에서 입자별 결정론적 난수 생성기(기본 시드 파생) | verification | jxjo/Xoptfoil2 |
| `deterministic-reduction` | 전역 합을 블록 1개로만 수행해 원자연산 순서 비결정성 제거(기울기 노름) | verification | karpathy/llm.c |
| `deterministic-tree-reduce` | atomicAdd 대신 공유메모리 블록 트리 축소 + 2단 reduce 로 비트 결정적 합 | verification | PufferAI/PufferLib |
| `deviation-storage-fp32` | 값을 기준값과의 편차로 저장해 FP32 유효숫자 보존(f_q − w_q, T − T0) | precision | tangency-labs/fieldcraft |
| `device-auto-fallback` | CUDA 모듈 하나로 GPU 있으면 GPU, 없거나 구형이면 OpenMP CPU | multi-device | radarsimx/radarsimpy |
| `device-choice-benchmark` | CPU 8코어 대 GPU(A40/A5000) 스텝 시간을 재 전체 런 시간을 환산해 장치 선택 | diagnose | clementdumeril/WingJEPA |
| `device-counter-rng` | 이름별 결정적 시드(sha256) + 장치 틱 카운터로 그래프 안전 난수 | verification | breuerpeter/nexus |
| `device-loop-krylov` | 오른쪽 전처리 GMRES 의 Arnoldi 를 lax.fori_loop, 재시작을 lax.while_loop 로 — 호스트 왕복 없음 | launch-sync | giovannicatalani/jax-rans |
| `device-lto-link` | -dlto + nvJitLink로 장치 코드 전체 링크 타임 최적화 | jit-compilation | shacklettbp/madrona |
| `device-resident-static-geometry` | 정적 장애물 기하를 한 번 텐서화해 장치에 상주, 매 스텝 충돌 검사를 장치에서 | memory-layout | spencerfolk/rotorpy |
| `device-side-channel-primitives` | 통신 연결을 장치 핸들로 커널에 넘겨 put/signal/wait 을 커널 안에서 호출(계산·통신 한 커널) | kernel-fusion | microsoft/mscclpp |
| `device-tensor-hyperparams` | lr·step 카운터를 장치 텐서로 두어 스케줄러가 제자리 갱신, 그래프 재생이 최신 값을 읽게 | launch-sync | microsoft/dion |
| `differential-flamegraph` | 전후 두 접힌 스택을 합쳐 증감을 색으로 보이는 차분 플레임 그래프(총 샘플 정규화) | measurement | brendangregg/FlameGraph |
| `differential-fuzzing` | 새 시드로 원본과 이식본을 동시에 돌려 기록이 놓친 불일치를 찾고 --keep 으로 케이스에 추가 | verification | erkamyaman/rust-anything |
| `discrete-adjoint-gradient` | 설계 변수 수와 무관한 비용의 이산 수반 기울기 | gradient-based | mdolab/dafoam |
| `discrete-kernel-transform` | 정수·범주 변수를 커널 안에서 반올림·원핫 변환 | problem-structure | bayesian-optimization/BayesianOptimization |
| `doc-snippet-regression-test` | 문서(스킬 참고자료) 코드 블록을 AST로 추출해 CPU 가짜 객체로 회귀 테스트 | verification | K-Dense-AI/scientific-agent-skills |
| `dof-normalized-perf-index` | 자유도·RHS 호출 수로 정규화한 성능 지표(time/DOF/RHS, PID) | measurement | trixi-framework/Trixi.jl |
| `dora-detached-norm-cache` | DoRA 가중치 열 노름을 기울기 그래프에서 떼고 캐시 | memory-saving | huggingface/peft |
| `double-buffered-sampling` | 워커의 env 를 k 개 split 으로 나눠 한 split 이 추론을 기다리는 동안 다른 split 시뮬 | async-pipelining | PufferAI/PufferLib, alex-petrenko/sample-factory |
| `double-quant-absmax` | 블록 스케일(absmax)을 다시 8비트로 양자화(이중 양자화) + offset | quantization | bitsandbytes-foundation/bitsandbytes |
| `dry-run-workload-dump` | dry_run 으로 작업량(점유 셀·광선 수)만 덤프해 알고리즘 A/B | diagnose | radarsimx/radarsimpy |
| `dual-backend-autograd` | NumPy/PyTorch 이중 백엔드(Backend 프로토콜)로 같은 코드에 autograd 보존 | differentiation | sandialabs/pyapprox |
| `dual-backend-dispatch` | numpy/CasADi 이중 백엔드 디스패치로 물리 코드 하나를 수치·기호 양쪽에 | differentiation | peterdsharpe/AeroSandbox |
| `dual-backend-env-switch` | numpy/순수 파이썬 배열 백엔드를 환경변수로 강제 선택해 양쪽 모두 테스트 | verification | gfo-project/Gradient-Free-Optimizers |
| `dyna-sparse-surrogate-env` | 실제 환경 데이터로 SINDy 동역학·보상 모델을 주기적으로 재적합하고 정책은 대리 환경에서 학습(Dyna) | model-reduction | nzolman/SINDy-RL_3DAirfoil, nzolman/sindy-rl |
| `dynamic-inference-batching` | 추론 워커가 최대 25 ms 동안 요청을 모아 한 번에 forward | scheduling-batching | alex-petrenko/sample-factory |
| `dynamic-schedule-parallel-eval` | 평가 시간이 들쭉날쭉한 개체 평가를 OpenMP SCHEDULE(DYNAMIC)으로 | cpu-parallel | jxjo/Xoptfoil2 |
| `dynamic-work-queue-threads` | 뮤텍스 보호 카운터로 요소를 하나씩 꺼내는 동적 스레드 스케줄링, 요소 버퍼는 스레드별 사전 할당 | cpu-parallel | smdogroup/tacs |
| `dynamically-consistent-cold-guess` | 냉시작 추정은 직선 보간보다 '제자리 정지'(동역학적으로 일관된) 궤적 | warm-start-continuation | meco-group/CCTA-impact-2026 |
| `early-exit-unconverged` | 최적화 중엔 운용점 하나라도 미수렴이면 나머지 해석 중단 | divergence | jxjo/Xoptfoil2 |
| `early-stop-partial-sort` | 필요한 개수만큼 순위가 매겨지면 정렬 중단(n_stop_if_ranked, n_fronts) | divergence | the-dual-space/pymoo |
| `edge-hash-adjacency` | 정점 쌍 해시(KA·a+KB·b)로 인접 관계 O(N) 구성 | algo-selection | MmgTools/mmg |
| `eigenvalue-shift-regularization` | 랭크 결손 행렬은 최소 고유값만큼 이동 후 epsilon 더해 역근(큰 고유값에 epsilon 흡수 방지) | precision | facebookresearch/optimizers |
| `eigh-fp64-fallback` | eigh 실패 시에만 fp64 로 재시도 | precision | NVIDIA-NeMo/Emerging-Optimizers |
| `einsum-vectorized-biot-savart` | einsum·브로드캐스트로 Biot-Savart 영향 행렬 일괄 계산 | vectorization | mdolab/OpenAeroStruct |
| `elementwise-chain-fusion` | 배열 연산 사슬을 하나의 GPU 셰이더(WGSL)로 융합, 리덕션·matmul 경계에서 끊기 | kernel-fusion | runmat-org/runmat |
| `embed-solver-in-graph` | ODE·근 찾기·보간을 계산 그래프 노드로 내장 | kernel-structure | PineTreeLabs/archimedes |
| `embedded-rk-fsal-dense` | Dormand–Prince 임베디드 오차 + FSAL + 조밀 출력 | convergence-control | YudoTLE/openballistics |
| `empirical-interpolation-restricted-op` | EI-Greedy/DEIM 보간점에서만 비선형 연산자를 제한 평가 | model-reduction | pymor/pymor |
| `encoder-auto-selection-timeboxed` | 후보 인코딩을 시간 상한 안에서 시험해 최적 인코더 자동 선택 | algo-selection | jbussemaker/adsg-core |
| `energy-truncation-rank` | 특이값 잔차 비율(r<1)이나 고정 개수(r≥1)로 절단 랭크 자동 결정 | model-reduction | ArnauMiro/pyLowOrder |
| `ensemble-acq-pareto-batch` | 여러 획득함수를 다목적으로 두고 파레토에서 배치 제안 | multi-objective | jbussemaker/SBArchOpt |
| `entropy-guided-blending` | 엔트로피 잔차가 양일 때만 안정화 볼륨적분으로 국소 전환 | kernel-structure | trixi-framework/Trixi.jl |
| `epilogue-fusion` | 에필로그 융합 — 누산기 레지스터에서 바로 스케일·바이어스·활성화·보조 출력(EVT 비지터 트리) | kernel-fusion | NVIDIA/cutlass, alibaba/MNN, karpathy/llm.c, pytorch/pytorch |
| `epilogue-quantize-dual-layout` | 다음 GEMM이 필요로 하는 FP8 피연산자(행 우선 + 전치)를 레지스터에 타일이 있을 때 에필로그에서 바로 써서 별도 양자화·전치 패스 제거 | kernel-fusion | KellerJordan/modded-nanogpt |
| `epoch-flag-double-buffer` | 호출마다 깃발 값을 1 씩 올리고(세대) 스크래치를 flag%N 으로 번갈아 써 버퍼 초기화·정리 단계 제거 | launch-sync | microsoft/mscclpp |
| `equation-oriented-simultaneous-solve` | 중첩 반복 대신 방정식 전체 동시 풀이 | problem-structure | turbo-sim/turboflow |
| `equivalent-param-remap-hook` | 최적화 모듈이 원본 가중치를 그대로 받도록 state_dict 로드 훅으로 파라미터 변환 | verification | apple-aiml-research/ml-ane-transformers |
| `error-indicator-adaptive-refinement` | 유동 지표 × 셀 길이(V^(1/3))로 세분화 대상 선택 — 계산 자원을 필요한 곳에만 | problem-structure | airshaper/adaptive-mesh-refinement |
| `eval-budget-domain-error` | 평가 예산·정의역 오류를 명시적 예외로 처리 | convergence-control | turbo-sim/pysolver_view |
| `eval-generation-length-cap` | 평가 생성 길이를 max_length·max_new_tokens 중 작은 값으로 제한 | measurement | huggingface/peft |
| `evaluation-memoization-cache` | 탐색 위치(정수 인덱스 튜플) 키로 목적값을 캐시해 재평가 생략 | data-pipeline | gfo-project/Gradient-Free-Optimizers |
| `event-aligned-step-clamp` | 다음 이벤트 시각에 스텝 끝을 맞추기 | divergence | openrocket/openrocket |
| `event-root-finding` | 이벤트 함수 부호 변화 감지 후 brentq 로 정확한 불연속 시점 탐색 | convergence-control | simupy/simupy |
| `exact-count-budget-guard` | 잡음 많은 시간 대신 결정적 카운트(할당 수 등) 예산을 회귀 판정 기준으로 | measurement | anomalyco/rune |
| `exact-hessian-injection-qp` | 이차 목적·선형 제약이면 라그랑주 헤시안=2W를 직접 넣어 AD 스윕 없이 뉴턴 1회 수렴 | problem-structure | LSDOlab/lsdo_geo |
| `expandable-segments-allocator` | PYTORCH_CUDA_ALLOC_CONF=expandable_segments 로 장기 학습 단편화 억제 | memory-saving | huggingface/trl |
| `expert-parallel-all-to-all` | MoE 토큰을 전문가별로 permute 후 all-to-all(또는 DeepEP/HybridEP)로 디스패치·결합, 퓨즈드 permute와 공유 전문가 겹침 | parallelism-model | NVIDIA/Megatron-LM |
| `expiring-token-cache` | 만료 시각 기반 토큰 캐시(필요 시간 여유 포함) | data-pipeline | llnl/hubcast |
| `explicit-equality-flags` | 제약마다 등식 여부 리스트를 솔버에 넘겨 구조 감지 돕기 | problem-structure | jgillis/fatrop_demo |
| `exploration-decay-schedule` | UCB kappa·EI xi 탐색 계수 감쇠 | convergence-control | bayesian-optimization/BayesianOptimization |
| `expression-dag-to-flat-tape` | 식 DAG(아레나, u32 id, 자식<부모 불변식)를 고정 크기 명령 테이프 + 단일 스크래치 버퍼 + 상수 풀로 낮춰 인터프리트 | codegen | pybamm-team/PyBaMM |
| `extreme-barrier-failed` | 실패 평가에 극단값 장벽 대입 | convergence-control | jbussemaker/SBArchOpt |
| `failed-eval-penalty-value` | 실패·발산한 시뮬은 목적값을 큰 값(value_if_failed)으로 두어 진화에서 자연 도태 | gradient-free | nasa/GlennOPT |
| `failed-run-artifact-cleanup` | 실패한 실행의 큰 필드 파일은 지우고 로그·수렴 기록만 보존 | data-pipeline | OwenTWebb/slipstream |
| `fast-math-module-option` | 모듈 단위 fast_math·max_unroll·mode(release/debug) 옵션 | precision | NVIDIA/warp |
| `fast-vs-complete-analyzer` | 정확한 분석기와 빠른 근사 분석기 두 가지(크기에 따라 선택) | algo-selection | jbussemaker/adsg-core |
| `feasibility-driven-multiple-shooting` | 다중 사격 갭을 남긴 채 시작해 선탐색으로 갭과 비용을 함께 줄이는 FDDP(+ 스레드 수 기반 하이브리드 사격 구간) | warm-start-continuation | loco-3d/crocoddyl |
| `file-end-marker-sync` | 외부 프로그램이 쓴 파일을 크기 안정 + 끝 표식 둘 다로 완료 판정 | verification | LeonardoAVONI/WingLoop |
| `fill-reducing-reordering` | 분해 전 AMD/ND/RCM 재번호로 fill-in·대역폭 축소 | linear-algebra | smdogroup/tacs |
| `fingerprint-metrics-cache` | 설정·경로를 정규화한 SHA-256 지문으로 벤치 지표 디스크 캐시·무효화 | data-pipeline | NVIDIA/physicsnemo-cfd |
| `finite-state-inflow-rom` | 유한상태 동적 유입(Huang–Peters)으로 후류 계산을 소수 상태 ODE 로 대체 | model-reduction | PsuAeroacoustics/OpenCOPTER |
| `first-step-normalization` | 곡률 정보 없는 첫 스텝은 1/\|d\|, 이후는 alpha=1 로 시작 | warm-start-continuation | PatWie/CppNumericalSolvers |
| `fisher-information-experiment-design` | Fisher 정보 log det(D-최적)·trace(A-최적)를 차분진화로 최대화해 다음 시험 기동 설계 | gradient-free | alphabench/aeroid |
| `fixed-iteration-scan-solver` | 반복 솔버(Jacobi·다중격자 V-cycle·smoother)를 lax.scan 고정 횟수로, 수렴하면 cond로 건너뜀 | divergence | arriemeijer-creator/AeroJAX |
| `fixed-order-reduction-determinism` | 축약 순서를 모든 rank·배치에서 고정해 비트 동일 결과 보장 | verification | vllm-project/vllm |
| `fixed-point-bfp-math` | 물리량별 소수 비트(FRAC) 정한 int32 고정소수점(BFP) 연산 | precision | paparazzi/paparazzi |
| `fixed-point-requantize` | int32 누산을 Q31 배율(multiplier)·시프트로 int8로 재양자화(doubling high mul + 반올림 시프트) | quantization | ARM-software/CMSIS-NN |
| `fixed-shape-projection` | 물체가 움직여도 배열 모양이 고정되도록 전 격자에 커널 적용(위상 변화 없는 미분 가능 투영) | jit-compilation | UIUC-ESDL/SPI2py |
| `flag-in-data-protocol` | 데이터와 깃발을 같은 원자 저장 단위에 넣어 펜스 없이 수신 확인(LL·LL128) | launch-sync | NVIDIA/nccl, microsoft/mscclpp |
| `flat-comm-buffer-views` | 랭크별 블록을 64B 정렬된 단일 평탄 버퍼의 view 로 잡아 all_gather_into_tensor 한 번 | memory-layout | facebookresearch/optimizers |
| `flat-grad-single-allreduce` | 모든 파라미터 기울기를 하나의 평탄 버퍼로 cat 해 all_reduce 1회 | communication-overlap | Denys88/rl_games, vwxyzjn/cleanrl |
| `float-relative-tolerance-parity` | 부동소수는 \|e-a\| <= tol*max(\|e\|,\|a\|,1) 로만 느슨하게, 1e-6 초과는 명시 허가, 정수·문자열·3 vs 3.0 은 정확히 | verification | erkamyaman/rust-anything |
| `float4-pack-spare-lane` | vec3 를 float4 로 저장하고 남는 w 칸에 스칼라(최소 충격량·응답 등)를 넣어 16바이트 벡터 로드 1번으로 | memory-layout | NVIDIA-Omniverse/PhysX |
| `fold-norm-into-linear` | 정규화층의 채널 스케일(·편향)을 바로 뒤 Linear 가중치에 접어 넣어 실행 연산 제거 | kernel-fusion | spcl/QuaRot |
| `folded-stack-aggregation` | 샘플 스택을 'a;b;c 횟수' 한 줄로 접어 도구 간 공통 형식으로 집계 | diagnose | brendangregg/FlameGraph |
| `formal-verification-cdc` | SymbiYosys 형식 검증으로 클록 도메인 교차·제어 FSM 속성 증명 | verification | NawfalMotii79/PLFM_RADAR |
| `formally-verified-profiler-core` | 샘플러·귀속 로직을 Lean으로 형식 증명하고 추출 코드와 대조 | verification | plasma-umass/scalene |
| `forward-mode-dual-ad` | 헤더 전용 전진 모드 이중수 자동미분 | differentiation | samayala22/tinyvlm |
| `forward-mode-jacobian-few-params` | 파라미터 수가 적고 출력이 많은 잔차는 jacfwd(순방향)로 정확한 Jacobian | differentiation | alphabench/aeroid |
| `forward-reverse-mode-selection` | 좁은 행은 순방향 접선, 넓은 야코비안 행은 역방향(adjoint, SSA 테이프)으로 조립 | differentiation | pybamm-team/PyBaMM |
| `forwarddiff-dual-gradient` | ForwardDiff 듀얼수 기울기(소수 파라미터) + 유한차분 대안 | differentiation | JuliaControl/ControlSystemIdentification.jl |
| `fp32-master-weights` | 정방향은 BF16 파라미터, 갱신은 FP32 마스터 사본(샤드만)에서 하고 결과를 BF16로 내려 씀 | low-precision-training | karpathy/llm.c |
| `fp32-noise-aware-tolerance` | f32 잡음 바닥(_ALPHA_NOISE_EPS·\|q1\|)을 수렴·수락 허용오차 하한으로 | convergence-control | google-deepmind/mujoco_warp |
| `fp8-delayed-scaling` | 텐서별 FP32 스케일 — 활성은 직전 스텝 amax(에필로그 atomic_max로 기록), 입력·기울기는 정적 2의 거듭제곱, 가중치는 12% 여유 | low-precision-training | KellerJordan/modded-nanogpt |
| `frameskip-substeps` | 에이전트 한 스텝 = 물리 mj_step N 회 후 mj_forward 1회(센서용), N 은 이항분포 표본(기본 결정적 10) | training-loop | PKU-Alignment/safety-gymnasium |
| `freeze-variables-as-parameters` | 변수 범주 동결을 파라미터로 — 재구성 없이 값만 교체 | warm-start-continuation | peterdsharpe/AeroSandbox |
| `frequent-directions-sketch` | 기울기를 스트리밍으로 받아 frequent directions 스케치(메모리 dim 열) | memory-layout | mathLab/ATHENA |
| `freshest-state-first` | 링크가 밀리면 상태 메시지는 최신 사본만 먼저 보내고 오래된 것은 버림(+mavlinkX 압축, RADIO_STATUS 흐름제어) | data-pipeline | TetherLRS/TetherLRS |
| `fsal-reuse` | FSAL(마지막 단계 f를 다음 스텝 첫 단계로 재사용) | algo-selection | SciML/OrdinaryDiffEq.jl |
| `full-batch-no-dataloader` | 미니배치 없을 때 데이터 전체를 한 배치로 미리 만들어 매 에폭 재사용(분산 시 랭크별 분할) | data-pipeline | PINA-org/PINA |
| `function-barrier-type-stability` | Julia 함수 장벽으로 타입 안정성 확보 | jit-compilation | jump-dev/MultiObjectiveAlgorithms.jl |
| `fuse-reset-into-kernel` | du 0 초기화 커널을 없애고 볼륨 커널이 직접 쓰기(set) | kernel-fusion | trixi-framework/Trixi.jl |
| `fused-allreduce-norm-quant` | all-reduce + 잔차 더하기 + RMSNorm + FP8/FP4 양자화를 한 커널로 | kernel-fusion | NVIDIA/TensorRT-LLM |
| `fused-broadcast-muladd` | @muladd + @.. 융합 브로드캐스트로 단계 갱신 한 루프·FMA | precision | SciML/OrdinaryDiffEq.jl |
| `fused-cross-entropy` | 온라인 softmax로 최대·합을 한 번에 구하고 손실과 dlogits를 같은 커널에서 써서 정규화된 확률 텐서를 만들지 않음 | kernel-fusion | KellerJordan/modded-nanogpt, karpathy/llm.c |
| `fused-dequant-mma-gemm` | 4비트 가중치를 공유메모리 타일 적재 중에 역양자화, ldmatrix + mma.sync m16n8k16 이중 버퍼 GEMM | tensor-cores | bitsandbytes-foundation/bitsandbytes |
| `fused-energy-gradient-single-pass` | 제곱거리로 에너지와 기울기를 한 번에(sqrt 제거) | differentiation | the-dual-space/pysampling |
| `fused-lora-autograd` | LoRA MLP/QKV 블록 순·역전파를 손으로 유도한 autograd.Function 하나로 융합 | kernel-fusion | unslothai/unsloth |
| `fused-moe-grouped-gemm-permute` | MoE 전문가 루프를 grouped GEMM 한 커널로, 토큰 재배치를 프롤로그·에필로그에 융합 | kernel-fusion | unslothai/unsloth |
| `fusion-by-saved-bytes` | 생산자-소비자·형제 노드 융합을 절약되는 메모리 접근 바이트 점수 순으로 탐욕 결합 | kernel-fusion | pytorch/pytorch |
| `gae-thread-per-row-vector-io` | GAE/V-trace 를 행(env)당 스레드 1개 역방향 루프로, 16바이트 벡터 로드·저장 + 언롤 | kernel-structure | PufferAI/PufferLib |
| `gated-speculation` | 이득일 때만 켜는 추측 실행(MTP 초안 + 손익 게이트) | speculative-decoding | JustVugg/colibri |
| `gauss-newton-forward-exact-adjoint` | 전방 뉴턴은 Gauss-Newton 접선, 수반(adjoint)은 정확 접선 | differentiation | LuoXueling/MechFoundry |
| `generated-arg-marshalling` | 커널 인자 설정·enqueue 파이썬 코드를 시그니처별로 생성해 영속 캐시(인자당 해석 오버헤드 제거) | launch-sync | inducer/pyopencl |
| `generated-simd-kernel` | @generated 로 변수 수별 손코딩 동등 SIMD(@turbo) 커널 생성 + 원시변수 사전계산 | codegen | trixi-framework/Trixi.jl |
| `generated-term-fusion` | 방정식 항 튜플(시간+대류+확산…)을 생성 함수로 컴파일 타임에 펼쳐 셀당 커널 하나로 조립 | kernel-fusion | mberto79/XCALibre.jl |
| `generation-reuse-steps-per-generation` | 생성 배치를 steps_per_generation×num_iterations 번 재사용(생성 빈도 낮추기) | training-loop | huggingface/trl |
| `generator-async-comm-overlap` | 파이썬 제너레이터 yield 를 통신 지점으로 써서 여러 배치의 계산·통신을 교차 실행 | communication-overlap | microsoft/dion |
| `geometric-multigrid-preconditioner` | 옥트리 기하 멀티그리드(Chebyshev-블록 Jacobi 평활) PCG | linear-algebra | LuoXueling/MechFoundry |
| `geometric-result-buffer-growth` | 결과 버퍼를 남은 시간 비율로 추정해 덩어리로 늘림 | memory-layout | simupy/simupy |
| `gil-idle-aware-sampling` | OS 스레드 상태와 GIL 보유 스레드를 함께 읽어 유휴·GIL 대기 샘플을 분리 | diagnose | benfred/py-spy |
| `global-then-local-optimization` | 전역(DIRECT-L) 탐색 후 국소(BOBYQA) 다듬기 | gradient-free | e271828e/Flight.jl |
| `goal-oriented-adjoint-adaptation` | 수반(adjoint) 기반 목표 지향 메시 적응(관심 출력 오차에 기여하는 곳만 세분화) | problem-structure | nasa/pyrefine |
| `golden-section-1d` | 1차원 황금분할 탐색 | algo-selection | openrocket/openrocket |
| `gp-hedge-portfolio` | 여러 획득함수를 softmax 이득으로 고르는 포트폴리오 | algo-selection | bayesian-optimization/BayesianOptimization |
| `gpu-context-warmup` | 랭크별 GPU 선택(rank % gpu_per_node) + 작은 matmul·QR·SVD로 CUDA 컨텍스트 예열 | measurement | ArnauMiro/pyLowOrder |
| `gpu-cpu-clock-regression` | GPU 타임스탬프를 CPU 시계로 바꿀 때 증분 선형 회귀(Deming) 보정 | measurement | wolfpld/tracy |
| `gpu-idle-time-taxonomy` | GPU 유휴 시간을 호스트 대기·커널 간 지연·기타로 분류 | diagnose | facebookresearch/HolisticTraceAnalysis |
| `gpu-initiated-rdma` | GPU 스레드가 NIC 작업 큐 항목(WQE)을 직접 쓰고 도어벨 레지스터를 울림(IBGDA) | communication-overlap | NVIDIA/nvshmem, deepseek-ai/DeepEP |
| `gpu-kernel-ad-enzyme` | GPU 커널 자체를 Enzyme autodiff_deferred 로 역방향 미분(커널 단위 AD) | differentiation | omlins/ParallelStencil.jl |
| `gpu-partition-mode-sweep` | GPU 파티션 모드(SPX/CPX, NPS)별 처리량 실측 후 단일/다중 GPU 다르게 선택 | measurement | llnl/professor |
| `gpu-pipeline-binary-cache` | Vulkan SPIR-V·드라이버 파이프라인 캐시를 파일로 저장해 콜드 스타트 제거(엄격한 무효화) | jit-compilation | Tencent/ncnn |
| `gpu-residency-tracking` | GPU 텐서 핸들의 상주 여부를 추적해 불필요한 gather(장치→호스트 복사) 회피 | memory-layout | runmat-org/runmat |
| `gqa-head-packing-mma` | 디코드 어텐션에서 K/V 헤드 하나를 공유하는 Q 헤드 묶음(GQA 그룹)을 MMA 의 M 축으로 쌓아 텐서코어 사용 | attention-kernels | NVIDIA/TensorRT-LLM |
| `grad-scaler-skip-detect-no-sync` | GradScaler 스케일 감소로 건너뛴 스텝 감지(첫 스텝 전 get_scale 은 동기화 없음) | low-precision-training | Denys88/rl_games |
| `gradient-guided-sampling` | 확산 역과정 매 스텝 x0 예측에 제약 에너지 기울기를 적용(분류기 없는 재학습 불필요 조건화) | gradient-based | kfxw/DiffGeo |
| `gradient-norm-loss-balancing` | 조건별 손실의 파라미터 기울기 노름 비율로 손실 가중을 지수 이동 평균 갱신(NTK식) | training-loop | PINA-org/PINA |
| `gram-prescale-skip-iteration` | Gram 행렬 행 노름(AOL)으로 사전 스케일하고 그 Gram 을 첫 반복에 재사용해 5회→4회 | convergence-control | microsoft/dion |
| `grammar-prior-action-masking` | 물리 단위·길이·중첩·관계 사전을 행동 확률 마스크로 적용해 무효 후보 생성 차단 | problem-structure | WassimTenachi/PhySO |
| `graph-address-census` | CUDA Graph가 구운 모든 텐서의 data_ptr·shape를 리셋 전후로 조사해 재바인딩(p.data=...)을 단언으로 차단 | verification | KellerJordan/modded-nanogpt |
| `graph-adjoint-linear-solve` | 전역 K U = F를 그래프의 solve_linear 노드로 두고 역모드(adjoint)로 설계변수 기울기 | differentiation | LSDOlab/aframe |
| `graph-capture-device-state` | 재생 간 바뀌는 값은 장치 메모리에(제어는 assign 으로 제자리 갱신, 카운터는 커널로 증가) | launch-sync | newton-physics/newton |
| `graph-coloring-partitions` | 같은 물체를 건드리지 않는 제약끼리 파티션(색)으로 묶어 파티션 안은 원자 연산 없이 병렬, 파티션 사이는 순차 | problem-structure | NVIDIA-Omniverse/PhysX |
| `graph-renumbering-locality` | SCOTCH k-분할로 정점 재번호화(캐시 지역성) | memory-layout | MmgTools/mmg |
| `graph-to-c-static-workspace` | 그래프에서 C 생성 — arg/res/work 구조체 사전 할당, malloc 없음 | codegen | PineTreeLabs/archimedes |
| `graph-vs-eager-equivalence-test` | 같은 시간 동안 eager 와 graph 재생을 돌리며 제어를 바꾸고 위치·속도·솔버 이력 대조 | verification | newton-physics/newton |
| `group-aggregated-collectives` | 여러 집합 통신을 ncclGroupStart/End 로 묶어 한 번에 실행(호출 오버헤드 상각) | launch-sync | NVIDIA/nccl-tests |
| `grouped-tile-swizzle-l2` | 프로그램 id를 GROUP_SIZE_M 묶음 순서로 재배치(tl.swizzle2d)해 같은 A 행 타일을 연속 블록이 공유, L2 적중률 향상 | cache-blocking | KellerJordan/modded-nanogpt |
| `hadamard-rotation-incoherence` | 직교(무작위 아다마르) 회전으로 은닉 상태의 이상치를 퍼뜨려 저비트 양자화 오차를 줄임 — 오프라인 회전은 가중치에 흡수, 일부는 온라인 FWHT | quantization | Cornell-RelaxML/quip-sharp, spcl/QuaRot |
| `hard-constraint-reparam` | 초기·경계조건을 출력 재매개화(u0 + (1-e^{-(t-t0)})·N)로 정확히 만족시켜 조건 손실 제거 | problem-structure | NeuroDiffGym/neurodiffeq |
| `harmonic-balance-periodic` | 주기 정상 응답을 시간 전진 대신 조화균형(푸리에 계수)으로 풀이 | algo-selection | samayala22/tinyvlm |
| `hash-delta-sync` | 경로+해시 목록 비교로 추가·삭제·이동만 담은 델타 계산 | data-pipeline | DroneDB/DroneDB |
| `heat-based-tiered-residency` | 측정한 사용 빈도로 가중치를 VRAM/RAM/디스크 계층에 배치(LRU+고정 핫셋) | memory-layout | JustVugg/colibri |
| `held-out-replay-cases` | 기록 호출의 5번째마다(k%5==4) 에이전트에게 숨기고 verify 때만 재생, 실패 시 값은 '(held out) f(…)' 로 가림 | verification | EL4CTEO/fast-anything, erkamyaman/rust-anything |
| `hessian-obs-error-compensation` | 층별 Hessian(2XX^T) 역행렬의 상삼각 Cholesky 인자로 열 단위 양자화·가지치기 후 남은 열에 오차 보정(OBS), 128열 블록 지연 갱신 | quantization | Cornell-RelaxML/quip-sharp, IST-DASLab/sparsegpt |
| `hidden-constraint-pov` | 실패 평가(숨은 제약)를 분류기로 예측해 유효 확률로 획득 제약 | surrogate-optimization | jbussemaker/SBArchOpt |
| `hierarchical-approximate-pod` | HAPOD - 트리 구조로 스냅샷을 나눠 POD 를 병렬·점진 압축 | model-reduction | pymor/pymor |
| `hierarchical-kv-offload` | GPU KV 를 호스트 메모리·외부 저장소로 계층 확장(HiCache), 다시 쓰일 때 비동기 적재 | kv-cache | sgl-project/sglang |
| `hierarchical-state-views` | 하위 모델이 부모 평탄 상태 벡터의 뷰를 공유 | memory-layout | e271828e/Flight.jl |
| `hierarchical-tiling-block-warp-thread` | 블록·워프·스레드 3단 타일링과 레지스터 외적 누적 | cache-blocking | NVIDIA/cutlass, siboehm/SGEMM_CUDA |
| `hierarchical-x-correction-imputation` | 계층 설계벡터를 유효값으로 보정하고 비활성 변수 대체해 중복 평가 제거 | problem-structure | jbussemaker/SBArchOpt |
| `history-hotstart-replay` | 이력 파일로 핫스타트 — 이전 실행의 평가를 순서대로 재생 | warm-start-continuation | mdolab/pyoptsparse |
| `hoist-invariant-precompute` | 탐색 변수와 무관한 중간량(성분별 차이)을 한 번만 계산해 재사용 | problem-structure | SciML/FiniteVolumeMethod.jl, meco-group/campd, the-dual-space/pysurrogate |
| `horizontal-fusion-small-kernels` | 서로 독립인 작은 커널 여러 개(옵티마이저 갱신 등)를 하나로 묶어 발사 오버헤드 제거(인자 수 상한) | kernel-fusion | openxla/xla |
| `host-precompute-stage-inputs` | RK4 각 단계의 시각·제어 입력을 호스트에서 미리 보간해 배열로 전달(jit 안 데이터 의존 분기 제거) | divergence | alphabench/aeroid |
| `hot-loop-batch-class` | 항목 배열을 한 번 Rust 로 넘겨 보관하는 FnBatch 클래스 생성, run/rank 가 rayon par_iter 로 모든 코어에서 실행 | cpu-parallel | erkamyaman/rust-anything |
| `hotstart-coldstart-freshstart-api` | 생성 C API 에 hotstart/coldstart/freshstart 세 가지 초기화 경로 | warm-start-continuation | meco-group/impact |
| `hp-mesh-refinement` | 구간 중점 잔차 기반 hp 적응 격자 세분 (직교 배치) | convergence-control | PineTreeLabs/archimedes |
| `hybrid-optimizer-param-groups` | 파라미터 종류별 옵티마이저 분리(은닉 2D=Muon, 임베딩·헤드·게인·바이어스=AdamW) | optimizer-design | KellerJordan/Muon, MoonshotAI/Moonlight |
| `hybrid-sleep-spin-timer` | 주기 실행기에서 큰 대기는 sleep, 마지막 1 ms는 yield 스핀으로 정밀 주기 유지 | launch-sync | iamaisim/ProjectAirSim |
| `hypersolver-residual-correction` | 큰 스텝 수치 적분기의 국소 오차를 h^(p+1)로 정규화해 작은 신경망이 학습·보정(hypersolver) | model-reduction | NeuroDiffGym/neurodiffeq |
| `ieee-division-for-parity` | CUDA 에서 __fdiv_rn(정확 반올림 나눗셈)로 CPU 와 같은 결과 | precision | google-deepmind/mujoco_warp |
| `immediate-mesh-batching` | 문자열 전체 글리프를 한 메시로 모아 1회 그리기 | memory-layout | nasa/Mirage.jl |
| `implicit-adjoint-component` | 선형계를 암시적 컴포넌트로 두고 adjoint 로 미분 | differentiation | mdolab/OpenAeroStruct |
| `implicit-function-ad` | 근찾기 반복을 AD로 추적하지 않고 음함수 정리(ImplicitAD.implicit)로 해의 도함수 계산 | differentiation | byuflowlab/CCBlade.jl |
| `imputation-ratio-encoding-metric` | 설계벡터 낭비율(imputation ratio)·거리 상관으로 인코딩 품질 채점 | problem-structure | jbussemaker/adsg-core |
| `inbounds-after-explicit-check` | 루프 밖에서 한 번 축 검사 후 @inbounds 전파(전역 bounds-check 끄기 금지) | divergence | trixi-framework/Trixi.jl |
| `incremental-cholesky-update` | 피벗 하나씩 추가하며 L 과 L^-1 을 블록 rank-1 갱신(실패 시 전체 재계산) | linear-algebra | sandialabs/pyapprox |
| `incremental-distance-update` | 지역 탐색에서 바뀐 좌표만으로 거리 행렬 증분 갱신 | problem-structure | the-dual-space/pysampling |
| `incremental-persistent-update` | 영속 솔버 인터페이스가 추가·삭제·변경된 제약/변수/파라미터만 솔버에 반영(검사 항목별 끄기 옵션) | warm-start-continuation | Pyomo/pyomo |
| `inertia-schedule-profiles` | PSO 관성 계수 감소 일정(quick/exhaustive 프로파일) | gradient-free | jxjo/Xoptfoil2 |
| `infeasible-as-inf-objective` | 불가능한 후보는 예외 대신 무한대 목적값으로 점수화 | convergence-control | the-dual-space/pysurrogate |
| `inference-step-count-reduction` | 학습 100 스텝, 추론은 num_inference_steps/timesteps 로 줄이거나 다른 스케줄러(DPM-Solver 등)로 교체 | model-reduction | meco-group/campd |
| `inject-solver-runtime-stats` | 생성 코드를 정규식으로 패치해 솔버 실행 시간·상태 통계 구조체와 QP 실패 조기 반환 삽입 | diagnose | meco-group/impact |
| `inorder-dual-issue-scheduling` | 인오더 코어(Cortex-A53/A55)용 64비트 분할 로드·FMLA 교차 배치 | simd-intrinsics | Tencent/ncnn |
| `inplace-depthwise-channel-buffer` | depthwise 합성곱을 채널 하나씩 임시 버퍼로 복사 후 출력을 입력 자리에 덮어쓰기 | memory-saving | mit-han-lab/tinyengine |
| `input-hash-result-cache` | 입력 dict 체크섬을 파일명으로 결과를 pickle 캐시 | data-pipeline | SMTorg/smt |
| `integer-epsilon-strict-bound` | 정수 목적의 강부등식을 ε=1 로 바꾸고 nadir+1 로 상한 | problem-structure | jump-dev/MultiObjectiveAlgorithms.jl |
| `interaction-list-freeze` | 상호작용 목록을 매 반복 다시 만들지 않고 지정 반복 이후 고정 | kernel-structure | OpenVSP/OpenVSP |
| `interleaved-1f1b-pipeline` | 파이프라인 1F1B(워밍업 PP-rank-1개 정방향 후 1정방향1역방향) + 가상 단계 인터리브로 버블 축소 | parallelism-model | NVIDIA/Megatron-LM |
| `interleaved-ab-measurement` | 무작위·교차 라운드, BLAS 1스레드, 깨끗한/계측 실행 분리 타이밍 | measurement | EL4CTEO/fast-anything, JustVugg/colibri, LuoXueling/MechFoundry, turbo-sim/pysolver_view |
| `interleaved-paired-timing` | 두 구현을 번갈아 앞뒤로 붙여 재고, 쌍별 비율의 중앙값·범위로 보고 | measurement | PINNeAPPle-Labs/PINNeAPPle |
| `interleaved-random-configs` | 대리모델 제안 사이에 무작위 설정을 확률적으로 끼워 넣기 | gradient-free | automl/SMAC3 |
| `intrinsic-modal-nonlinear-rom` | 선형 FE(K,M) 모드로 투영한 고유(속도·변형률) 좌표 비선형 ODE — 2차 결합 텐서 사전계산 | model-reduction | ImperialCollegeLondon/FENIAX |
| `ipopt-options-tuning` | IPOPT adaptive mu + fast_step_computation, 선택적 CasADi jit·expand | algo-selection | peterdsharpe/AeroSandbox |
| `isa-feature-tiered-kernels` | 연산자마다 순수 C·DSP·MVE(·SME) 판을 두고 컴파일/실행 시 ISA 기능으로 선택 | simd-intrinsics | ARM-software/CMSIS-NN |
| `isbits-immutable-outputs` | 출력은 스택 할당 isbits 불변 구조체로 | memory-layout | e271828e/Flight.jl |
| `island-model-parallel-evolution` | 비동기 섬 모델 — 섬마다 독립 진화, 토폴로지 따라 이주(병렬성과 다양성을 동시에) | gradient-free | esa/pygmo2 |
| `island-sleep-skip` | island 분할 솔버 + 잠든 트리 조기 return | divergence | google-deepmind/mujoco_warp |
| `ispc-simd-kernels` | ISPC 로 CPU SIMD 커널 작성(uniform/varying 오버로드) | simd-intrinsics | samayala22/tinyvlm |
| `iterative-butterfly-twiddle-rom` | 단일 나비 반복 FFT + 1/4파 트위들 ROM + 2의 거듭제곱 보폭을 시프트로 | memory-layout | NawfalMotii79/PLFM_RADAR |
| `jacobian-coloring` | 거리-2 그래프 색칠로 희소 야코비안을 색 수만큼의 섭동으로 계산 | problem-structure | mdolab/dafoam |
| `jacobian-column-equilibration` | 야코비안 열 노름으로 수치 좌표 평형화(단조 감소 계수) | convergence-control | turbo-sim/pysolver_view |
| `jacobian-free-adjoint-vjp` | 역방향 AD 테이프로 [dR/dW]^T·v 를 행렬 없이 계산(MatShell) | differentiation | mdolab/dafoam |
| `jacobian-graph-coloring` | 희소 패턴만으로 열 색칠, 색 수만큼 JVP 로 야코비안 압축(패턴 고정이라 모든 평가에 재사용) | differentiation | OpenSCvx/OpenSCvx, pybamm-team/PyBaMM |
| `jacobian-reuse-heuristic` | Jacobian·W 행렬 재계산을 γdt 변화율·수렴 실패·나이로만 결정 | linear-algebra | SciML/OrdinaryDiffEq.jl |
| `jacobian-update-skipping` | 수렴률(이전/현재 잔차)이 임계 이상이면 구조·공력 야코비안 갱신을 따로 생략하는 Newton chord | convergence-control | luizpancini/AeroBeams.jl |
| `jax-jvp-vjp-in-mdo-component` | OpenMDAO 컴포넌트의 행렬 없는 편미분을 JAX jvp/vjp로 제공(compute_jacvec_product) | differentiation | UIUC-ESDL/SPI2py |
| `jit-kernel-compile-cache` | CUDA 커널을 첫 사용 때 형태·dtype 별로 JIT 컴파일하고 디스크 캐시(tvm-ffi) | jit-compilation | sgl-project/sglang |
| `jittered-collocation-sampling` | 매 에폭 등간격·체비쇼프 점에 정규 잡음(기본 간격/4)을 더해 재표본 | training-loop | NeuroDiffGym/neurodiffeq |
| `jittered-sampling-interval` | 샘플 간격을 지수 분포로 흔들어 주기적 작업과의 에일리어싱 방지, 목표 시각 누적으로 드리프트 보정 | measurement | benfred/py-spy |
| `k-split-intra-block-reduce` | 출력 타일을 키우지 않고 워프 수를 늘리려 같은 출력 타일을 여러 워프가 k 방향으로 나눠 계산 후 공유메모리 로그 축소 | registers-occupancy | IST-DASLab/marlin |
| `kernel-cache-in-ci` | WARP_CACHE_PATH 를 영속 저장소로, 그라디언트 불필요 커널은 enable_backward=False 로 컴파일 단축 | jit-compilation | google-deepmind/mujoco_warp, newton-physics/newton |
| `kernel-fusion-pattern-rewrite` | 그래프 패턴 매칭으로 Conv+BatchNorm 가중치 접기, 활성화·MatMul+Add·Sigmoid*Mul 융합 | kernel-fusion | onera/acetone |
| `kernel-sequence-mining` | 자주 반복되는 커널 열을 찾아 융합 후보로 표시 | diagnose | facebookresearch/HolisticTraceAnalysis |
| `kernel-static-analyzer` | Warp 커널 AST 분석기(LSP/VSCode, pre-commit)로 atomic 등 위험 패턴 표시 | verification | google-deepmind/mujoco_warp |
| `kernel-variant-tuning-knob` | 정확산술상 동일한 커널 변형(HalfSweep/FullSweep/FullSweepGlobal)을 설정으로 선택 | autotuning | trixi-framework/Trixi.jl |
| `kinematic-tree-sparsity` | 운동학 트리 희소성(부모 배열·서브트리 크기)으로 관성행렬 분해·곱 비용 축소 | problem-structure | stack-of-tasks/pinocchio |
| `known-failures-ratchet` | known-failures.txt 에 넣은 케이스가 통과하기 시작하면 gate 실패(줄 삭제 요구) — 목록은 줄기만 함 | verification | erkamyaman/rust-anything |
| `kpls-reduced-kriging` | KPLS(부분최소제곱)로 크리깅 하이퍼파라미터 차원 축소 | model-reduction | jbussemaker/SBArchOpt |
| `kronecker-ssm-factorisation` | 상태공간 공분산을 isotropic(스칼라×공유 행렬)·blockdiag(차원별 블록 vmap)·matfree 로 분해 | problem-structure | pnkraemer/probdiffeq |
| `krylov-moment-matching-rom` | Arnoldi(일방·쌍대·유리·MIMO)로 보간점 모멘트 매칭 ROM, 불안정 시 r-1 재시작 | model-reduction | ImperialCollegeLondon/sharpy |
| `ks-constraint-aggregation` | 다수 제약을 오버플로 안전 Kreisselmeier-Steinhauser 매끄러운 최대로 집계 | problem-structure | UIUC-ESDL/SPI2py |
| `kv-cache-16b-interleaved-layout` | K 캐시를 [B,H,Dh/x,L,x](x=16바이트 원소 수)로 두어 스레드마다 16B 벡터 적재 | memory-layout | NVIDIA/TensorRT-LLM |
| `kv-cache-int8-quant` | KV 캐시를 int8/저비트(TQ3/TQ4)로 저장해 메모리·대역폭 절감, 모드 비트필드로 선택 | kv-cache | alibaba/MNN |
| `kv-cache-lowbit-quant` | KV 캐시를 (아다마르 회전 후) 비대칭 INT4 로 양자화해 페이지 캐시에 저장, 디코드 커널 안에서 역양자화 | kv-cache | spcl/QuaRot |
| `l1-no-allocate-streaming-load` | 한 번만 읽는 원격·스트리밍 데이터는 ld.global.nc.L1::no_allocate 로 L1 오염 없이 적재 | memory-layout | deepseek-ai/DeepEP |
| `l2-bulk-prefetch` | 곧 읽을 가중치·KV 구간을 cp.async.bulk.prefetch.L2 로 L2 에 미리 올림 | async-pipelining | sgl-project/sglang |
| `l2-evict-first-streaming-loads` | 한 번만 읽는 가중치는 L2 evict_first 캐시 힌트로 읽어 재사용 데이터(활성·출력) 자리를 지킴 | memory-layout | IST-DASLab/marlin |
| `l2-flush-benchmark` | 반복마다 L2 캐시 비우기 + 추정 시간 기반 warmup/반복 횟수 결정 + 분위수 보고 | measurement | triton-lang/triton |
| `l2-tile-rasterization-swizzle` | GROUP_SIZE_M 묶음 프로그램 순서(그룹 래스터)로 L2 적중률 향상 | cache-blocking | NVIDIA/cutlass, triton-lang/triton |
| `lagged-term-extrapolation` | 과도 해석에서 플럭스·점성 등 지연 항을 CN 이면 이전 두 스텝에서 외삽해 비선형 반복 대신 사용 | warm-start-continuation | mberto79/XCALibre.jl |
| `lamport-flag-free-allreduce` | 수신 버퍼를 -0.0 으로 채워 두고 값이 -0 이 아니게 될 때까지 데이터 자체를 폴링 — 별도 플래그·배리어 없는 one-shot all-reduce, 3중 버퍼 순환 청소 | multi-device | NVIDIA/TensorRT-LLM |
| `lane-batched-bitwise-eval` | K 레인 배치 평가·배치 접선 스윕 - 레인별 누적 순서를 스칼라와 같게 해 비트 동일 보장, 레인 폭은 테이프 모양으로 비용 모델 선택 | vectorization | pybamm-team/PyBaMM |
| `lane-distributed-triangular-solve` | 레인 tid가 tid+i*TILE 행을 레지스터에 들고, 행 j 소유 레인이 풀고 브로드캐스트하는 열 지향 전진·후진 대입 | registers-occupancy | Genesis-Embodied-AI/Genesis |
| `latency-hiding-scheduler` | 비동기 집합통신 start/done 사이에 계산을 채우는 리스트 스케줄러(메모리 압력 추적하며) | communication-overlap | openxla/xla |
| `latency-hiding-scheduler-pgle` | XLA 지연 숨김 스케줄러 + 프로파일 기반(PGLE) 재컴파일로 통신·계산 겹치기 | communication-overlap | jax-ml/jax |
| `latent-space-generative-design` | 형상을 저차원 잠재(오토디코더)로 압축한 뒤 그 공간에서 확산 샘플링 — 설계공간 탐색 비용 축소 | model-reduction | kfxw/DiffGeo |
| `lattice-vector-codebook` | E8 격자(+1/4 이동) 기반 8차원 벡터 코드북 — 절댓값 256개만 저장하고 부호 7비트·패리티는 비트 연산으로 복원(2^16 코드를 1KB 테이블로) | quantization | Cornell-RelaxML/quip-sharp |
| `launch-delay-stats` | CPU 런치 API와 GPU 커널을 correlation id로 짝지어 런치 지연·짧은 커널 통계 | diagnose | facebookresearch/HolisticTraceAnalysis |
| `layered-termination-criteria` | 다중 종료 조건(tolfun·tolx·정체·조건수·발산·timeout) | convergence-control | CMA-ES/pycma |
| `layernorm-pqn-no-replay` | 리플레이 버퍼·타깃망 없이 LayerNorm + Q(λ) + 다수 병렬 env 로 안정화한 PQN | algo-selection | vwxyzjn/cleanrl |
| `lazy-chunked-field-cache` | 3D 장을 청크 단위로 처음 조회될 때만 계산·캐시(비트셋) | memory-layout | YudoTLE/openballistics |
| `lazy-columnar-query` | LazyFrame 로 필터·열 선택을 계획으로 쌓고 요청 시 한 번 collect | data-pipeline | ImperialCollegeLondon/PyProBE |
| `lazy-eigendecomposition` | O(n^3) 고유분해를 몇 세대에 한 번만 | linear-algebra | CMA-ES/pycma |
| `lazy-representation-cache` | 여러 표현(쿼터니언·오일러·회전행렬, int/float)을 상태 비트로 관리해 요청 시에만 변환 | memory-layout | paparazzi/paparazzi |
| `learned-pressure-operator` | 압력 포아송 풀이를 신경 연산자로 대체(실행 중 솔버 교체 가능) | model-reduction | arriemeijer-creator/AeroJAX |
| `learned-surrogate-evaluator-swap` | 고비용 해석기(xfoil)를 학습된 신경망 대리모델(neuralfoil)로 교체해 최적화 평가 | model-reduction | sandialabs/oso-airfoils |
| `learned-surrogate-replacement` | 반복 풀이(XFoil 점성-비점성 결합)를 작은 MLP 로 대체, 결과 보장·C∞ 연속 | model-reduction | peterdsharpe/NeuralFoil |
| `learning-rate-grafting` | 방향은 Shampoo, 크기(노름)는 Adam/SGD 업데이트에서 이식(grafting) | optimizer-design | facebookresearch/optimizers |
| `length-bucketed-batching` | 배치의 몇 배 크기 버킷 안에서만 길이 정렬해 패딩 줄이기 | data-pipeline | huggingface/peft |
| `levenberg-regularization-schedule` | 정규화 μ를 스텝 길이에 따라 ×10 증가 / ÷5 감소 | convergence-control | loco-3d/crocoddyl |
| `lhs-initial-guess-screening` | 라틴 하이퍼큐브 표본 중 잔차가 가장 작은 것을 초기값으로 | warm-start-continuation | turbo-sim/turboflow |
| `licm-global-loads` | 루프 불변 전역 변수 로드를 루프 밖 지역 변수로 끌어올리고 끝에 한 번 저장 | memory-layout | taichi-dev/taichi |
| `limit-solve-time` | 솔버 최대 시간을 샘플 주기 Ts 로 제한 | convergence-control | JuliaControl/ModelPredictiveControl.jl |
| `linear-constraint-separation` | 선형 제약을 사용자 함수에서 빼고 상수 야코비안으로 | problem-structure | mdolab/pyoptsparse |
| `linear-in-features-model-matrix` | 모터 ODE 를 파라미터 변경 시 한 번 만든 상수 행렬과 특징 벡터(ω, i, u, ω·i)의 곱 하나로 평가 | memory-layout | upb-lea/gym-electric-motor |
| `linear-problem-matrix-operator` | 선형 PDE 는 du/dt=Au+b 를 미리 조립해 MatrixOperator 로(우변 함수 호출 제거) | problem-structure | SciML/FiniteVolumeMethod.jl |
| `linear-state-space-exact-sim` | 선형 구조계를 상태공간으로 바꿔 lsim(이산 정확해)로 적분 | algo-selection | sandialabs/sdynpy |
| `lipschitz-backtracking-step` | 국소 Lipschitz 추정으로 초기 γ, 하강 조건 위반 시 L×2·γ÷2 백트래킹 | convergence-control | alphaville/optimization-engine |
| `liveness-buffer-reuse` | 위상 정렬 실행 순서에서 텐서 생존 구간으로 버퍼 인덱스를 재사용(최소 버퍼 수) | memory-saving | onera/acetone, pytorch/pytorch |
| `lm-unconstrained-first-qp-fallback` | LM 스텝은 촐레스키 무제약 먼저, 경계 위반 때만 웜스타트 QP | gradient-based | PineTreeLabs/archimedes |
| `load-continuation-step-halving` | 하중 계수 σ를 0→1로 올리는 연속법, 수렴 실패 시 스텝 반감·이전 상태 복원, 최소 스텝에서 정지 | warm-start-continuation | luizpancini/AeroBeams.jl |
| `local-ad-sparse-assembly` | 노드·엣지 국소 물리 함수를 순방향 AD(작은 Dual)로 미분해 전역 희소 Jacobian에 덧셈 조립 | differentiation | WIAS-PDELib/VoronoiFVM.jl |
| `local-rng-streams` | 전역 RNG 대신 호출마다 지역 생성기 | verification | the-dual-space/pysurrogate |
| `locality-renumbering` | 요소를 Morton 순서 등으로 재번호해 메모리 지역성 확보, 기존보다 margin 이상 좋을 때만 채택 | memory-layout | PyFR/PyFR |
| `lockfree-action-state-queues` | 원자 포인터 링 버퍼 + 경량 세마포어 행동 큐, 슬롯 원자 오프셋 상태 버퍼 | cpu-parallel | sail-sg/envpool |
| `log-interval-host-sync` | GPU 손실 읽기(.item 동기화)를 N 스텝마다만 | launch-sync | meco-group/campd |
| `log-scaled-cost-transform` | 비용을 [0,1] 선형 스케일 후 로그 변환해 대리모델 학습 | surrogate-optimization | automl/SMAC3 |
| `log-sum-exp-weights` | 로그 영역 가중치와 log-sum-exp | precision | nasa/SMCPy |
| `loop-unroll-double-buffer` | 반복 횟수 알려진 루프를 2배 언롤(홀수면 첫 반복 peel)해 반복 간 입력·출력 이중 버퍼링 | async-pipelining | openxla/xla |
| `lop3-magic-number-dequant` | int4/int8 → fp16/bf16 변환을 LOP3·PRMT 와 지수 비트 매직 넘버로 몇 개 명령에 | quantization | IST-DASLab/marlin, vllm-project/vllm |
| `lora-low-rank-adapter` | 기반 가중치를 얼리고 W + (alpha/r)·B·A 저랭크 어댑터만 학습 | memory-saving | huggingface/peft |
| `loss-spike-skip-update` | 손실·기울기 노름의 z-score 이상치면 해당 스텝 갱신을 건너뜀 | training-loop | karpathy/llm.c |
| `low-overhead-thread-pool` | 태스크 스케줄러를 우회하는 경량 스레드(Polyester @batch) + 1스레드면 직렬 | cpu-parallel | trixi-framework/Trixi.jl |
| `low-precision-communication` | 통신 페이로드를 FP8(+스케일)로 보내 전송 바이트 절반 | low-precision-training | deepseek-ai/DeepEP, facebookresearch/optimizers |
| `low-rank-compressed-dp-sync` | 데이터 병렬 기울기 all-reduce 대신 저랭크 행렬만 동기화(PowerSGD 계열, 결과 동일) | communication-overlap | microsoft/dion |
| `low-rank-squared-smith-balancing` | 저랭크 제곱 Smith 반복 + SVD 절단으로 그라미안 계산, 균형 절단 ROM | model-reduction | ImperialCollegeLondon/sharpy |
| `lpt-greedy-block-assignment` | 블록을 비용 내림차순 정렬 후 힙으로 가장 덜 찬 랭크에 배정(LPT), 비용은 64B 정렬 메모리 또는 차원 다항식 | multi-device | facebookresearch/optimizers |
| `lru-cache-evict-callback` | 용량 고정 LRU 캐시, 축출 시 콜백으로 GPU 자원 해제 | memory-layout | Xarin94/Corv-GCS |
| `lu-symbolic-reuse` | 희소 LU의 기호 분석을 재사용(lu! reuse_symbolic=true), 구조가 바뀌면 처음부터 재분해 | linear-algebra | luizpancini/AeroBeams.jl |
| `lut-based-lowbit-gemv` | 입력 묶음 x 모든 코드북 항목 내적을 먼저 표(LUT)로 계산하고 출력은 코드로 표를 찾아 더하기만(CPU) | simd-intrinsics | Vahe1994/AQLM |
| `manual-gc-between-epochs` | CUDA 그래프 학습 중 gc.disable, 에폭 사이에만 gc.collect | training-loop | meco-group/campd |
| `mask-only-boundary-tiles` | 인과 마스크를 대각선 블록에만 적용(STAGE 분리) — 비대각 블록은 마스크 없는 빠른 경로 | divergence | triton-lang/triton |
| `mass-splitting-reference-count` | 물체가 활성 슬랩 몇 개에 참여하는지 비트맵 popc 로 세어 질량을 나눠(Jacobi식 평균) 병렬 갱신 | problem-structure | NVIDIA-Omniverse/PhysX |
| `matmul-precision-scoped` | 연산별 fp32 matmul 정밀도 범위 지정 — 고유값 민감 연산은 highest, 누적은 high(TF32), NS 는 bf16 | precision | NVIDIA-NeMo/Emerging-Optimizers |
| `matrix-free-amg-transfer` | AMG V-cycle 에서 전이 연산자 P/R 을 만들지 않고 응집별 축소/방송(1/sqrt(w)), 거친 A 만 Int32 CSR 로 | linear-algebra | mberto79/XCALibre.jl |
| `matrix-free-preconditioned-gmres` | 영향행렬을 만들지 않고 상호작용 목록으로 곱 계산 + 블록(MATCON)/Jacobi 전처리 GMRES, 느슨한 잔차 감소(0.1) | linear-algebra | OpenVSP/OpenVSP |
| `measured-tuning-constants` | 작업 분할 상수를 실측으로 정하고 근거(기계·모델·차이%)를 문서에 남김 | measurement | tangency-labs/fieldcraft |
| `memmap-storage` | LazyMemmapStorage - 디스크 메모리맵 텐서 리플레이 저장소 | memory-saving | pytorch/rl |
| `memoize-static-data-load` | 정적 패키지 데이터 파싱을 메모이즈 | data-pipeline | the-dual-space/pysampling |
| `memory-budgeted-tiling` | 장치 메모리 예산에 맞춘 광선 타일 크기 | memory-layout | radarsimx/radarsimpy |
| `merge-adapter-for-inference` | 추론 전 어댑터를 기반 가중치에 병합해 추가 지연 0 | memory-saving | huggingface/peft |
| `mesh-independence-sweep` | coarse→medium→fine 자동 재실행, 인접 Cd 차이 2% 이내면 더 거친 격자를 신뢰 | measurement | OwenTWebb/slipstream |
| `mesh-locality-reorder` | 셀 번호를 RCM 또는 Morton 순으로 재정렬, 이웃 평균 인덱스 거리 10 % 이상 줄 때만 적용 | cache-blocking | mberto79/XCALibre.jl |
| `mfu-accounting` | GPU 모델별 이론 FLOPS 표로 MFU 를 매 스텝 출력 | measurement | karpathy/llm.c |
| `min-discrete-dt-as-max-step` | 이산 하위시스템 최소 dt 를 연속 적분기의 max_step 으로 | problem-structure | simupy/simupy |
| `mingru-fused-scan` | minGRU 게이트·하이웨이·리셋을 융합한 순방향/역방향 스캔 커널(타일 공유메모리 변형 포함) | kernel-fusion | PufferAI/PufferLib |
| `minimum-snap-linear-solve` | 구간 다항식(8계수) 경계조건을 선형계 A c = b 하나로 모아 최소 제곱으로 풀이 | problem-structure | Mdhvince/UAV-Autonomous-control |
| `miqp-warm-start` | 혼합정수 최적 부분집합 선택(MIOSR)을 이전 계수로 웜스타트 | warm-start-continuation | dynamicslab/pysindy |
| `mirrored-sampling` | 거울 표본(±z)으로 분산 감소 | gradient-free | CMA-ES/pycma |
| `mixed-adapter-batch` | 한 배치 안에서 샘플별로 다른 어댑터 적용(하위 배치 인덱싱) | scheduling-batching | huggingface/peft |
| `mixed-integer-de-then-polish` | 혼합 정수 공간은 시드 넣은 차분진화 후 연속 변수만 국소 다듬기 | algo-selection | bayesian-optimization/BayesianOptimization |
| `ml-warm-start-solver` | ML 대리모델 예측을 포텐셜 유동과 섞어 고충실도 솔버 초기값으로(하이브리드 초기화) | warm-start-continuation | NVIDIA/physicsnemo-cfd |
| `mmap-weights-low-memory` | 가중치·KV 캐시를 mmap으로 두어 메모리 부족 시 디스크로 넘김 | memory-saving | alibaba/MNN |
| `modal-substructure-reduction` | Guyan·Craig-Bampton·모드 절단으로 자유도 축소 | model-reduction | sandialabs/sdynpy |
| `model-codegen-compiled-solver` | acados 생성 C 솔버로 MPC 실행 | codegen | learnsyslab/safe-control-gym, meco-group/fatrop, meco-group/impact |
| `model-size-ladder` | 크기 8단계 모델로 정확도-속도 절충 선택 | measurement | peterdsharpe/NeuralFoil |
| `model-subset-selection` | 모델 부분집합 전수 탐색으로 최소 분산 조합 선택 | algo-selection | nasa/MXMCPy |
| `modid-cache-invalidation` | 수정 카운터로 캐시 무효화 | memory-layout | openrocket/openrocket |
| `moe-token-align-sort` | MoE 토큰을 전문가별로 히스토그램·워프 스캔으로 정렬하고 블록 크기로 패딩(단일 CTA, 랭크는 레지스터 보관) | kernel-structure | sgl-project/sglang |
| `mpi-multistart-best-of` | MPI 랭크별 무작위 초기 표본 다중 시작 후 최선 수집 | cpu-parallel | nasa/SROMPy |
| `mpi-round-robin-population-eval` | 개체 i 를 rank = i % size 에 배정해 평가, gather/bcast 로 세대 동기화 | cpu-parallel | sandialabs/oso-airfoils |
| `mpi-scatter-model-eval` | 모델 평가만 MPI scatter/allgather | cpu-parallel | nasa/SMCPy |
| `mpmd-multi-sim-vecenv` | MPMD 동시 실행으로 외부 솔버 M개를 정책 하나에 연결(step_async/step_wait) | cpu-parallel | dynamicslab/hydrogym |
| `multi-criteria-adaptive-dt` | 물리 한계 여러 개의 최솟값으로 dt 고르기 | convergence-control | openrocket/openrocket |
| `multi-disk-mirror-read` | 두 번째 NVMe 사본에서 병렬 읽기 | data-pipeline | JustVugg/colibri |
| `multi-fidelity-kriging` | 저충실도 표본 다수 + 고충실도 소수로 자기회귀 다충실도 크리깅(MFK) | surrogate-optimization | SMTorg/smt |
| `multi-fidelity-successive-halving` | 연속 반감(SH)·Hyperband로 적은 예산에서 대부분 탈락 | hyperparameter-optimization | automl/SMAC3 |
| `multi-instance-isolated-sims` | INSTANCE 번호로 도커 네트워크·서브넷·컨테이너 이름을 분리해 병렬 시뮬 | cpu-parallel | JacopoPan/aerial-autonomy-stack |
| `multi-rhs-single-factorization` | 호장법의 두 우변을 한 번의 백슬래시로 같이 풀기 | linear-algebra | ONSAS/ONSAS |
| `multi-round-lbfgs-resample` | L-BFGS 예산을 여러 라운드로 쪼개 라운드마다 배치 재표집·이력 초기화 | gradient-based | PINNeAPPle-Labs/PINNeAPPle |
| `multi-solver-multi-guess-fallback` | 초기값 여러 개 x 풀이기 여러 개 순차 재시도 | convergence-control | turbo-sim/turboflow |
| `multi-tensor-apply` | 여러 텐서 주소·크기를 커널 인자 구조체에 담아(깊이별 최대 110/64/48/36/30개) 하나의 런치로 옵티마이저를 모든 텐서에 적용 | launch-sync | deepspeedai/DeepSpeed |
| `multi-tensor-fused-optimizer-step` | 스칼라 파라미터 업데이트를 multi-tensor-apply 융합 커널(_fused_adamw_) 하나로 | kernel-fusion | microsoft/dion |
| `multifidelity-sample-allocation` | 모델 비용·상관으로 충실도별 표본 수를 최적 배분(MFMC 닫힌 꼴) | problem-structure | nasa/MXMCPy |
| `multipath-packet-spraying` | 한 흐름을 여러 QP(경로)로 쪼개 흩뿌려 단일 경로 혼잡을 피함 | multi-device | uccl-project/uccl |
| `multirate-integer-decimation` | 물리 주기를 제어·카메라 주기의 정수배로 강제하고 나머지 스텝은 건너뜀 | training-loop | jjshoots/PyFlyt |
| `multirate-sensor-update` | 물리 적분 주기와 추정 필터 갱신 주기를 누산기로 분리 | kernel-structure | emircansurucu/missile-guidance-sim |
| `multirate-subsampled-update` | 정수 배수 하위 샘플링으로 다중 주기 이산 갱신 | divergence | e271828e/Flight.jl |
| `multistage-async-copy-pipeline` | num_stages 로 컴파일러 소프트웨어 파이프라이너가 cp.async/TMA 다단 버퍼 생성 | async-pipelining | IST-DASLab/marlin, NVIDIA/cutlass, triton-lang/triton, vllm-project/vllm |
| `multistart-acq-optimization` | 무작위 대량 표본 → 상위 시드에서 L-BFGS-B 다중 시작 | gradient-based | bayesian-optimization/BayesianOptimization |
| `multistart-lhs-hyperparam` | 하이퍼파라미터 최적화를 LHS 다중 시작(n_start)·실패 시 최고 기록 복귀 | warm-start-continuation | SMTorg/smt |
| `muon-orthogonalized-momentum` | 2D 가중치의 모멘텀을 Newton-Schulz/Polar Express 다항식 반복으로 직교화해 갱신(Muon→ANVIL), 같은 모양 행렬은 뱅크로 묶어 배치 처리 | optimizer-design | KellerJordan/modded-nanogpt |
| `native-c-abi-kernels-numpy-reference` | NumPy 구현을 정의로, C 커널을 가속기로 — 버전 붙은 C ABI·ctypes 로딩·컴파일러 없으면 참조로 후퇴 | codegen | PINNeAPPle-Labs/PINNeAPPle |
| `native-kernel-ctypes-offload` | 핫 루프(UVLM·보 솔버)는 C++/Fortran 공유 라이브러리, 파이썬은 ctypes 로 조립만 | cpu-parallel | ImperialCollegeLondon/sharpy |
| `native-segment-tree-per` | 우선순위 리플레이 합/최소 세그먼트 트리를 C++(및 CUDA) 확장으로 | data-pipeline | pytorch/rl |
| `nccl-aligned-bucket-padding` | 파라미터 시작은 64원소 정렬, 버킷 끝은 lcm(DP, 128[, 2^16])로 패딩해 DP 균등 분할과 NCCL 대역폭 확보 | memory-layout | NVIDIA/Megatron-LM |
| `nearest-solution-warm-start` | 가장 가까운 이미 푼 운전점의 해를 초기값으로 | warm-start-continuation | turbo-sim/turboflow |
| `negative-result-ledger` | 실패 원장(기각 이유 + 재개 조건) 유지 | measurement | JustVugg/colibri |
| `neighbor-solution-warm-start` | 이전 탐색 데이터(DataFrame)로 캐시·SMBO 학습 데이터를 웜스타트 | warm-start-continuation | gfo-project/Gradient-Free-Optimizers, jump-dev/MultiObjectiveAlgorithms.jl |
| `nested-order-qr-reuse` | 관측행렬을 QR 한 번 분해, 모든 차수 n 은 R[:n,:n] 앞블록으로 풀기 | linear-algebra | dagghe/pyOMA2 |
| `newton-schulz-orthogonalized-update` | 모멘텀 업데이트를 Newton-Schulz 5차 반복으로 직교화(bf16, SVD 없음) | optimizer-design | KellerJordan/Muon, MoonshotAI/Moonlight |
| `nf4-blockwise-quant` | 정규분포 분위수 4비트 코드북(NF4) 블록별 absmax 양자화 | quantization | bitsandbytes-foundation/bitsandbytes |
| `no-silent-skip-bench` | 필요한 장치가 없거나 설정 실패 시 벤치·테스트가 통과로 둔갑하지 않게 | verification | tangency-labs/fieldcraft |
| `nogc-hot-path` | 핫 경로를 @nogc pure 로 표시해 GC 할당 금지 강제 | memory-layout | PsuAeroacoustics/OpenCOPTER |
| `nonfinite-guard-early-return` | NaN/Inf 에 도달하면 마지막 유한 상태 반환해 무한 반복 방지 | convergence-control | PatWie/CppNumericalSolvers |
| `nonmonotone-linesearch` | 이동평균 기준 비단조 Armijo 선탐색 + 필터 선탐색 | gradient-based | Simple-Robotics/aligator |
| `npu-friendly-tensor-layout` | 가속기 선호 배치로 변환 — (B,S,C)를 (B,C,1,S)로, Linear를 1x1 Conv2d로 | memory-layout | apple-aiml-research/ml-ane-transformers |
| `nsga2-dedup-front-cap` | NSGA-II 에서 설계벡터 중복 제거 후 정렬 + 1전선 점유 상한(기본 0.5 N_pop)으로 다양성 붕괴 방지 | multi-objective | sandialabs/oso-airfoils |
| `numa-first-touch` | CPU 다중 스레드에서 배열을 쓸 스레드가 먼저 초기화(first-touch) | cpu-parallel | mberto79/XCALibre.jl |
| `numa-interleave-bandwidth` | 상주 가중치를 NUMA 노드에 인터리브해 메모리 컨트롤러 둘 다 사용 | cpu-parallel | JustVugg/colibri |
| `numba-jit-enumeration` | 조합 열거·검증 루프를 numba njit(parallel)로 컴파일하고 사전 워밍업 | jit-compilation | jbussemaker/adsg-core |
| `numba-njit-hot-helpers` | 작은 핫 수식(추력·토크, 회전행렬)만 numba njit 정적 함수로 분리 | jit-compilation | jjshoots/PyFlyt |
| `numpy-inference-no-framework` | 학습은 PyTorch, 추론은 npz 가중치 + 순수 NumPy(의존성 제거) | data-pipeline | peterdsharpe/NeuralFoil |
| `nvls-multimem-reduce` | NVSwitch 멀티캐스트 multimem.ld_reduce 로 스위치에서 감산(NVLS) | communication-overlap | NVIDIA/nccl |
| `object-memory-pool` | 고정 크기 요소 메모리 풀 | memory-layout | DLR-AMR/t8code |
| `objective-memo-cache` | 평가한 점을 해시 키 캐시로 재평가 방지 | memory-layout | JuliaControl/ModelPredictiveControl.jl, bayesian-optimization/BayesianOptimization, mdolab/pyoptsparse |
| `occupancy-sized-launch` | 커널 occupancy(최소 grid)에서 world당 스레드 수를 계산(6 waves, 워프 정렬) | registers-occupancy | google-deepmind/mujoco_warp |
| `occupancy-sized-persistent-grid` | 사전 컴파일로 레지스터·공유메모리 사용량을 읽어 occupancy 를 계산하고 그리드를 SM×occupancy 로 고정 | registers-occupancy | triton-lang/triton |
| `odd-substep-double-buffer-guard` | 이중 버퍼 상태를 홀수 하위스텝으로 캡처하면 매 재생이 낡은 버퍼에서 시작 → 마지막에 assign 또는 짝수 강제 | launch-sync | newton-physics/newton |
| `offline-artifact-disk-cache` | 대리모델 학습 데이터를 pickle 로 디스크 캐시 | data-pipeline | leadsgroup/RCAIDE_LEADS |
| `offline-grid-surrogate` | 비싼 해석을 격자에서 미리 돌려 보간 대리모델로 대체 | model-reduction | leadsgroup/RCAIDE_LEADS |
| `offline-memory-plan` | 호스트에서 계산한 텐서 오프셋을 모델 메타데이터·C 구조체로 넣어 런타임 플래너 제거 | memory-saving | tensorflow/tflite-micro |
| `offline-online-projection` | 파라미터 아핀 분해 연산자를 기저에 미리 투영(오프라인)해 온라인은 작은 밀집 계산만 | model-reduction | pymor/pymor |
| `offline-operator-precompute` | 분해(QR/LU)와 평가 행렬을 초기화 때 미리 계산, 매 스텝은 적용만 | linear-algebra | precice/precice |
| `offline-weight-prepack-mma-layout` | 양자화 가중치·스케일을 텐서코어 조각(fragment) 순서로 오프라인 재배열 | memory-layout | IST-DASLab/marlin |
| `offline-weight-repack` | 가중치를 커널 fragment·텐서코어 레지스터 순서로 미리 재배치해 저장 | memory-layout | ARM-software/CMSIS-NN, Tencent/ncnn, vllm-project/vllm |
| `offthread-native-call` | 긴 네이티브 시뮬 호출을 libuv 작업 스레드로(이벤트 루프 비차단) | cpu-parallel | radarsimx/radarsimapp |
| `omp-scaling-sweep` | OMP_NUM_THREADS 별 하위 프로세스로 실제 병렬 이득 분리 | diagnose | radarsimx/radarsimpy |
| `on-demand-trace-trigger` | 실행 중 작업에 설정 파일·데몬으로 추적을 원격 촉발 | diagnose | pytorch/kineto |
| `online-softmax-flash-tiling` | 온라인 softmax(행 최대·합 누적 재스케일) 로 QK^T 를 HBM 에 쓰지 않는 타일 어텐션, exp2+log2e 스케일 | attention-kernels | triton-lang/triton |
| `ood-confidence-mahalanobis` | 학습 입력분포 마할라노비스 거리로 신뢰도 출력 보정 | verification | peterdsharpe/NeuralFoil |
| `openmp-dynamic-schedule` | 루프마다 상호작용 목록 길이가 달라 OpenMP schedule(dynamic) + 스레드별 임시 목록 | cpu-parallel | OpenVSP/OpenVSP |
| `opt-merge-requires-benchmark` | 최적화 커널은 측정 가능한 벤치 개선을 문서로 보여야 병합, 참조 커널은 일부러 단순 유지 | measurement | tensorflow/tflite-micro |
| `optimal-hard-threshold-rank` | SVHT(Gavish–Donoho)로 SVD 랭크 자동 결정 | convergence-control | PyDMD/PyDMD, mathLab/EZyRB |
| `optimizer-comm-schedule-overlap` | 옵티마이저 step 안에서 뱅크별 reduce_scatter → 갱신 → all_gather 순서를 명시적으로 짜고 희소 행 교환을 그 사이에 끼워 통신 겹침 | communication-overlap | KellerJordan/modded-nanogpt |
| `optional-jit-backend` | numpy/numba/JAX 백엔드 런타임 선택, numba njit(cache=True, parallel=True) 지연 컴파일, JAX 커널은 lru_cache | jit-compilation | SMTorg/smt |
| `out-of-process-sampling` | 대상 프로세스 메모리를 외부에서 읽어 스택 샘플링(계측 코드 없이) | diagnose | benfred/py-spy |
| `output-variable-subset` | 필요한 출력 변수만 솔버 안에서 계산·저장, 긴 실험은 구간 처음·끝만 저장(store_first_last) | data-pipeline | pybamm-team/PyBaMM |
| `overlap-cpu-schedule-gpu-forward` | GPU 가 배치 N 을 도는 동안 CPU 가 배치 N+1 을 스케줄, 다음 입력 토큰은 GPU 버퍼(FutureMap)에서 직접 가져옴 | async-pipelining | sgl-project/sglang |
| `overlapping-tail-copy` | 꼬리 바이트를 앞·뒤에서 겹치는 두 번의 넓은 적재·저장으로 처리(바이트 루프 제거) | simd-intrinsics | openucx/ucx |
| `pad-strides-to-alignment` | 텐서 스트라이드·matmul 차원을 128바이트·텐서코어 배수로 패딩 | memory-layout | pytorch/pytorch |
| `pad-to-multiple-bound-shapes` | 시퀀스 길이를 128 배수로 패딩해 커널·캐시 형상 수 제한 | memory-layout | huggingface/trl |
| `padded-shape-bucket-cudagraph` | 배치 크기를 미리 정한 버킷으로 패딩해 버킷별 CUDA Graph 재생(FULL/PIECEWISE) | launch-sync | sgl-project/sglang, vllm-project/vllm |
| `padding-free-varlen-batch` | 배치를 하나의 평탄 시퀀스로 이어붙이고 cu_seqlens 로 경계 전달 | scheduling-batching | huggingface/trl |
| `paged-kv-cache` | KV 캐시를 고정 크기 블록으로 쪼개고 블록 테이블로 간접 참조(PagedAttention) | kv-cache | vllm-project/vllm |
| `paged-optimizer-unified-memory` | 옵티마이저 상태를 cudaMallocManaged 통합 메모리에 두고 필요 시 prefetch | memory-saving | bitsandbytes-foundation/bitsandbytes |
| `paired-alternating-ab-bench` | 변형을 별도 프로세스로 교대 실행해 중앙값 비교 | measurement | anomalyco/rune, tangency-labs/fieldcraft |
| `paired-explicit-rk` | 안정성 다항식 최적화로 만든 PERK(쌍 명시 RK) 다중률 적분 | algo-selection | trixi-framework/Trixi.jl |
| `pairwise-broadcast-interactions` | 다중 에이전트 상호 판정(거리·각도·명중)을 [n,n] 브로드캐스트 한 번으로 | vectorization | jjshoots/PyFlyt |
| `panoc-lbfgs-forward-backward` | 사영이 쉬운 제약 위에서 전진-후진 고정점 잔차에 L-BFGS 방향 + 선탐색(PANOC) | gradient-based | alphaville/optimization-engine |
| `parallel-fd-gradient` | 유한차분·복소스텝 기울기를 설계변수 라운드로빈으로 MPI 분할 | differentiation | mdolab/pyoptsparse |
| `parallel-input-sets-bit-identical` | 입력 파라미터 집합 여러 개를 rayon 풀로 병렬 풀이, 직렬 루프와 비트 동일 | cpu-parallel | pybamm-team/PyBaMM |
| `parallel-mode-availability-check` | 다중 프로세스 실행 가능·유리 여부를 환경으로 자동 판정, 기본은 비활성 | cpu-parallel | WassimTenachi/PhySO |
| `parallel-population-evaluation` | ask-tell 로 한 세대 후보를 프로세스 풀에서 동시 평가 | cpu-parallel | CMA-ES/pycma |
| `parallel-tree-predict` | 랜덤 포레스트 트리별 예측을 스레드 병렬(sharedmem)로 | cpu-parallel | automl/SMAC3 |
| `param-sweep-warm-start` | 파라미터 스윕에서 직전 해로 다음 풀이 웜스타트(연속법) | warm-start-continuation | peterdsharpe/AeroSandbox |
| `parity-assert-before-bench` | 속도 비교 전 컴파일판·GPU판이 일반판과 출력·기울기가 같은지 assert | verification | clementdumeril/WingJEPA, toeverything/AFFiNE |
| `partial-convergence-acceptance` | 최대 반복에서 잔차 대부분이 공력 상태에 있으면 부분 수렴으로 인정하고 진행(선택) | convergence-control | luizpancini/AeroBeams.jl |
| `partial-eigensolve-subset` | 필요한 모드만 부분 고유해(subset_by_index/value) | linear-algebra | sandialabs/sdynpy |
| `partition-of-unity-localization` | 전역 RBF 보간을 겹치는 지역 클러스터로 분할(분할단위) 후 가중 합성 | problem-structure | precice/precice |
| `patch-based-inference` | 메모리 많이 쓰는 앞 단계를 공간 패치 단위로 실행(수용 영역만큼 겹쳐 재계산) | memory-saving | mit-han-lab/tinyengine |
| `paused-lockstep-multistep` | 시뮬을 일시정지 상태로 두고 RL 스텝마다 WorldControl multi_step N 물리스텝 진행 | training-loop | JacopoPan/aerial-autonomy-stack |
| `peak-relative-tolerance` | 원소별 비교 대신 기대 신호 피크 대비 상대 오차 허용 | verification | EL4CTEO/fast-anything, radarsimx/radarsimpy |
| `pem-kalman-residual-sysid` | 칼만 필터 혁신을 잔차로 쓰는 예측오차법(PEM) | problem-structure | JuliaControl/ControlSystemIdentification.jl, PineTreeLabs/archimedes |
| `per-arch-measured-tile-table` | GPU 세대(compute capability)별 실측 블록 크기·워프 수 표 | autotuning | unslothai/unsloth |
| `per-call-speed-enable-guard` | verify 가 호출당 시간을 재고 Rust 가 느리면 enable 거부(--force 만 우회) | measurement | EL4CTEO/fast-anything |
| `per-head-attention-chunking` | 다중 헤드 어텐션을 헤드별 einsum으로 쪼개 큰 중간 텐서를 작은 조각으로 | memory-saving | apple-aiml-research/ml-ane-transformers |
| `per-node-parallel-derivatives` | 지평선 노드별 동역학·비용·미분 계산을 스레드 병렬(parallelFor), 비용 합은 omp simd reduction | cpu-parallel | loco-3d/crocoddyl |
| `per-observable-update-interval` | 관측별 update_interval·delay·buffer_size 로 하위 스텝 중 필요한 시점에만 관측 계산 | training-loop | google-deepmind/dm_control |
| `per-thread-duplicate-accumulator` | 스레드별 du 복제본에 누적 후 합산(원자 연산 없는 scatter) | cpu-parallel | SciML/FiniteVolumeMethod.jl |
| `per-thread-lockfree-event-queue` | 계측 이벤트를 스레드별 토큰의 무잠금 큐 슬롯에 직접 쓰고 tail만 release로 갱신 | diagnose | wolfpld/tracy |
| `per-thread-model-data-pool` | 스레드마다 Model/Data 사본을 둔 풀 + OpenMP static 배치 분배 | cpu-parallel | stack-of-tasks/pinocchio |
| `per-thread-scratch-buffers` | 스레드별 작업 버퍼 사전 할당(maxthreadid 개) | memory-layout | trixi-framework/Trixi.jl |
| `per-token-per-channel-absmax-scaling` | 활성은 토큰별(행), 가중치는 출력 채널별 absmax 대칭 스케일 — INT8 GEMM 바깥에서 행·열 스케일로 복원 | quantization | mit-han-lab/smoothquant |
| `perf-budget-gate` | gate-settings.json 의 함수별 max_times_original·max_ms 예산을 같은 이식 버전의 마지막 bench 결과로 gate 에서 검사 | measurement | erkamyaman/rust-anything |
| `periodic-lock-yield` | 긴 탐색 중 2 s 마다 전역 락을 내려 RPC 처리 | cpu-parallel | SchedMD/slurm |
| `persistent-backend-parameter-update` | 재풀이 시 모델·솔버를 재구성하지 않고 MOI.Parameter 값만 갱신(지속 백엔드) | warm-start-continuation | infiniteopt/InfiniteOpt.jl |
| `persistent-compilation-cache` | 디스크 영속 컴파일 캐시(+XLA 퓨전별 오토튠 캐시) | jit-compilation | jax-ml/jax |
| `persistent-disk-result-cache` | 입력 설정 해시 키로 비싼 중간 결과를 디스크(pickle)에 캐시, 버전 문자열로 무효화 | data-pipeline | jbussemaker/adsg-core, pymor/pymor |
| `persistent-megakernel-taskgraph` | 지속형 메가커널 + 장치 태스크 그래프 스케줄러 | kernel-structure | shacklettbp/madrona |
| `persistent-reduction` | 짧은 축소는 한 블록이 축소 축 전체를 레지스터에 올려 루프 없이 한 번에(다중 변형 런타임 선택) | kernel-structure | pytorch/pytorch |
| `persistent-shared-eval-store` | SQLite(WAL) 영속 캐시로 프로세스 간 공유·재시작 이어하기, Manager DictProxy 공유 | data-pipeline | gfo-project/Gradient-Free-Optimizers |
| `persistent-subproblem-modify-rhs` | 부분문제 제약을 한 번만 추가하고 우변만 바꿔 재사용 | warm-start-continuation | jump-dev/MultiObjectiveAlgorithms.jl |
| `persistent-tile-scheduler` | SM 수만큼 지속 CTA 를 띄우고 타일 스케줄러가 출력 타일을 순회 배정(클러스터·래스터 스위즐) | kernel-structure | NVIDIA/cutlass |
| `perturbed-retry-on-nonconvergence` | 미수렴 점을 Re 1% 낮춰 재시도, 이상치 검출 | convergence-control | jxjo/Xoptfoil2 |
| `physical-sanity-early-abort` | 최대 속도가 자유류의 10배를 넘으면 비물리 해로 판정(시작 과도 구간 이후에만) | convergence-control | OwenTWebb/slipstream |
| `physics-divergence-guard` | MuJoCo 경고(발산)를 예외로 바꾸고 리셋 실패 시 재시도 | verification | google-deepmind/dm_control |
| `pi-step-controller` | PI/PID 스텝 크기 제어(직전 오차 기억, 차수로 지수 스케일) | convergence-control | SciML/OrdinaryDiffEq.jl |
| `pi-step-controller-learned-dtmax` | PI 오차 제어 + 거부 이력으로 안정 dt 상한을 학습(탐침·후퇴) | convergence-control | PyFR/PyFR |
| `pi-stepsize-controller` | 시간 클리핑 PI 스텝 크기 제어기(safety 0.95, factor 0.2~10, 지수 0.3/0.4) | convergence-control | pnkraemer/probdiffeq |
| `picard-then-newton` | Picard 몇 번 후 Newton 으로 전환 + 완화 계수 스케줄 | warm-start-continuation | precise-simulation/featool-multiphysics |
| `pid-adaptive-dt` | 발산 오차 기반 PID 시간 간격 제어 + 비유한 시 dt 절반(lax.cond) | convergence-control | arriemeijer-creator/AeroJAX |
| `pin-gain-with-test` | 성능 개선은 전후 수치로 증명하고 고정 가능한 수치(상한·인코딩 횟수·캡)는 코드 옆 테스트로 박기 | measurement | M-BSquared/CorvusGCS |
| `pin-threads-same-core-type` | 병렬 벤치는 같은 코어 종류(P/E)에, 코어당 스레드 1개로 고정 | measurement | Simple-Robotics/aligator, stack-of-tasks/pinocchio |
| `pinned-host-staging` | CPU 환경 관측·행동·보상 버퍼를 cudaHostAlloc 고정 메모리로 두고 비동기 복사 | data-pipeline | PufferAI/PufferLib |
| `pinned-ring-async-h2d` | 페이지 고정 호스트 슬롯 16개 링 + 슬롯별 이벤트로 배치 H2D를 진짜 비동기 DMA로 | data-pipeline | KellerJordan/modded-nanogpt |
| `pipeline-output-pseudo-free` | 다음 단계로 보낸 출력 텐서의 .data를 1원소로 바꿔 메모리 해제하고, C++ autograd 엔진을 직접 호출해 shape 검사 우회 | memory-saving | NVIDIA/Megatron-LM |
| `pivoted-qr-greedy-selection` | 열 피벗 QR 한 번으로 센서(행) 순위를 탐욕 선택 | algo-selection | dynamicslab/pysensors |
| `pls-projected-kriging` | KPLS — PLS 주성분 몇 개로 상관 길이 하이퍼파라미터 수를 d→n_comp 로 축소 | model-reduction | SMTorg/smt |
| `pluggable-parallel-eval-backend` | 함수 평가 병렬 백엔드(joblib·futures·mpire)를 프로토콜로 교체 | cpu-parallel | sandialabs/pyapprox |
| `pod-interpolation-rom` | 스냅숏 POD + 계수 보간(RBF/GPR/ANN)으로 비침투 대리모델 | model-reduction | mathLab/EZyRB |
| `pod-observation-compression` | 고차원 센서 관측을 POD(SVD) 몇 모드(설정 2개)로 투영해 대리 동역학·정책 입력으로 | model-reduction | nzolman/SINDy-RL_3DAirfoil |
| `point-octree-neighbor-query` | 점 옥트리로 삽입 후보 근접 거리 검사 | algo-selection | MmgTools/mmg |
| `polar-express-per-iteration-coefficients` | 반복마다 다른 최적 다항 계수(Polar Express)로 같은 반복 수에서 더 정확한 직교화 | convergence-control | NVIDIA-NeMo/Emerging-Optimizers, microsoft/dion |
| `policy-lag-mask` | 오래된 정책 버전 샘플은 valids 마스크로 손실에서 제외 + V-trace 보정 | training-loop | alex-petrenko/sample-factory |
| `polyfit-approx-function` | 비싼 함수를 구간 다항식 근사로 코드 생성 | precision | PyFR/PyFR |
| `population-based-training` | ray tune PBT 로 Dyna 학습 하이퍼파라미터를 학습 중 탐색 | hyperparameter-optimization | nzolman/sindy-rl |
| `portability-blockers` | 핫스팟마다 I/O·난수·전역 상태·엔트리 스크립트 소재 등 이식 차단 사유를 붙이고 헬퍼의 차단 사유를 호출자에 전파 | diagnose | EL4CTEO/fast-anything |
| `post-quant-finetune-continuous-params` | 양자화로 고정된 코드 외의 연속 파라미터(부호 벡터·스케일·정규화)를 층 단위 → 종단 순으로 미세조정해 층간 상호작용 보정 | quantization | Cornell-RelaxML/quip-sharp |
| `preallocated-decimated-logging` | 시뮬레이션 전 로그 버퍼 사전 할당 및 간격 축소 기록 | data-pipeline | emircansurucu/missile-guidance-sim |
| `preallocated-derivative-buffer` | 미분 벡터 버퍼를 첫 호출에 만들고 이후 슬라이스에 제자리 기록 | memory-layout | upb-lea/gym-electric-motor |
| `precision-aware-tolerance` | float32 반복해의 잔차 바닥을 고려한 허용오차·정체 판정 | convergence-control | LuoXueling/MechFoundry |
| `precompile-workload` | 비강성(Tsit5)·강성(Rodas5P, Robertson) 대표 풀이를 사전 컴파일 | jit-compilation | JuliaControl/ModelPredictiveControl.jl, SciML/DifferentialEquations.jl, SciML/FiniteVolumeMethod1D.jl, SciML/ModelingToolkit.jl, SciML/Optimization.jl |
| `precomputed-aic-linear-correction` | VLM 영향계수 행렬(AIC)을 초기화 때 한 번 계산하고 옆미끄럼은 ±1° 차분 보정량을 선형 가산 | model-reduction | iff-gsc/LADAC |
| `precomputed-airfoil-maps` | 2D 익형 공력을 사전 계산 맵에서 보간(점성 결합) | memory-layout | iff-gsc/LADAC |
| `preconditioned-two-loop-center` | Hessian 대각 전처리는 two-loop 의 중심(H0)에만 적용, 없으면 gamma 스케일 | gradient-based | PatWie/CppNumericalSolvers |
| `preconditioner-reuse-rebuild-threshold` | AMG 계층을 재사용하다 반복 수가 문턱을 넘으면 재구축 | warm-start-continuation | LuoXueling/MechFoundry |
| `prefix-cache-block-hash` | 블록 내용+부모 블록 해시 체인으로 접두사 KV 재사용, 참조 수 0 블록은 LRU 퇴출 후보 | kv-cache | vllm-project/vllm |
| `prefix-scan-vectorization` | 순차 재귀를 누적 XOR(scan) 한 번으로 벡터화 | vectorization | the-dual-space/pysampling |
| `prefix-trie-packing` | 공통 접두사를 가진 롤아웃들을 트라이로 접어 공유 토큰은 한 번만 순전파(트리 어텐션) | scheduling-batching | huggingface/trl |
| `preflight-memory-budget` | 할당 전에 필요 메모리를 배열 단위로 계산해 상한·기계 한도와 비교, 거부 메시지에 바꿀 것 제시 | memory-layout | tangency-labs/fieldcraft |
| `prior-regularized-reconstruction` | 특이값 사전분포 + 잡음으로 정칙화한 복원 | linear-algebra | dynamicslab/pysensors |
| `problem-class-algorithm-dispatch` | 문제 유형(목적 수, 이산/연속)별 알고리즘 적용표 | algo-selection | SciML/DifferentialEquations.jl, jump-dev/MultiObjectiveAlgorithms.jl |
| `problem-size-resource-request` | 현재 메시 정점 수 / 코어당 정점 수로 계산 노드 수를 자동 요청 | cpu-parallel | nasa/pyrefine |
| `process-pool-episode-parallel` | 독립 시뮬레이션을 multiprocessing.Pool 로 코어마다 분산(+ torch 스레드 1개) | cpu-parallel | spencerfolk/rotorpy |
| `profiler-warmup-active-window` | 워밍업 구간(시간·이터) 뒤 짧은 활성 창만 기록, 시작 이터 반올림으로 랭크 정렬 | measurement | pytorch/kineto |
| `programmatic-dependent-launch` | PDL(griddepcontrol / cudaGridDependencySynchronize)로 앞 커널 꼬리와 다음 커널 프롤로그를 겹침 | launch-sync | NVIDIA/TensorRT-LLM |
| `pseudo-lidar-analytic` | 레이캐스트 대신 물체 위치로 각도 빈에 '가까움' 값을 해석적으로 채우는 의사 라이다(기본), 자연 라이다(mj_ray)는 선택 | model-reduction | PKU-Alignment/safety-gymnasium |
| `pseudospectral-mission-discretization` | 체비쇼프 미분·적분 행렬로 구간 전체를 대수 방정식화 | problem-structure | leadsgroup/RCAIDE_LEADS |
| `qr-reorthonormalized-lyapunov` | 접선 공간을 매 스텝 QR 로 재직교화하고 R 대각 로그 누적(리아푸노프 스펙트럼) | problem-structure | JuliaDynamics/DynamicalSystems.jl |
| `quasi-newton-coupling-reuse` | 고정점 결합 반복을 IQN-ILS 준뉴턴 + 과거 시간창 열 재사용 + QR 필터로 가속 | warm-start-continuation | precice/precice |
| `quaternion-norm-control` | 비단위 쿼터니언 적분용 정규화 제어 항 c_q | precision | nasa/simupy-flight |
| `r-only-qr-compression` | 긴 데이터 Hankel 을 R 인자만 계산(mode="r")해 압축 | linear-algebra | dagghe/pyOMA2 |
| `racing-intensification` | 경주(racing) — 도전자를 N=1,2,4… 인스턴스/시드로 두 배씩 늘리며 incumbent와 비교 | hyperparameter-optimization | automl/SMAC3 |
| `radix-tree-prefix-cache` | 토큰 열을 기수 트리 키로 KV 페이지를 공유, 노드 분할·lock_ref·정책별 퇴출(LRU/LFU/FIFO) | kv-cache | sgl-project/sglang |
| `randomized-svd-auto-switch` | 복잡도 추정으로 무작위 SVD 를 자동 선택 | linear-algebra | mathLab/ATHENA |
| `randomized-svd-basis` | 무작위 범위 탐색(멱반복 옵션)으로 저랭크 기저 | model-reduction | dynamicslab/pysensors, pymor/pymor |
| `randomized-svd-power-iteration` | 오버샘플링 + 거듭제곱 반복 q회의 병렬 무작위 SVD로 r개 모드만 계산 | model-reduction | ArnauMiro/pyLowOrder |
| `randomized-svd-subspace-iteration` | 무작위 QB 분해(RQB) + 거듭제곱 반복 / 무작위 압축 DMD | linear-algebra | PyDMD/PyDMD, mathLab/EZyRB |
| `rank-grouped-scatter-add` | 반복 인덱스 금지 DSL에서 같은 위치 항목을 순위별로 묶어 몇 번의 set으로 조립 | memory-layout | LSDOlab/aframe |
| `rank-revealing-pivot-threshold` | 피벗 QR 의 수치 랭크 판정을 1e-6×최대피벗으로 엄격히 | convergence-control | precice/precice |
| `recorded-call-replay-parity` | 원본을 생성 입력+실제 호출로 돌려 결과·예외·변경된 인자·stdout 을 cases.jsonl 로 기록하고 이식본에 재생해 대조 | verification | EL4CTEO/fast-anything, erkamyaman/rust-anything |
| `recoverable-hot-reload-loop` | 오류를 삼키고 프레임을 건너뛰는 실시간 수정 루프 | training-loop | nasa/Mirage.jl |
| `reduced-newton-gibbs-minimization` | Gibbs 최소화를 원소 라그랑주 승수로 축약한 Newton(로그 변수·이완·대칭 linsolve)으로 풀이 | gradient-based | CombustionToolbox/combustion_toolbox |
| `reduction-launch-heuristics` | 축소 블록·워프 수를 크기 힌트에서 계산(스레드당 최소 8원소, r>8192면 최대 32워프) | registers-occupancy | pytorch/pytorch |
| `reference-convergence-points` | 배치 크기별 다중 시드 기준 수렴점(RCP) 로그로 제출 수렴 속도의 정상 범위 판정 | verification | mlcommons/training |
| `regcap-from-target-occupancy` | 목표 블록 수에서 레지스터 상한을 계산해 -maxrregcount와 __launch_bounds__에 박기 | registers-occupancy | shacklettbp/madrona |
| `regex-validated-bulk-numeric-parse` | 정규식으로 숫자 블록만 검증한 뒤 np.fromstring/np.frombuffer 로 일괄 변환 | data-pipeline | gerlero/foamlib |
| `region-atlas-lowrank-table` | 정의역을 해석적 경계로 영역 분할 후 영역별 표를 저랭크 SVD(r=20) + 모드별 3차 Hermite로 압축, 특이 패치만 원 모델로 | model-reduction | CoolProp/CoolProp |
| `register-blocked-microkernel` | 누산기로 벡터 레지스터 파일을 거의 다 채우는 MRxNR 마이크로커널(외적형 lane FMA) | simd-intrinsics | Tencent/ncnn, alibaba/MNN, pytorch/pytorch |
| `register-blocked-outer-product-gemm` | 스레드마다 BM×BN 출력 부분 타일을 레지스터에 두고 K 를 따라 외적 누적, 부분 타일 크기를 활용률 75%·연산 강도로 컴파일 시 선택 | cache-blocking | NVIDIA/warp |
| `register-tiled-cholesky` | 레인 16/32개 레지스터 타일로 블록 left-looking Cholesky, 공유메모리에 하삼각만 압축 저장 | linear-algebra | Genesis-Embodied-AI/Genesis |
| `registration-cache-lru` | RDMA 메모리 등록(핀·키 발급)을 구간 트리 + LRU 등록 캐시로 재사용 | memory-layout | openucx/ucx |
| `relative-curvature-guard` | L-BFGS 쌍 채택을 s·y > eps·\|s\|·\|y\| 상대 기준으로(절대·과격한 cautious 기준 폐기) | gradient-based | PatWie/CppNumericalSolvers |
| `relative-loss-balancing` | 다항 손실 가중 자동화(ReLoBRaLo·SoftAdapt·LR annealing·증강 라그랑주·PCGrad) | training-loop | PINNeAPPle-Labs/PINNeAPPle |
| `release-build-type-for-generated-code` | 생성 C 코드를 Debug 대신 Release(Ninja+clang)로 빌드 | codegen | meco-group/CCTA-impact-2026 |
| `remat-policy` | jax.checkpoint 정책으로 저장/재계산/CPU 오프로드 선택 | memory-saving | jax-ml/jax |
| `rematerialize-to-peak-memory` | 살아 있는 값 총량(최대 메모리)이 한도를 넘으면 값을 저장 대신 사용 직전 재계산 | memory-saving | openxla/xla |
| `render-thread-decoupling` | 물리 스텝과 렌더(GUI·오프스크린 카메라)를 별도 스레드로 분리, 데이터 뮤텍스 + 이진 세마포어로 프레임 요청 동기화 | async-pipelining | mathworks-robotics/mujoco-simulink-blockset |
| `rendezvous-zero-copy` | eager 임계값 위로는 RTS/RTR 핸드셰이크 후 원격 GET/PUT 제로카피, 같은 주소 공간이면 직접 포인터 복사 | data-pipeline | openucx/ucx |
| `replicate-before-expand` | 한 world 를 만들고 메시 근사·SDF 를 먼저 한 뒤 replicate 로 복제(공유) | memory-layout | newton-physics/newton |
| `replicate-global-parameter-per-stage` | 전역 변수(최종 시간 T)를 단계마다 복제하고 T_{k+1}=T_k 등식으로 묶기 | problem-structure | jgillis/fatrop_demo |
| `replicated-smem-table-bank-conflict` | 공유메모리 조회표를 레인 수만큼 복제 + 257 폭 패딩으로 뱅크 충돌 회피 | memory-layout | bitsandbytes-foundation/bitsandbytes |
| `reset-from-buffer` | 대리 환경 리셋 초기상태를 실제 데이터 버퍼에서 무작위 추출 | training-loop | nzolman/sindy-rl |
| `residual-adaptive-collocation` | 잔차 제곱 비례 확률 + 균등 혼합으로 배치점 재표집(RAR) | training-loop | PINNeAPPle-Labs/PINNeAPPle |
| `residual-adaptive-resampling` | 잔차 큰 점은 남기고 나머지는 새로 뽑는 R3 콜로케이션 재표본(개수 고정) | training-loop | PINA-org/PINA |
| `residual-riesz-error-estimate` | 잔차를 축소 공간에 투영한 오프라인 오차추정(ResidualReductor) | model-reduction | pymor/pymor |
| `restart-from-population-folder` | 평가마다 폴더·CSV 기록, 재시작 파일에서 최적 개체로 재개 | data-pipeline | nasa/GlennOPT |
| `restart-increasing-population` | IPOP/BIPOP 재시작(인구 2배씩) | gradient-free | CMA-ES/pycma |
| `reuse-linesearch-evaluation` | 라인서치 마지막 평가의 (값, 기울기)를 다음 반복 상태로 그대로 사용 | training-loop | PatWie/CppNumericalSolvers |
| `reversible-marked-block-swap` | 원본 모듈 끝에 표시 블록을 덧붙여 함수를 교체, disable 은 바이트 단위 원복(BOM 보존), FAST_ANYTHING_DISABLE=1 로 1회 원본 실행 | verification | EL4CTEO/fast-anything, erkamyaman/rust-anything |
| `ring-allreduce-bandwidth-optimal` | 링 all-reduce(reduce-scatter + all-gather)로 랭크 수와 무관하게 2(n-1)/n 바이트만 전송 | parallelism-data | NVIDIA/nccl |
| `risk-seeking-elite-policy-gradient` | 배치 상위 risk_factor 분위 엘리트만으로 정책경사(위험추구 PG) | optimizer-design | WassimTenachi/PhySO |
| `rollout-length-curriculum` | 학습 롤아웃 길이 T 를 선형으로 늘리는 커리큘럼(T → T-max, curriculum-frac 지점에 도달) | training-loop | clementdumeril/WingJEPA |
| `rollout-sleep-offload` | 학습 단계 동안 생성 엔진(vLLM) 가중치·KV 캐시를 CPU 로 재우고 생성 직전 깨우기 | memory-saving | huggingface/trl |
| `roofline-analysis` | 프로파일의 유용 FLOP·바이트 합으로 커널별 루프라인 위치 계산 | diagnose | triton-lang/triton |
| `roofline-cost-model` | 커널 시간 = 첫 읽기(DRAM)+재읽기(캐시 크기에 따라 L2 2.5배·L1 8배)+쓰기, 연산시간과 95% 겹침 가정 + 발사 1µs | diagnose | openxla/xla |
| `round-robin-param-compute-allgather` | 행렬 단위 업데이트 계산을 랭크별 라운드로빈 분담 후 all_gather | parallelism-data | KellerJordan/Muon, NVIDIA-NeMo/Emerging-Optimizers |
| `rslora-rank-stable-scaling` | 랭크 안정 스케일링 alpha/sqrt(r) | optimizer-design | huggingface/peft |
| `rtf-zero-unthrottled` | 실시간 배수 0 이면 스텝 간 대기 없이 최대 속도 | training-loop | gazebosim/gz-sim |
| `running-stats-delta-merge` | 관측 정규화 통계를 랭크 간 '지난 병합 이후 모멘트 델타' 만 all_reduce 로 합산(FP64 버퍼) | multi-device | Denys88/rl_games |
| `same-autocast-rollout-update` | 롤아웃 추론과 업데이트에 같은 autocast 를 써 PPO 비율 잡음 방지, 기본은 TF32 | low-precision-training | Denys88/rl_games |
| `same-input-eval-cache` | 입력이 같으면 Nexus 재평가 생략 | memory-layout | leadsgroup/RCAIDE_LEADS, turbo-sim/pysolver_view, turbo-sim/turboflow |
| `save-rstd-recompute-norm` | RMSNorm 은 행당 역표준편차 스칼라만 저장하고 역전파에서 정규화 값 재계산 | memory-saving | unslothai/unsloth |
| `scalar-expression-graph-sx` | 스칼라 기호(SX) 그래프로 스칼라 위주 연산 가속 | jit-compilation | PineTreeLabs/archimedes |
| `scalar-input-complex-step` | 스칼라 입력만 복소스텝 편미분, 나머지는 해석적 | differentiation | mdolab/OpenAeroStruct |
| `scalar-residual-bracketed-root` | 연립 유도계수 반복 대신 유입각 φ 1변수 잔차로 재정식화, 사분면 순서대로 괄호 찾고 Brent로 근 찾기(수렴 보장) | algo-selection | byuflowlab/CCBlade.jl |
| `scaled-eps-jitter` | (10+n)·eps 대각 지터를 항상 더해 Cholesky 안정화 | precision | the-dual-space/pysurrogate |
| `scan-fold-constant-graph` | 루프를 fold 노드 하나로 — 길이와 무관한 고정 크기 그래프 | jit-compilation | PineTreeLabs/archimedes |
| `scan-rollout-compile-time` | 파이썬 for 루프 언롤 대신 jax.lax.scan 으로 롤아웃·GAE·에폭·미니배치를 감싸 컴파일 시간 축소 | jit-compilation | vwxyzjn/cleanrl |
| `scan-unroll` | lax.scan unroll 인자로 루프 본문 펼치기 | kernel-structure | jax-ml/jax |
| `scc-block-nonlinear-solve` | 비선형계를 강연결성분(SCC) 블록으로 쪼개 순차 풀이 | problem-structure | SciML/ModelingToolkit.jl |
| `scheduling-only-autotune` | 품질 무관 스케줄링 손잡이만 결정론적 재생으로 자동 튜닝 | measurement | JustVugg/colibri |
| `schur-complement-parallel-solve` | 프로세서 내부 자유도를 지우고 경계 Schur 보수만 전역으로 푸는 병렬 직접 풀이·다중격자 | linear-algebra | smdogroup/tacs |
| `scratch-object-reuse` | 핫루프 임시 객체 재사용(가변 좌표) | memory-layout | openrocket/openrocket |
| `scratch-pool-reuse` | GIL 해제 후 동시 호출마다 스크래치 버퍼를 풀에서 빌려 쓰고 반납(정상 상태 무할당) | memory-layout | pybamm-team/PyBaMM |
| `screen-then-polish-multistart` | 넓게 표본→싼 목적값만으로 선별→상위 몇 개만 기울기 하강 | gradient-based | the-dual-space/pysurrogate |
| `search-direction-heuristic` | 운전 조건(Vx, Vy 부호)에 따라 사분면 탐색 순서·괄호 탐색 방향을 바꿔 첫 사분면에서 근을 찾게 함 | warm-start-continuation | byuflowlab/CCBlade.jl |
| `seeded-bit-reproducible-stochastic` | 모든 확률적 진입점에 seed, 고정 seed 면 비트 재현 | verification | alphabench/aeroid |
| `seeded-independent-run-pool` | 시드 고정 독립 실행을 스레드 풀로 | cpu-parallel | PsuAeroacoustics/OpenCOPTER, openrocket/openrocket |
| `selective-activation-checkpoint` | 체크포인트 중 어텐션 출력만 저장하고 나머지 재계산 | memory-saving | huggingface/trl |
| `selective-activation-recompute` | 어텐션 코어 등 메모리 크고 FLOP 적은 부분만 재계산(recompute-granularity selective), RNG 상태 추적기로 dropout 재현 | memory-saving | NVIDIA/Megatron-LM, karpathy/llm.c |
| `selective-log-softmax-loop` | log_softmax→gather 를 행 루프·logsumexp 로 바꿔 피크 메모리 축소 | memory-saving | huggingface/trl |
| `self-registering-type-dispatch` | defaultdict.__missing__ 로 처음 본 타입만 검사해 처리기를 등록, 이후 같은 타입은 dict 조회 한 번(정적 메서드로 바인딩 비용 제거) | jit-compilation | Pyomo/pyomo |
| `self-scaled-quasi-newton` | 자가 스케일 BFGS/Broyden(SSBFGS·SSBroyden) 밀집 역헤시안 + strong-Wolfe | gradient-based | PINNeAPPle-Labs/PINNeAPPle |
| `semi-structured-2-4-sparsity` | n:m(2:4) 반구조 희소 마스크를 m열마다 OBS 점수 w²/[H⁻¹]²_ii 최소 n개로 선택 | sparsity | IST-DASLab/sparsegpt |
| `semilinear-split-codegen` | RHS 를 선형 A·x + 2차 xᵀBx + 나머지 C 로 분해해 IMEX/분할 적분기에 넘김 | problem-structure | SciML/ModelingToolkit.jl |
| `sensor-rate-decimation` | 센서별 갱신 주기 데코레이터(누적 dt 가 주기 넘을 때만 계산) | training-loop | PegasusSimulator/PegasusSimulator |
| `separable-fft-tridiagonal-poisson` | 분리 가능한 Poisson 연산자를 수평 FFT + 수직 3중대각(Thomas, lax.scan)으로 직접 풀이 | problem-structure | dynamicslab/hydrogym |
| `separable-lowrank-covariance` | 대각(sep-CMA)·저랭크(VD/VkD) 공분산으로 선형 시간 | problem-structure | CMA-ES/pycma |
| `sequence-parallelism` | TP의 all-reduce를 reduce-scatter + all-gather로 쪼개 LayerNorm·dropout 구간 활성을 시퀀스 축으로 분할 | parallelism-model | NVIDIA/Megatron-LM |
| `sequential-domain-reduction` | 진동·이동 감지로 탐색 범위 순차 축소(SDR) | convergence-control | bayesian-optimization/BayesianOptimization |
| `sequential-layer-calibration-offload` | 보정을 층 하나씩 GPU 에 올려 수행, 첫 층 입력은 Catcher 로 가로채고 압축된 층의 출력을 다음 층 입력으로(나머지는 CPU) | memory-saving | IST-DASLab/sparsegpt |
| `sequential-thresholded-least-squares` | 릿지 회귀 → 작은 계수 0 → 남은 열만 재회귀, 지지집합이 안 바뀌면 종료 | algo-selection | dynamicslab/pysindy |
| `sequential-variable-split` | 표본 위치는 무작위 시험, 확률 가중만 최적화(순차) vs 공동 최적화 선택 | problem-structure | nasa/SROMPy |
| `shadow-dual-run` | 원본과 이식본을 나란히 돌려 원본 결과를 반환하고 불일치만 저널에 기록(MODE=old\|shadow\|new, 단위별 킬 스위치) | verification | erkamyaman/rust-anything |
| `shard-data-generation` | 비행 데이터 생성을 --shard i --n-shards N 으로 배열 작업 분할 | cpu-parallel | clementdumeril/WingJEPA |
| `shared-kernels-capture-and-ad` | 같은 Warp 커널을 CUDA Graph 경로와 역방향 AD(BPTT) 경로가 공용, 버퍼는 인자로 | differentiation | breuerpeter/nexus |
| `shared-memory-index-passing` | 궤적 텐서를 공유 메모리에 미리 할당하고 프로세스 간에는 버퍼 인덱스(slice)만 전달 | data-pipeline | alex-petrenko/sample-factory |
| `shared-memory-offset-array` | 노드 내 공유메모리 오프셋 배열 | multi-device | DLR-AMR/t8code |
| `shared-model-params-unbatched` | env마다 같은 모델 상수(링크·DOF 정보)는 env 축 없이 한 벌만 저장, 도메인 랜덤화 때만 배치 | memory-layout | Genesis-Embodied-AI/Genesis |
| `shared-weights-version-poll` | 공유 메모리 정책 버전 번호만 폴링해 바뀔 때만 가중치 복사 | data-pipeline | alex-petrenko/sample-factory |
| `shifted-warm-start-mpc` | 이전 해를 한 칸 밀어 다음 MPC 풀이 초기값으로 | warm-start-continuation | JuliaControl/ModelPredictiveControl.jl, meco-group/CCTA-impact-2026, meco-group/fatrop |
| `signal-deferral-python-native-split` | 타이머 시그널이 네이티브 호출 동안 지연되는 성질로 줄별 파이썬/네이티브 시간 분리 | diagnose | plasma-umass/scalene |
| `significance-tested-perf-compare` | 성능 비교에서 두 표본 평균 차를 z 검정(95%, 1.645)으로 유의성 판정, 실행 전 gc.collect 2회, git sha·diff·플랫폼 기록 | measurement | Pyomo/pyomo |
| `simd-element-packing` | 채널 축을 SIMD 레지스터 폭(4/8)으로 묶는 elempack 저장 배치 | memory-layout | Tencent/ncnn |
| `simd-macro-portable-kernel` | SIMD_LOAD/FMA/SQRT 매크로를 AVX512·AVX256·NEON별로 정의하고 span(1/4/8) 언롤 템플릿 + 꼬리는 좁은 span으로 내려가는 CPU 옵티마이저 | simd-intrinsics | deepspeedai/DeepSpeed |
| `simd-stage-pairing` | 서로 독립인 RK 단계 두 개를 SIMD 벡터 하나로 묶어 RHS 동시 평가 | vectorization | SciML/OrdinaryDiffEq.jl |
| `single-writer-snapshot-threads` | 데이터마다 소유 스레드 1개, 다른 스레드는 불변 스냅샷만 읽고 명령은 큐로 | cpu-parallel | Xarin94/Corv-GCS |
| `sitl-lockstep` | PX4 SITL 과 lockstep(액추에이터 메시지 올 때까지 물리 대기) | launch-sync | PegasusSimulator/PegasusSimulator |
| `size-threshold-memcpy-dispatch` | 복사 크기별로 memcpy(작음) / rep movsb(ERMS) / 비시간 저장(큰 전송) 경로를 고르는 디스패치 | simd-intrinsics | openucx/ucx |
| `skip-already-evaluated` | 이미 평가된 개체는 다시 평가하지 않음 | training-loop | the-dual-space/pymoo |
| `skip-backward-codegen` | 미분 안 쓰는 커널은 enable_backward=False 로 역방향 커널 생성·컴파일 생략 | jit-compilation | NVIDIA/warp |
| `skip-eval-zero-prior` | 사전확률 0 인 후보는 모델 평가 생략 | divergence | nasa/SMCPy |
| `skip-rebuild-when-unchanged` | 메쉬 불변·위상 유지 스텝은 재구축 생략, 셋업 재사용 | warm-start-continuation | LuoXueling/MechFoundry |
| `skip-recompile-when-unchanged` | 모델이 안 바뀌면 에피소드마다 MJCF 재컴파일을 건너뜀(recompile_mjcf_every_episode=False) | training-loop | google-deepmind/dm_control |
| `skip-trivial-hooks` | 엔티티 훅 중 본문이 비어 있는 함수(바이트코드 비교)는 등록에서 빼 호출 오버헤드 제거 | training-loop | google-deepmind/dm_control |
| `sliced-step-fifo-pipeline` | 버퍼를 NCCL_STEPS 칸 FIFO 로 나누고 head/tail 크레딧으로 슬라이스 단위 파이프라인 | communication-overlap | NVIDIA/nccl |
| `sliding-window-termination` | x·f·제약위반 변화량을 기간(period) 동안 관찰하는 견고한 종료 | convergence-control | the-dual-space/pymoo |
| `slurm-async-submission` | 같은 비동기 API 로 Slurm 클러스터 제출 | scheduling-batching | gerlero/foamlib |
| `small-message-bypass-path` | 작은 메시지는 페이싱(타이밍 휠)·혼잡 제어 단계를 건너뛰고 캐시된 QP 로 바로 전송 | scheduling-batching | uccl-project/uccl |
| `smallest-layer-first-porting` | GPU 이식은 가속 모드→네이티브 라이브러리→직접 커널 순으로 가장 덜 침습적인 층부터, GPU 네이티브 프레임워크 코드는 그 안에서 최적화 | diagnose | K-Dense-AI/scientific-agent-skills |
| `smem-codebook-replication-bank-conflict` | 작은 코드북(256x8)을 공유메모리에 레인별로 회전 배치해 8벌 복제 — 무작위 인덱스 조회의 뱅크 충돌 제거, 입력 타일은 +1 패딩 | memory-layout | Vahe1994/AQLM |
| `smem-double-buffering` | 공유메모리 2중 버퍼로 다음 타일 로드와 현재 타일 계산 겹치기 | async-pipelining | siboehm/SGEMM_CUDA |
| `smem-pad-bank-conflict` | 공유메모리 2차원 타일에 열 1개 패딩해 뱅크 충돌 제거 | memory-layout | Genesis-Embodied-AI/Genesis |
| `smem-swizzle-bank-conflict` | 공유메모리 패딩·선형화(스위즐)로 뱅크 충돌 제거 | memory-layout | IST-DASLab/marlin, NVIDIA/cutlass, siboehm/SGEMM_CUDA, vllm-project/vllm |
| `smooth-max-min-approximation` | max/min을 매끄러운 근사로 바꿔 기울기 연속 | gradient-based | turbo-sim/turboflow |
| `smooth-penalty-mellowmax` | 부등식 제약을 mellowmax로 매끄럽게 활성화하는 선형·이차 벌칙 | gradient-based | LSDOlab/lsdo_geo |
| `smooth-piecewise-blend` | 구간식 모델(대기층) 경계를 3차 다항식으로 이어 매끄럽게, 마스크로 분기 제거 | divergence | mdolab/openconcept |
| `smooth-surrogate-functions` | max/min/abs 를 hardness 조절 softmax 류로 매끈하게 | problem-structure | peterdsharpe/AeroSandbox |
| `smoothquant-outlier-migration` | 활성 이상치를 채널 스케일로 가중치에 옮기는 동등 변환(앞 LayerNorm 에 접어 넣어 실행 비용 0) | quantization | mit-han-lab/smoothquant |
| `snapshot-reset` | 초기 ECM 복사본으로 리셋(ResetTo) | training-loop | gazebosim/gz-sim |
| `soak-memory-cap-test` | 장시간 소크 실행에서 10초마다 RSS·스레드·FD를 CSV 기록, 상한 초과 시 종료코드 2 | measurement | M-BSquared/CorvusGCS |
| `sobolev-jvp-loss` | 출력 민감도(도함수) 데이터를 무작위 방향 JVP 로 맞추는 Sobolev 손실 | differentiation | llnl/professor |
| `solution-sensitivity-reuse` | 수렴한 Jacobian을 재사용해 dN/dT, dN/dp 해석 감도를 추가 비용 없이 계산 | differentiation | CombustionToolbox/combustion_toolbox |
| `solver-cache-reinit` | init으로 만든 솔버 캐시를 reinit!(u0, p, 경계)로 재사용해 반복 풀이·웜스타트 | warm-start-continuation | SciML/Optimization.jl |
| `solver-warm-start` | 장벽 초기값 mu_init 을 낮춰 좋은 초기 추정에서 출발 | warm-start-continuation | Simple-Robotics/aligator, jgillis/fatrop_demo, mdolab/pyoptsparse, paparazzi/paparazzi, stack-of-tasks/pinocchio |
| `solver-warm-start-reuse` | 연속 운용점 사이 경계층 해를 이어 쓰고 필요할 때만 재초기화 | warm-start-continuation | jxjo/Xoptfoil2 |
| `sort-by-world-for-locality` | 메가커널 안에서 CUB 원스위프 기수 정렬로 행을 world id 순으로 재배치 | memory-layout | shacklettbp/madrona |
| `source-fingerprint-staleness` | 기록 시점 원본 소스 해시(sha256)를 state.json 에 두고 바뀌면 stale 경고·enable/check 실패 | verification | EL4CTEO/fast-anything |
| `space-filling-curve-ordering` | 공간채움곡선 선형 id 로 요소 정렬·저장·분할 | memory-layout | DLR-AMR/t8code |
| `space-filling-initial-design` | 대리모델·탐색 초기점을 maximin LHS 로, 기존 점 회피 증분 설계 | surrogate-optimization | the-dual-space/pysampling |
| `sparse-ad-coloring` | 희소성 추적(SparseConnectivityTracer) + 그래프 색칠로 야코비안·헤시안을 적은 방향 미분 수로 계산 | differentiation | JuliaControl/ModelPredictiveControl.jl, SciML/Optimization.jl |
| `sparse-ad-mode-selection` | 희소 자동미분 + 전진/역방향 자동 선택 | differentiation | PineTreeLabs/archimedes |
| `sparse-gp-inducing-points` | 유도점(FITC/VFE) 희소 GP 로 O(n^3)→O(n m^2) | model-reduction | SMTorg/smt |
| `sparse-hierarchical-snode` | dense/bitmasked/pointer/dynamic 노드를 쌓은 계층 희소 자료구조와 활성 블록 목록 생성(listgen) | memory-layout | taichi-dev/taichi |
| `sparse-jacobian-wrt` | 제약별 의존 변수(wrt)와 고정 희소 패턴으로 야코비안 조립 | problem-structure | mdolab/pyoptsparse |
| `sparse-key-search-over-dense-table` | 조밀 (2^D+1)^3 룩업 대신 정렬 키 탐색 | memory-layout | LuoXueling/MechFoundry |
| `sparse-policy-distillation` | 학습된 신경망 정책을 희소 다항식 정책으로 증류(해석 가능·저비용 추론) | model-reduction | nzolman/sindy-rl |
| `sparse-variational-ode-compaction` | 상태천이행렬 Φ·B_d·C_d 의 구조적 비영 원소만 변분 방정식에 넣어 적분 | problem-structure | OpenSCvx/OpenSCvx |
| `sparsity-pattern-from-mesh` | 메시 이웃 관계로 Jacobian 희소 패턴을 직접 만들어 jac_prototype 으로 전달 | linear-algebra | SciML/FiniteVolumeMethod.jl, SciML/FiniteVolumeMethod1D.jl |
| `sparsity-pattern-precompute` | 요소 연결로 야코비안·관성 희소 패턴을 미리 만들어 재사용 | sparsity | luizpancini/AeroBeams.jl |
| `spawn-only-process-pool` | 플랫폼 무관하게 spawn 시작 방식 강제 + 풀 생성 중 SIGINT 무시 + 전역 공유 풀 | cpu-parallel | esa/pygmo2 |
| `spectral-poisson-fft` | 주기/디리클레/노이만 경계에 FFT·DCT·DST로 포아송 직접 풀이 | algo-selection | arriemeijer-creator/AeroJAX |
| `speculative-parallel-eval-cancel` | 후보점 투기적 병렬 평가 + 불필요분 취소 + 값 캐시 | gradient-free | openrocket/openrocket |
| `speculative-rejection-sampling` | 초안 토큰을 목표 모델 한 번으로 검증하고 확률비 u<p/q 로 수락, 거절 시 잔여 분포에서 재표본 | speculative-decoding | vllm-project/vllm |
| `speedup-benchmark-script` | 시뮬시간/벽시계 배속·스텝시간·처리량을 반복 평균±표준편차로 출력 | measurement | JacopoPan/aerial-autonomy-stack |
| `split-k-stream-k` | 출력 열을 SM 수에 맞춰 stripe 로 나누고 k 축이 갈라진 곳만 전역 락으로 순차 축약(stream-K 류) | kernel-structure | IST-DASLab/marlin, NVIDIA/cutlass, triton-lang/triton, vllm-project/vllm |
| `split-kv-multiblock-decode` | 긴 KV 를 여러 CTA 가 나눠 부분 softmax(max, sum)를 만들고 마지막에 병합(멀티블록·flash-decoding) | attention-kernels | NVIDIA/TensorRT-LLM |
| `split-reduction-two-stage` | 출력이 적은 긴 축소를 두 단계(부분합 → 최종합)로 쪼개 SM을 채움 | kernel-structure | pytorch/pytorch |
| `square-root-qr-covariance` | 공분산을 직접 더하지 않고 제곱근 인자 QR 로 합·조건부 역전(수치 안정) | precision | pnkraemer/probdiffeq |
| `stack-postfix-program-execution` | 전위 토큰을 역순 스택으로 실행해 데이터 전체에 벡터화 평가 | vectorization | WassimTenachi/PhySO |
| `stagewise-variable-ordering-for-structure-detection` | 결정변수를 단계 순서(X_k, T_k, U_k)로 끼워 넣어 OCP 블록 구조를 자동 감지시키기 | problem-structure | jgillis/fatrop_demo |
| `static-entity-skip` | 정적 모델·하위 링크 집합을 유지해 갱신 제외 | divergence | gazebosim/gz-sim |
| `static-memory-arena-planning` | 실행 전 수명 기반으로 모든 중간 텐서 오프셋을 한 덩어리 arena에 배치(지연 할당) | memory-saving | alibaba/MNN, mit-han-lab/tinyengine, tensorflow/tflite-micro |
| `static-rank-partition` | rank 별 균등 분할 인덱스(load_balance_inds) | cpu-parallel | llnl/professor |
| `static-small-matrices` | 소형 상태·야코비안을 StaticArrays(SVector/SMatrix)로 스택 할당 | memory-layout | JuliaDynamics/DynamicalSystems.jl, byuflowlab/SixDOF.jl |
| `static-small-vectors` | StaticArrays 고정 크기 벡터·행렬로 소형 선형대수 | linear-algebra | e271828e/Flight.jl |
| `static-then-dynamic-recompile` | 처음엔 모든 모양을 정적으로 컴파일, 가드 실패로 흔들린 차원만 동적으로 표시해 한 번 재컴파일 | jit-compilation | pytorch/pytorch |
| `steady-state-gain-precompute` | 정상상태 칼만 이득을 DARE로 한 번 풀어 고정 이득으로 사용 | problem-structure | c4dynamics/c4dynamics |
| `step-checkpoint-restart` | 단계별 HDF5 체크포인트와 재시작 | data-pipeline | clementdumeril/WingJEPA, nasa/SMCPy |
| `steppable-clock-lockstep` | 실시간 클록과 외부 스텝 클록(ContinueForNBaseSteps·ContinueUntilSimTime)을 분리해 학습 측이 시간을 소유 | training-loop | iamaisim/ProjectAirSim |
| `stochastic-reduced-order-model` | 소수 가중 표본(SROM)으로 확률분포 근사, 모멘트·CDF·상관 오차 최소화 | model-reduction | nasa/SROMPy |
| `stochastic-rounding` | FP32 갱신값을 BF16 파라미터로 내릴 때 하위 16비트를 해시 난수와 비교하는 확률적 반올림 | low-precision-training | karpathy/llm.c |
| `straggler-rank-detection` | 지배적 통신 커널의 시작 시각 편차로 느린 랭크 찾기 | diagnose | facebookresearch/HolisticTraceAnalysis |
| `straight-through-pv-tuning` | PV-tuning — 연속 파라미터(코드북·스케일)는 역전파, 이산 코드는 역양자화 가중치의 갱신 방향으로 빔서치 재할당(직선 통과 추정과 혼합 가능) | quantization | Vahe1994/AQLM |
| `strassen-cost-gated-recursion` | 메모리 읽기·쓰기 비용 모델로 이득일 때만 Strassen 한 단계 재귀 | algo-selection | alibaba/MNN |
| `stratified-resampling` | 층화 재표집 | algo-selection | nasa/SMCPy |
| `streaming-no-allocate-access` | 한 번만 지나가는 데이터는 ld.global.L1::no_allocate(비시간적) 적재로 캐시 오염 방지 | memory-layout | sgl-project/sglang |
| `streaming-trace-parse` | 대형 JSON 트레이스를 C 백엔드 스트리밍 파서(ijson yajl2_c)와 랭크별 다중 프로세스로 읽기 | data-pipeline | facebookresearch/HolisticTraceAnalysis |
| `structural-tearing-alias-elimination` | 구조 변환(별칭 제거·tearing·지표 축소)으로 미지수 수를 줄인 뒤 코드 생성 | problem-structure | SciML/ModelingToolkit.jl |
| `structure-exploiting-gpu-modeler` | 반복되는 지지점 구조를 ExaModels 로 넘겨 모델·AD 시간 단축, MadNLPGPU 로 GPU 풀이 | problem-structure | infiniteopt/InfiniteOpt.jl |
| `structured-run-event-log` | INIT_START·RUN_START·EVAL_ACCURACY·RUN_STOP을 samples_count와 함께 표준 키로 기록 | measurement | mlcommons/training |
| `subepisode-reference-precompute` | 기준 신호를 하위 에피소드 길이만큼 한꺼번에 생성해 두고 스텝마다 인덱스로 읽음 | training-loop | upb-lea/gym-electric-motor |
| `submatrix-selection-error-feedback` | 노름 상위 α 비율 행만 골라 직교화·통신하고 나머지는 오차 피드백으로 누적(Dion2) | optimizer-design | microsoft/dion |
| `subprocess-eval-pool-timeout` | 평가를 독립 프로세스로 동시 N개 실행, 머신파일 코어 분배, 시간 초과 시 kill하고 폴더 보존 | cpu-parallel | nasa/GlennOPT |
| `subspace-warm-start-pem` | 부분공간 식별(N4SID) 해를 PEM 비선형 최적화 초기값으로 | warm-start-continuation | JuliaControl/ControlSystemIdentification.jl |
| `surrogate-archive-cap-clustering` | O(n³) 대리모델 적합을 막기 위해 아카이브를 LHS 중심 군집으로 n_max_doe 개만 사용 | surrogate-optimization | the-dual-space/pysamoo |
| `surrogate-assisted-infill` | 진짜 평가 전에 대리모델 위에서 alpha 토너먼트·beta 세대 선행 탐색 | surrogate-optimization | the-dual-space/pysamoo |
| `surrogate-inner-generations` | 대리 신경망 위에서 여러 세대를 먼저 진화시킨 뒤 실제 평가는 한 번만(NSGA-III ML) | surrogate-optimization | nasa/GlennOPT |
| `surrogate-rank-gate` | 2차 대리모델 + Kendall τ 검사로 실제 평가 수 줄이기(lq-CMA-ES) | surrogate-optimization | CMA-ES/pycma |
| `surrogate-retrain-amortization` | 대리모델 재학습을 N개 제안마다 한 번 | surrogate-optimization | automl/SMAC3 |
| `svd-identifiability-truncation` | Jacobian SVD 로 조건수·약식별 방향을 찾아 공분산을 잘라내고 경고 | problem-structure | alphabench/aeroid |
| `swappable-physics-fidelity` | 같은 장면에서 물리 백엔드(fast_physics·JSBSim·MATLAB·nonphysics·Unreal)를 설정으로 교체 | model-reduction | iamaisim/ProjectAirSim |
| `switchable-matrix-precision` | 조밀 행렬 정밀도 FP64/FP32 전역 전환(sgetrf 로 메모리·시간 절감) | precision | techwinder/flow5 |
| `sxtb16-dual-mac` | int8 4개를 SXTB16으로 16비트 2쌍으로 펼쳐 SMLAD 한 번에 MAC 2개(DSP 확장) | simd-intrinsics | ARM-software/CMSIS-NN |
| `symbolic-jacobian-codegen` | 상태·입력 Jacobian 을 기호 미분 후 코드 생성 | differentiation | simupy/simupy |
| `symbolic-numeric-split` | 희소 곱·분해의 기호 단계(패턴) 1회, 수치 단계만 반복 | linear-algebra | LuoXueling/MechFoundry |
| `symbolic-prior-model-casadi` | CasADi 기호 모델에서 연속·이산 동역학, 야코비안, 비용 헤시안을 함수로 생성 | codegen | learnsyslab/safe-control-gym |
| `symbolic-sparse-jacobian-codegen` | 심볼릭 해석 야코비안 + 희소 패턴을 코드로 생성(tearing 그래프에서 패턴 직접) | codegen | SciML/ModelingToolkit.jl |
| `symmetric-gram-half-compute` | X·Xᵀ 같은 대칭 결과는 대각선 한쪽 타일만 계산하고 전치해 거울 저장 | tensor-cores | NVIDIA-NeMo/Emerging-Optimizers, microsoft/dion |
| `symmetric-gram-triangle-gemm` | X·Xᵀ 같은 대칭 출력은 대각선 위 타일만 계산하고 레지스터 타일을 전치 저장으로 아래 삼각형 채움(GEMM 일 절반) | tensor-cores | KellerJordan/modded-nanogpt |
| `symmetric-heap-pgas` | 모든 GPU 가 같은 오프셋에 버퍼를 잡는 대칭 힙으로 원격 주소 계산을 오프셋 덧셈으로 | memory-layout | NVIDIA/nvshmem |
| `symmetric-pair-flux-halving` | 대칭 2점 플럭스로 절반만 계산 + 대각 생략 | problem-structure | trixi-framework/Trixi.jl |
| `symmetric-ppo-clip` | PPO 클립 하한을 1-ε 대신 1/(1+ε)로 대칭(로그 공간) 설정 | optimizer-design | alex-petrenko/sample-factory |
| `symmetry-averaged-inference` | 거울 대칭 입력을 함께 추론해 평균 — 불변량을 구조적으로 강제 | model-reduction | peterdsharpe/NeuralFoil |
| `symmetry-in-kernel` | 지면 효과·대칭을 거울 위치 평가로 처리(대칭 패널을 만들지 않음) | problem-structure | samayala22/tinyvlm, techwinder/flow5 |
| `tail-latency-budget-report` | 제어 주기 예산 대비 평균·중앙·p95·최대 풀이 시간과 비정상 상태 수를 함께 보고 | measurement | meco-group/CCTA-impact-2026 |
| `tangent-sensitivity-defect-correction` | 수렴해의 파라미터 미분을 접선 모드로 — 파라미터당 선형 풀이 1회, 솔버 자신의 Newton 선형화를 근사역으로 쓰는 결함 보정 | differentiation | giovannicatalani/jax-rans |
| `task-graph-executor` | Taskflow 작업 그래프(for_each_index·조건 노드)로 CPU 병렬·GPU 커널 순서화 | cpu-parallel | samayala22/tinyvlm |
| `task-parallel-offline-stage` | PyCOMPSs @task 로 축소·보간 오프라인 단계를 작업 병렬 | cpu-parallel | mathLab/EZyRB |
| `team-size-from-avg-work` | 평균 클러스터 크기로 2의 거듭제곱 팀 크기 결정(최소 1워프, 권장 상한) | registers-occupancy | precice/precice |
| `template-source-codegen-exec` | 인덱스 템플릿 제약을 한 번 파이썬 소스(for 루프 + linear_indices.append)로 생성·exec 해 모든 인덱스에 재사용 | codegen | Pyomo/pyomo |
| `tensor-core-mma-fragments` | ldmatrix(LDSM) 로 공유메모리→레지스터 조각 적재 후 mma.sync(16x8x16) | tensor-cores | NVIDIA/cutlass |
| `tensor-parallel-newton-schulz` | 텐서 병렬로 쪼갠 행렬의 직교화 — 분산 Frobenius 노름 all_reduce, duplicated/distributed 모드 | parallelism-model | NVIDIA-NeMo/Emerging-Optimizers |
| `tensor-parallelism` | Linear 가중치를 열/행으로 나눠(Column/RowParallelLinear) GPU 간 all-reduce 한 번으로 MLP·어텐션 블록 분할 | parallelism-model | NVIDIA/Megatron-LM |
| `thread-affinity-numa-pinning` | 워커 스레드 코어 고정 + NUMA 노드별 프로세스 분할 | cpu-parallel | sail-sg/envpool |
| `thread-block-cluster-launch` | Hopper 스레드 블록 클러스터(__cluster_dims__) 지정, 블록 수가 클러스터 배수인지 검사 | kernel-structure | NVIDIA/warp |
| `thread-count-invariant-parallelism` | 연산 순서를 고정해 스레드 수와 무관하게 비트 동일한 병렬 분해 | cpu-parallel | tangency-labs/fieldcraft |
| `thread-count-sweep-for-packing` | 작은 모델은 스레드 1–32 스윕으로 스텝 시간을 재 노드당 여러 런을 채우는 CPU 수 결정 | cpu-parallel | clementdumeril/WingJEPA |
| `thread-local-reduction` | 오프로드 안의 전역 원자 리덕션(add/max/min)을 스레드 로컬 버퍼 누적 후 스레드당 원자 1번으로 자동 변환 | kernel-structure | taichi-dev/taichi |
| `thread-safety-level-declaration` | 문제·알고리즘이 스레드 안전 수준을 선언, 파이썬 객체는 none → 스레드 섬 대신 프로세스 섬 자동 선택 | cpu-parallel | esa/pygmo2 |
| `threshold-allocation-sampling` | 할당-해제 순변화가 임계(1MB)를 넘을 때만 샘플 기록하는 저비용 메모리 프로파일 | diagnose | plasma-umass/scalene |
| `tight-feedback-loop-first` | 고치기 전에 빠르고 결정적이며 실패를 잡을 수 있는 명령 하나부터 만들기 | diagnose | mattpocock/skills |
| `tile-cholesky-shared-memory` | CSR→dense 블록을 tile_load_indexed 로 올려 shared memory tile Cholesky, 큰 행렬은 32×32 블록 Cholesky | linear-algebra | google-deepmind/mujoco_warp |
| `tile-swizzle-grouped-ordering` | 프로그램 ID를 GROUP_SIZE_M 묶음으로 swizzle 해 L2 재사용 | cache-blocking | microsoft/dion, pytorch/pytorch |
| `time-budget-propagation` | 남은 시간 예산을 내부 솔버에 전달 | convergence-control | jump-dev/MultiObjectiveAlgorithms.jl |
| `time-resolution-quantization` | 미래 자원 지도를 60 s 해상도로 양자화 | problem-structure | SchedMD/slurm |
| `time-vectorized-trajectory` | 시간축 전 노드를 한 벡터로 동시 계산(시간 루프 대신 num_nodes 배열 + 적분 행렬) | vectorization | mdolab/openconcept |
| `time-window-marching` | 시간 영역을 창으로 나눠 순차 학습, 앞 창 끝 예측을 다음 창 초기조건으로 | warm-start-continuation | PINNeAPPle-Labs/PINNeAPPle |
| `tlsq-denoising` | 전체 최소제곱(TLSQ) 투영으로 잡음 편향 제거 | problem-structure | PyDMD/PyDMD |
| `tma-bulk-copy-cache-hint` | TMA 1D 대량 비동기 복사(cp.async.bulk) + mbarrier 완료 + L2 캐시 힌트(적재 evict_first, 저장 evict_normal) | async-pipelining | deepseek-ai/DeepEP |
| `tma-descriptor-warp-specialized-loop` | Triton TensorDescriptor(TMA) 로드/스토어 + warp_specialize K 루프 + 설정 사전 가지치기 | async-pipelining | NVIDIA-NeMo/Emerging-Optimizers |
| `tma-multicast-cluster` | TMA 기술자(descriptor) 프리페치와 클러스터 멀티캐스트 로드 | async-pipelining | NVIDIA/cutlass |
| `tolerance-dominance-filter` | atol 기반 지배 판정·정렬로 사실상 같은 해 제거 | multi-objective | jump-dev/MultiObjectiveAlgorithms.jl |
| `topology-aware-channel-search` | PCIe·NVLink·NIC 토폴로지 그래프를 탐색해 링·트리 경로와 채널 수를 정함 | multi-device | NVIDIA/nccl |
| `torch-batched-linear-env` | 이산화 선형 상태공간을 torch 배치 행렬곱으로 N 개 동시 스텝 | env-vectorization | TensorAeroSpace/TensorAeroSpace |
| `torch-compile-fullgraph` | torch.compile(fullgraph=True, dynamic=False)로 그래프 끊김·동적 shape 재컴파일 금지 | jit-compilation | KellerJordan/modded-nanogpt |
| `tp-comm-wgrad-overlap` | 역전파에서 입력 all-gather/dgrad reduce-scatter를 async로 먼저 띄우고 그 사이 dgrad·wgrad GEMM 실행(CUDA_DEVICE_MAX_CONNECTIONS=1로 발행 순서 보장) | communication-overlap | NVIDIA/Megatron-LM |
| `trace-based-param-prefetch` | ZeRO-3 첫 스텝에 서브모듈 실행 순서를 기록하고 이후 스텝은 그 추적으로 파라미터 all-gather를 미리(prefetch_bucket_sz) 발행, 재사용 거리 안이면 해제 보류 | async-pipelining | deepspeedai/DeepSpeed |
| `trace-critical-path-attribution` | 트레이스로 CPU 연산자·런치·커널 의존 그래프를 만들고 최장 경로로 병목 종류 판정 | diagnose | facebookresearch/HolisticTraceAnalysis |
| `train-inference-mismatch-is-correction` | 롤아웃 엔진과 학습 엔진의 로그확률 차이를 절단·마스크 중요도 비율로 보정(TIS/MIS) | training-loop | huggingface/trl |
| `transition-chunk-transfer` | 워커가 전이를 64개씩 묶어 한 메시지로 전송(드라이버 per-transition 작업 제거) | data-pipeline | pytorch/rl |
| `tree-level-parallel-sweep` | 운동학 트리를 레벨별로 훑어 env당 레인 8개가 한 레벨의 링크를 병렬 처리 | kernel-structure | Genesis-Embodied-AI/Genesis |
| `tridiagonal-state-parametrization` | A 를 삼중대각(modal) 형태로 파라미터화해 변수 수 축소 | problem-structure | JuliaControl/ControlSystemIdentification.jl |
| `triplet-then-sparse` | 요소 루프에서 COO 삼중항 배열을 최대 크기로 사전할당 후 sparse() 한 번 | linear-algebra | ONSAS/ONSAS, precise-simulation/featool-multiphysics |
| `triton-gae-kernel` | (env, value) 쌍마다 Triton 프로그램 하나가 지평선을 커널 안에서 역방향 스캔 | kernel-fusion | Denys88/rl_games |
| `tsc-timestamp-calibrated` | 불변 TSC(rdtsc/cntvct)를 직접 읽고 시작 시 벽시계로 배율·최소 해상도 보정 | measurement | wolfpld/tracy |
| `tsqr-tree-reduction` | 행 분산 키 큰 행렬의 TSQR(로컬 QR → R 블록 log2(P) 단계 트리 병합) 후 n×n 작은 SVD로 POD | parallelism-data | ArnauMiro/pyLowOrder |
| `two-stage-gradient-then-simplex` | SLSQP(기울기) 후 그 해에서 Nelder-Mead(벌점) 다듬기 | algo-selection | nasa/MXMCPy |
| `two-stage-partial-reduction` | 기울기 열 합을 GROUP_SIZE_M 개 부분 버퍼에 잠금(atomic_cas)으로 누적 후 2단계 커널로 최종 합 | kernel-structure | triton-lang/triton |
| `two-tier-event-dt` | 임계 사건 근접 구간에서만 세밀 시간스텝(dt_fine)으로 전환 | convergence-control | emircansurucu/missile-guidance-sim |
| `type-erasure-despecialize` | 목적함수 타입을 Any 필드 뒤로 숨겨 솔버·AD 캐시 컴파일을 목적함수마다 다시 하지 않음 | jit-compilation | SciML/Optimization.jl |
| `type-generic-ad-friendly-rhs` | 상태·파라미터 타입을 제네릭(TF)으로 두어 ForwardDiff/ReverseDiff 듀얼 수가 그대로 흐르게 | differentiation | byuflowlab/SixDOF.jl |
| `typed-parameter-buffers` | 파라미터를 타입별 버퍼(tunable·constant·discrete·caches)로 나눠 저장 | memory-layout | SciML/ModelingToolkit.jl |
| `unbias-refit` | 지지집합 확정 후 비정칙화 최소제곱으로 계수 편향 제거 | convergence-control | dynamicslab/pysindy |
| `unchecked-fast-path-ops` | 검사 있는 공개 API와 검사 없는 fast_* 핫패스 함수를 분리 | training-loop | PINA-org/PINA |
| `unit-norm-weight-projection` | FlashSAC — 옵티마이저 스텝 뒤 선형층 행을 단위 노름으로, 정규화층 가중치를 √d 로 재투영 | optimizer-design | Denys88/rl_games |
| `unit-rhs-superposition` | 단위 우변 6개만 풀고 비행 조건마다 선형 결합 | problem-structure | techwinder/flow5 |
| `update-rms-shape-scaling` | 행렬 업데이트 RMS를 AdamW 수준(0.2~0.4)으로 맞추는 형상별 lr 보정 | optimizer-design | KellerJordan/Muon, MoonshotAI/Moonlight |
| `values-only-fixed-pattern-assembly` | 희소 패턴은 메쉬당 1회, 뉴턴 반복마다 값만 쓰는 무원자 조립 | memory-layout | LuoXueling/MechFoundry |
| `variable-projection-lm` | 변수 투영(VarPro) + Levenberg–Marquardt 로 지수 피팅 | gradient-based | PyDMD/PyDMD |
| `variable-scale-log-transform` | 변수 스케일 지정 + 양수 변수 로그 변환 | convergence-control | peterdsharpe/AeroSandbox |
| `vector-math-library` | 초월함수를 SLEEF 벡터 버전(AVX2 4폭/SSE4 2폭)으로 | simd-intrinsics | PsuAeroacoustics/OpenCOPTER |
| `vectorized-128bit-loads` | 정렬 안 맞는 앞부분만 스칼라로 처리하고 나머지는 128비트 벡터 적재 | memory-layout | karpathy/llm.c, siboehm/SGEMM_CUDA, triton-lang/triton, vllm-project/vllm |
| `vectorized-128bit-tile-copy` | 마지막 축 바이트가 16의 배수·주소 16B 정렬·stride 정렬일 때만 float4 로 전역↔타일 복사(런타임 검사, aligned=True면 컴파일 검사) | memory-layout | NVIDIA/warp |
| `vectorized-acquisition-local-search` | 여러 국소 탐색의 이웃을 모아 획득함수를 한 번에 배치 평가 | vectorization | automl/SMAC3 |
| `vectorized-goal-reward-relabel` | 보상 함수를 (달성 목표, 원하는 목표) 순수 함수로 외부화 — 배치 재라벨링 | training-loop | Farama-Foundation/Gymnasium-Robotics |
| `vectorized-population-eval` | 개체군 전체를 한 번에 평가(벡터화 Problem), 원소별은 starmap/joblib/GPU 러너로 | vectorization | the-dual-space/pymoo |
| `vectorized-reduce-copy-unroll` | 128비트 팩 단위 휘발성 적재 + 워프 "hunk" 언롤로 다중 소스 감산·다중 목적지 복사를 한 루프에 | memory-layout | NVIDIA/nccl |
| `vectorized-segment-id` | diff→ne(0)→cum_sum 식 하나로 구간(이벤트) 번호 부여 | vectorization | ImperialCollegeLondon/PyProBE |
| `versioned-shared-job-cache` | 동일 요청 작업 공유 + 입력 메타데이터로 버전 매긴 제한 LRU 캐시 + 동시 실행 상한 | data-pipeline | K-Dense-AI/k-dense-byok |
| `versioned-table-cache` | 생성한 표를 msgpack+zlib로 디스크 캐시, 해상도 바뀌면 자동 재생성 | data-pipeline | CoolProp/CoolProp |
| `virtual-memory-reserve-grow` | 큰 가상주소를 예약해 두고 필요한 만큼만 물리 메모리 매핑해 키우기 | memory-layout | shacklettbp/madrona |
| `vocab-parallel-cross-entropy` | 어휘 차원을 TP 랭크로 나눈 로짓에서 최대·합·정답 로짓만 all-reduce해 전체 로짓 gather 없이 CE 계산 | parallelism-model | NVIDIA/Megatron-LM |
| `w4a4-int4-tensorcore-gemm` | 활성을 실행 중 토큰별 대칭 INT4 로 양자화·니블 패킹 후 CUTLASS int4b_t 텐서코어 GEMM(INT32 누적) + 행·열 스케일 역양자화 | tensor-cores | spcl/QuaRot |
| `wallclock-budget-schedule` | 남은 시간 예산에 맞춰 단계 크기 키우기 | convergence-control | nasa/SMCPy |
| `warm-start-from-previous-solution` | 이전 해를 다음 풀이 시작값으로(warmstart_backend_start_values) | warm-start-continuation | infiniteopt/InfiniteOpt.jl |
| `warm-start-hpo-from-previous-trials` | 이전 시도들을 CMA-ES 표본기에 넣어 HPO 재개(warm start) | hyperparameter-optimization | DLR-RM/CAPOF |
| `warm-start-iterative-solve` | 반복 압력 풀이를 직전 해로 warm start, 허용오차·초기값엔 기울기 차단 | warm-start-continuation | CombustionToolbox/combustion_toolbox, dynamicslab/hydrogym |
| `warm-started-eigenbasis-power-iteration` | 이전 고유벡터로 QR 알고리즘 웜스타트, 비대각 노름 기준 이미 충분하면 건너뜀 | linear-algebra | NVIDIA-NeMo/Emerging-Optimizers, facebookresearch/optimizers |
| `warp-aggregated-work-claim` | 워프 대표 1스레드가 atomic으로 작업 묶음을 받고 shfl로 나눔 | kernel-structure | shacklettbp/madrona |
| `warp-coalesced-requests` | 워프 전체가 같은 목적지면 __match_all_sync 로 확인 후 리더 하나가 대표로 요청 발행 | divergence | NVIDIA/nvshmem |
| `warp-role-specialization` | 블록 안 워프를 알림(notify)·전송(dispatch) 역할로 나눠 메타데이터 교환과 본 데이터 전송을 동시에 | kernel-structure | deepseek-ai/DeepEP |
| `warp-shuffle-reduce-then-atomic` | 워프가 꽉 찼으면 shfl_down 5단계 리덕션 후 레인 0만 원자 연산, 아니면 그냥 원자 | kernel-structure | taichi-dev/taichi |
| `warp-shuffle-reduction` | __shfl_xor_sync 워프 축소 → 공유메모리 32칸 → 다시 워프 축소의 2단 블록 축소 | kernel-structure | karpathy/llm.c |
| `warp-shuffle-register-lut` | 16칸 역양자화 표를 레인별 레지스터에 두고 __shfl_sync 로 조회 | registers-occupancy | bitsandbytes-foundation/bitsandbytes |
| `warp-specialized-pingpong` | 워프 특화 — TMA 생산자 워프그룹 + wgmma 소비자 워프그룹 2개, 핑퐁(서로 다른 타일, 에필로그와 MMA 겹침) | async-pipelining | NVIDIA/cutlass, triton-lang/triton |
| `warp-specialized-producer-consumer` | 워프그룹을 역할별로 나눔 — TMA 적재 워프 + QK GMMA·softmax 워프그룹 + PV GMMA 워프그룹 | async-pipelining | NVIDIA/TensorRT-LLM |
| `warpgroup-register-reallocation` | setmaxnreg 로 생산자 워프 레지스터 반납(40/24)·소비자에 재할당(232/240) | registers-occupancy | NVIDIA/cutlass |
| `wave-quantization-tile-select` | 블록 수가 SM 수의 1 웨이브 미만이면 타일을 줄여 점유 회복 | autotuning | NVIDIA/TensorRT-LLM, bitsandbytes-foundation/bitsandbytes |
| `weak-form-integration-by-parts` | 시험함수 적분+부분적분으로 미분을 시험함수에 옮겨 잡음 데이터 미분 회피 | problem-structure | dynamicslab/pysindy |
| `weak-greedy-error-estimator` | 값싼 오차추정기로 훈련 집합 최대 오차 파라미터를 골라 기저 확장 | surrogate-optimization | pymor/pymor |
| `weighted-prefix-partition` | 요소 가중치 누적합(Exscan)으로 균등 부하 분할 | multi-device | DLR-AMR/t8code |
| `wgmma-async-warpgroup-mma` | Hopper wgmma — 128스레드 워프그룹이 smem 기술자로 비동기 MMA, commit/wait 로 겹치기 | tensor-cores | NVIDIA/cutlass |
| `wgrad-accumulate-into-main-grad` | 기울기 누적 융합 — wgrad GEMM이 FP32 main_grad 버퍼에 바로 누적(beta=1), 별도 grad 텐서·덧셈 커널 없음 | kernel-fusion | NVIDIA/Megatron-LM |
| `whole-sampling-loop-graph` | 추론 시 모든 역확산 스텝(난수·문맥 임베딩 포함)을 그래프 하나로 캡처 | launch-sync | meco-group/campd |
| `winograd-tile-selection` | 채널 수·옵션에 따라 Winograd F(2,3)/F(4,3)/F(6,3)·im2col-GEMM·직접 합성곱 선택 | algo-selection | Tencent/ncnn |
| `worker-pool-scatter` | 워커 풀에 모델 push·훈련집합 scatter 후 병렬 평가 | cpu-parallel | pymor/pymor |
| `world-count-saturation-sweep` | world 수를 바꿔 처리량·지연·최대 메모리를 측정해 포화점 선택(측정마다 별도 프로세스) | measurement | newton-physics/newton |
| `write-into-batch-slot` | 워커가 최종 배치 배열의 자기 슬롯에 직접 기록(모으기 복사 없음) | memory-layout | sail-sg/envpool |
| `xla-custom-call-env` | 환경 send/recv 를 XLA 커스텀 콜로 등록해 jax.jit 루프 안에서 호출 | jit-compilation | sail-sg/envpool, vwxyzjn/cleanrl |
| `zero-alloc-array-wrap` | 1차원 상태 벡터를 정적 크기 PtrArray 로 무할당 재해석 | memory-layout | trixi-framework/Trixi.jl |
| `zero-allocation-step-test` | 스텝 함수 할당 0 을 테스트로 강제 | verification | e271828e/Flight.jl |
| `zero-copy-framework-interop` | DLPack 으로 Warp↔JAX↔Torch 를 호스트 경유 없이 연결 | data-pipeline | LuoXueling/MechFoundry |
| `zero-point-folding-into-bias` | 입력 영점 기여(lhs_offset x 가중치 행 합)를 바이어스에 미리 접어 내부 루프에서 영점 덧셈 제거 | quantization | ARM-software/CMSIS-NN |
| `zero-redundancy-optimizer` | 옵티마이저 상태를 rank 간 분할(ZeroRedundancyOptimizer) | parallelism-data | NVIDIA/Megatron-LM, deepspeedai/DeepSpeed, facebookresearch/optimizers, karpathy/llm.c, llnl/professor |
| `zmq-ipc-req-rep-bridge` | 컨테이너-파이썬 간 ZMQ REQ/REP 를 IPC 소켓으로, 지연 응답 상관 처리 | data-pipeline | JacopoPan/aerial-autonomy-stack |
