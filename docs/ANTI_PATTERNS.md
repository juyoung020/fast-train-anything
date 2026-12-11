# 반면교사 모음

| 저장소 | 내용 | 근거 |
|---|---|---|
| [CMA-ES/pycma](../analyses/CMA-ES__pycma.md) | 평가가 싼 함수를 multiprocessing 으로 나누면 직렬화 비용이 더 크다(n_jobs=0 기본) | cma/interfaces.py |
| [CoolProp/CoolProp](../analyses/CoolProp__CoolProp.md) | 고수준 PropsSI 인터페이스는 매 호출 문자열 파싱·객체 생성 오버헤드로 표 보간 이득을 잃음(문서 경고) | Web/coolprop/Tabular.rst |
| [Cornell-RelaxML/quip-sharp](../analyses/Cornell-RelaxML__quip-sharp.md) | 저장소에 편집기 잔재(quiptools/.quiptools.cu.swp, model/#llama.py#)·빌드 산출물(egg-info)이 커밋돼 있음 | quiptools/.quiptools.cu.swp |
| [Denys88/rl_games](../analyses/Denys88__rl_games.md) | torch.compile 을 기본 on 으로 했다가 off 로 되돌림 — 컴파일 비용·호환성 문제(README 1.6.5 기록) | README.md |
| [ECLIPSE-AI4Science/gradsolve](../analyses/ECLIPSE-AI4Science__gradsolve.md) | 적응 스텝 루프를 그대로 자동미분(diffrax 체크포인트)하면 비용이 5.6–14.1배 | README.md |
| [EL4CTEO/fast-anything](../analyses/EL4CTEO__fast-anything.md) | 테스트 스위트를 프로파일 워크로드로 쓰기 — 대표 워크로드여야 함 | skills/fast-anything/SKILL.md |
| [EL4CTEO/fast-anything](../analyses/EL4CTEO__fast-anything.md) | 기록(recordings.jsonl) 편집으로 verify 통과시키기 금지 | skills/fast-anything/SKILL.md |
| [Farama-Foundation/Gymnasium-Robotics](../analyses/Farama-Foundation__Gymnasium-Robotics.md) | 구버전 mujoco_py 기반 환경을 경고만 띄우고 유지 | gymnasium_robotics/envs/robot_env.py |
| [Genesis-Embodied-AI/Genesis](../analyses/Genesis-Embodied-AI__Genesis.md) | 첫 커널 launch 의 CUDA 컨텍스트·SASS JIT 시간이 워밍업 예산을 먹어 기록 구간이 콜드스타트를 재던 문제 | tests/benchmarks/test_rigid.py |
| [IST-DASLab/marlin](../analyses/IST-DASLab__marlin.md) | 기존 4비트 커널은 배치 1에선 3.87배에 가깝지만 배치가 늘면 급감, 클럭을 낮추면 상대 속도가 더 나빠짐 — 한 점(배치 1)만 재면 속는다 | README.md |
| [IST-DASLab/sparsegpt](../analyses/IST-DASLab__sparsegpt.md) | 크기(magnitude) 기준 가지치기(--gmp)는 큰 모델에서 혼잡도가 크게 무너지는 비교 기준선으로 제공됨 | README.md |
| [ImperialCollegeLondon/FENIAX](../analyses/ImperialCollegeLondon__FENIAX.md) | 주석 처리된 @jax.jit 가 곳곳에 남아 어떤 경로가 jit 되는지 불분명 | feniax/intrinsic/dynamicShard.py |
| [ImperialCollegeLondon/PyProBE](../analyses/ImperialCollegeLondon__PyProBE.md) | lazy 결과를 실체화 없이 반복 조회하면 매번 재계산 | docs/source/examples/maximising-performance.ipynb |
| [ImperialCollegeLondon/sharpy](../analyses/ImperialCollegeLondon__sharpy.md) | balreal_iter_old 등 구판 함수가 남아 있음(새 판과 병존) | sharpy/rom/utils/librom.py |
| [JacopoPan/aerial-autonomy-stack](../analyses/JacopoPan__aerial-autonomy-stack.md) | 에피소드 리셋마다 컨테이너 재시작과 80초 실시간 초기화 - RL 샘플 효율을 지배 | aas-gym/src/aas_gym/aas_env.py |
| [JuliaControl/ControlSystemIdentification.jl](../analyses/JuliaControl__ControlSystemIdentification.jl.md) | n4sid 의 사영을 B*B' 정규방정식+svd 로 계산(코드 주석이 QR 로 개선 가능하다고 명시) - 조건수 제곱 | src/subspace.jl |
| [JustVugg/colibri](../analyses/JustVugg__colibri.md) | 격리 마이크로벤치에서 빠른 GPU 커널(shared-expert, scatter-add)이 실행·동기화·전송 때문에 종단간 94 → 110~135 s 로 느려짐 | docs/experiments/glm52-decode-failure-ledger-2026-07-31.md |
| [JustVugg/colibri](../analyses/JustVugg__colibri.md) | GPU 가 호스트 매핑 메모리를 직접 읽는 zero-copy 는 PCIe 2.8 GB/s(대량 DMA 56 GB/s 대비) | docs/experiments/glm52-decode-failure-ledger-2026-07-31.md |
| [K-Dense-AI/scientific-agent-skills](../analyses/K-Dense-AI__scientific-agent-skills.md) | 동기화 없이 CPU 타이머로 GPU 호출을 재면 enqueue 시간만 잰다 | skills/optimize-for-gpu/SKILL.md |
| [KellerJordan/Muon](../analyses/KellerJordan__Muon.md) | grad None 파라미터를 continue 로 건너뛰면 분산 all_gather 순서가 어긋나 교착 — 코드에 주석 처리된 continue 가 흔적 | muon.py |
| [KellerJordan/modded-nanogpt](../analyses/KellerJordan__modded-nanogpt.md) | inductor coordinate_descent_tuning — 컴파일 30분이라 기록에서 금지 | train_gpt.py |
| [KellerJordan/modded-nanogpt](../analyses/KellerJordan__modded-nanogpt.md) | 독립 전치 커널(대역폭 최적이어도 +10.7 s) | track_1_short/perf/kernels/mlp.py |
| [LSDOlab/aframe](../analyses/LSDOlab__aframe.md) | 전역 강성 행렬을 밀집으로 조립·풀이 — 희소 구조 미활용 | aframe/core/frame.py |
| [LSDOlab/lsdo_geo](../analyses/LSDOlab__lsdo_geo.md) | 상수 KKT를 np.linalg.inv로 명시 역행렬화(분해 재사용이 표준) | lsdo_geo/core/parameterization/parameterization_solver.py |
| [LeonardoAVONI/WingLoop](../analyses/LeonardoAVONI__WingLoop.md) | 명령 응답을 고정 wait_time 동안 busy-wait로 큐를 폴링(응답이 빨라도 항상 timer만큼 대기) | WingLoop_Library/Aswing_Director.py |
| [LeonardoAVONI/WingLoop](../analyses/LeonardoAVONI__WingLoop.md) | 파일 존재를 time.sleep(1e-8) 루프로 폴링(사실상 스핀) | WingLoop_Library/Aswing_Director.py |
| [LeonardoAVONI/WingLoop](../analyses/LeonardoAVONI__WingLoop.md) | __pycache__·Simulink slprj 빌드 산출물(.so)을 저장소에 커밋 | WingLoop_Library/slprj |
| [LuoXueling/MechFoundry](../analyses/LuoXueling__MechFoundry.md) | AMG selector SIZE_2 는 CG 반복은 줄지만 V-사이클이 비싸 벽시계 32% 증가 — 반복 수 말고 벽시계로 판단 | src/warp_wrapper/core/amgx_solver.py |
| [LuoXueling/MechFoundry](../analyses/LuoXueling__MechFoundry.md) | float16 SDF 질의가 위치 오차 4.6% 를 냈다 — 저정밀 입력은 정확도 회귀로 검증 | https://github.com/LuoXueling/MechFoundry/pull/4 |
| [M-BSquared/CorvusGCS](../analyses/M-BSquared__CorvusGCS.md) | 개발(dev) 프로파일로 성능 측정 | .opencode/agents/perf.md |
| [Mdhvince/UAV-Autonomous-control](../analyses/Mdhvince__UAV-Autonomous-control.md) | RRT* 최근접·이웃 탐색을 모든 노드 파이썬 루프 + np.linalg.norm으로(KD-tree 없음, O(n) per query) | uav_ac/planning/rrt.py |
| [Mdhvince/UAV-Autonomous-control](../analyses/Mdhvince__UAV-Autonomous-control.md) | 궤적 샘플을 시간 루프에서 다항식 행벡터 @ 계수로 점 하나씩 append(벡터화 가능) | uav_ac/planning/minimum_snap.py |
| [NVIDIA-NeMo/Emerging-Optimizers](../analyses/NVIDIA-NeMo__Emerging-Optimizers.md) | TF32 기본 정밀도로 고유값 복원 시 큰 오차 → 기울기 스파이크(primer 문서로 재현) | docs/primer/gradient_spike/tf32-eigval-precision-loss.md |
| [NVIDIA/Megatron-LM](../analyses/NVIDIA__Megatron-LM.md) | 뷰 텐서를 의사 해제 — 메모리 해제 효과 없음(단언으로 차단) | megatron/core/pipeline_parallel/schedules.py |
| [NVIDIA/TensorRT-LLM](../analyses/NVIDIA__TensorRT-LLM.md) | 0 으로 채운 입력으로 성능을 재면 실제 데이터와 결과가 다를 수 있다(README 경고) — 전력·캐시 압축 효과 | cpp/kernels/xqa/README.md |
| [NVIDIA/cutlass](../analyses/NVIDIA__cutlass.md) | TMA store 완료 전에 다음 소비자에게 순서 배리어를 넘기면 smem 덮어쓰기 | include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp (store_tail 주석) |
| [NVIDIA/nccl-tests](../analyses/NVIDIA__nccl-tests.md) | algbw 를 랭크 수가 다른 실험끼리 비교 — 랭크 수에 따라 이론 상한이 바뀜(busbw 로 비교해야 함) | doc/PERFORMANCE.md |
| [NVIDIA/nccl](../analyses/NVIDIA__nccl.md) | 한 벤치에서 좋았던 NCCL_ALGO/PROTO/CTAS 환경 변수를 운영에 고정 — 문서가 명시적으로 비권장 | docs/userguide/source/troubleshooting/performance_and_tuning.rst |
| [NVIDIA/warp](../analyses/NVIDIA__warp.md) | 정렬 안 된 vec3 배열(36B 행)을 float4 로 읽으면 넘쳐 읽기 — 벡터 경로 조건을 검사 후 사용 | warp/native/tile.h |
| [NeuroDiffGym/neurodiffeq](../analyses/NeuroDiffGym__neurodiffeq.md) | 해 보간을 점마다 구간 선형 탐색하는 이중 루프(searchsorted 미사용) | neurodiffeq/hypersolver/hypersolver.py |
| [ONSAS/ONSAS](../analyses/ONSAS__ONSAS.md) | 요소 루프 안 strcmp 문자열 분기와 구조체 필드 접근 - 인터프리터에서 요소당 고정비용이 큼 | src/core/assembler.m |
| [ONSAS/ONSAS](../analyses/ONSAS__ONSAS.md) | 최대 반복 도달을 수렴으로 처리 | src/core/convergenceTest.m |
| [OpenSCvx/OpenSCvx](../analyses/OpenSCvx__OpenSCvx.md) | qpax 백엔드는 매 호출 내부 원쌍대 상태를 새로 초기화(웜 스타트 없음) — 문서가 SCvx 성능 격차로 명시 | openscvx/solvers/qpax_ptr_solver.py (모듈 docstring "No warm-start") |
| [OpenSCvx/OpenSCvx](../analyses/OpenSCvx__OpenSCvx.md) | 그래프 색칠이 파이썬 set 이중 루프 O(n²·m) — 초기화 비용(일회성) | openscvx/discretization/sparse_utils/sparse_jacobian.py color_columns |
| [OpenVSP/OpenVSP](../analyses/OpenVSP__OpenVSP.md) | VSP_Solver.C 한 파일이 3.6만 줄 — 핫루프 수정·검토 어려움 | src/vsp_aero/Solver/VSP_Solver.C |
| [OwenTWebb/slipstream](../analyses/OwenTWebb__slipstream.md) | 잔차만으로 수렴 판정 — 깨진 표면의 공동 제트가 힘 적분을 오염시켜도 잔차는 건강해 보인다 | backend/app/runner.py |
| [PINNeAPPle-Labs/PINNeAPPle](../analyses/PINNeAPPle-Labs__PINNeAPPle.md) | 손실 값만 보고 옵티마이저 우열을 정하면 안 됨 — SSBroyden이 손실을 10배 이상 낮췄지만 rel_l2는 Adam보다 나쁨 | benchmarks/_out/ssqn_paper_benchmarks.json |
| [PINNeAPPle-Labs/PINNeAPPle](../analyses/PINNeAPPle-Labs__PINNeAPPle.md) | 두 구현을 블록 단위로 따로 재면 부하 간섭으로 속도비가 실행마다 4배까지 달라짐 | benchmarks/native_backend.py |
| [PINNeAPPle-Labs/PINNeAPPle](../analyses/PINNeAPPle-Labs__PINNeAPPle.md) | 고정 대배치 L-BFGS 600회 단일 단계가 곡률 버퍼 메모리로 며칠 스래싱 | pinneapple_neural/trainer/lbfgs_finetune.py |
| [PKU-Alignment/safety-gymnasium](../analyses/PKU-Alignment__safety-gymnasium.md) | 자연 라이다는 빈마다 mj_ray 를 파이썬 루프로 호출(빈 16개면 스텝당 16 회 C 호출 + numpy 할당) | safety_gymnasium/bases/base_task.py _obs_lidar_natural |
| [PKU-Alignment/safety-gymnasium](../analyses/PKU-Alignment__safety-gymnasium.md) | Isaac 과제에서 reset_buf.nonzero() 로 리셋 인덱스를 뽑아 매 스텝 동기화 | safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py |
| [PatWie/CppNumericalSolvers](../analyses/PatWie__CppNumericalSolvers.md) | cautious update s^T y > \|s\|²\|g\|·1e-6 가 큰 \|g\| 문제에서 유효 쌍 76% 거부(이전 구현) | include/cppoptlib/solver/lbfgs.h |
| [PatWie/CppNumericalSolvers](../analyses/PatWie__CppNumericalSolvers.md) | 반복마다 \|s^T y\|<eps 절대 검사로 rho 재계산 — 작은 스케일에서 쌍을 조용히 버리고 내적 2회 낭비(이전 구현) | include/cppoptlib/solver/lbfgs.h |
| [PegasusSimulator/PegasusSimulator](../analyses/PegasusSimulator__PegasusSimulator.md) | 차량마다 파이썬 update(dt) 에서 로터별 apply_force 를 개별 호출 — 다수 기체·대량 병렬에 부적합 | extensions/pegasus.simulator/pegasus/simulator/logic/vehicles/multirotor.py |
| [PineTreeLabs/archimedes](../analyses/PineTreeLabs__archimedes.md) | vmap 이 직렬 scan 위에 구현돼 이름과 달리 병렬 처리가 아님 | src/archimedes/_core/_function/_control_flow.py vmap |
| [PineTreeLabs/archimedes](../analyses/PineTreeLabs__archimedes.md) | 해시 불가 정적 인자를 str() 로 캐시 키화 | src/archimedes/_core/_function/_compile.py _specialize |
| [PsuAeroacoustics/OpenCOPTER](../analyses/PsuAeroacoustics__OpenCOPTER.md) | 성능 주장("fast and efficient")에 측정 수치·벤치 스크립트 없음 | README.md |
| [PufferAI/PufferLib](../analyses/PufferAI__PufferLib.md) | 스타일 가이드가 방어 코드·추상화를 줄이고 할당을 init 에 몰아넣도록 요구 — 런타임 할당은 드물게 | SKILL_ISSUES.md |
| [SciML/FiniteVolumeMethod.jl](../analyses/SciML__FiniteVolumeMethod.jl.md) | 선형 템플릿이 밀집 zeros(n+1,n+1) 로 조립 후 sparse 변환 → 노드 수 n 에 대해 메모리 O(n²) | src/specific_problems/diffusion_equation.jl |
| [SciML/FiniteVolumeMethod1D.jl](../analyses/SciML__FiniteVolumeMethod1D.jl.md) | 면 플럭스 대신 노드 루프라 D(u,x,t,p) 를 노드당 3회 중복 평가(추정: 비싼 D 일 때 낭비) | src/equations.jl |
| [SciML/FiniteVolumeMethod1D.jl](../analyses/SciML__FiniteVolumeMethod1D.jl.md) | update_rhs! 가 오른쪽 Dirichlet 값을 rhs(u[begin], t) 로 계산 — u[end] 여야 할 것으로 보임(추정: u 의존 Dirichlet 이면 버그) | src/solve.jl |
| [SciML/ModelingToolkit.jl](../analyses/SciML__ModelingToolkit.jl.md) | 함수 안에서 eval 한 함수를 바로 호출하면 world-age 오류 — RGF 또는 모듈 eval 로 우회해야 함 | docs/src/basics/Precompilation.md |
| [SciML/Optimization.jl](../analyses/SciML__Optimization.jl.md) | 2차 미분이 필요한 솔버에 SecondOrder ADtype 없이 주면 자동 생성 조합이 비효율적일 수 있다고 경고 | lib/OptimizationBase/src/cache.jl |
| [SciML/OrdinaryDiffEq.jl](../analyses/SciML__OrdinaryDiffEq.jl.md) | 강성 판정이 NaN일 때 비교식이 false가 돼 양해 솔버에 갇히던 문제(주석으로 남은 수정) | lib/OrdinaryDiffEqDefault/src/default_alg.jl |
| [Simple-Robotics/aligator](../analyses/Simple-Robotics__aligator.md) | 짧은 지평선에 병렬 condensing을 켜면 오버헤드로 더 느려짐 | doc/advanced-user-guide.md |
| [Tencent/ncnn](../analyses/Tencent__ncnn.md) | 문서 how-to-write-a-neon-optimized-op-kernel.md 는 목차만 있고 본문이 비어 있음(작성 중단) | docs/developer-guide/how-to-write-a-neon-optimized-op-kernel.md |
| [TensorAeroSpace/TensorAeroSpace](../analyses/TensorAeroSpace__TensorAeroSpace.md) | 비선형 F-16 공력 계수를 스칼라마다 RegularGridInterpolator 로 질의(호출당 배열 생성)해 RL 대량 스텝에 느림 | tensoraerospace/aerospacemodel/f16/nonlinear/angular/aero.py |
| [TensorAeroSpace/TensorAeroSpace](../analyses/TensorAeroSpace__TensorAeroSpace.md) | 배치 환경 리셋 경로의 .item()/torch.where 호스트 동기화 | tensoraerospace/envs/b747_vec_torch.py |
| [UIUC-ESDL/SPI2py](../analyses/UIUC-ESDL__SPI2py.md) | 선형 풀이에 jax.scipy cg를 허용오차·전처리 지정 없이 기본값으로 호출 | src/SPI2py/models/physics/distributed/solver.py |
| [WassimTenachi/PhySO](../analyses/WassimTenachi__PhySO.md) | 프로세스 병렬 평가가 통신 때문에 보통 더 느리다고 스스로 명시 | physo/physym/batch_execute.py |
| [YudoTLE/openballistics](../analyses/YudoTLE__openballistics.md) | "high-performance" 를 내세우지만 벤치마크·테스트가 저장소에 없음 | README.md |
| [albertstarfield/project-zephyrine](../analyses/albertstarfield__project-zephyrine.md) | volatile 곱셈 루프 하나를 high_resolution_clock으로 재고 반복당 피코초로 보고하는 마이크로벤치(워밍업·반복 통계 없음, 측정 오차가 신호보다 큼) | AdelaideZephyrineSystem/src/ModuleSensorActuator_ELP2/trickshot_bench_core.cpp |
| [alex-petrenko/sample-factory](../analyses/alex-petrenko__sample-factory.md) | 여러 장치에서 온 샘플은 cat 이 실패 — 샘플링 장치와 추론 장치 일치 전제(TODO 주석) | sample_factory/algo/sampling/inference_worker.py |
| [alibaba/MNN](../analyses/alibaba__MNN.md) | Strassen penalty 상수에 FIXME — 비용 모델 계수를 실측 보정하지 않음 | source/backend/cpu/compute/StrassenMatmulComputor.cpp |
| [alphabench/aeroid](../analyses/alphabench__aeroid.md) | 앙상블 MCMC(Goodman–Weare)가 워커를 직렬 평가 — 반쪽 앙상블은 서로 독립이라 배치/vmap 가능한데 루프로 돈다 | src/aeroid/inference.py |
| [anomalyco/rune](../analyses/anomalyco__rune.md) | 측정된 할당 원인을 보지 않고 아레나·청크 API 같은 큰 구조 변경부터 하기(문서가 프로파일 결과로 기각). | perf/streaming-commit.md |
| [apple-aiml-research/ml-ane-transformers](../analyses/apple-aiml-research__ml-ane-transformers.md) | rough_timeit 이 워밍업 없이 time.time 평균만 계산 | ane_transformers/testing_utils.py |
| [arriemeijer-creator/AeroJAX](../analyses/arriemeijer-creator__AeroJAX.md) | README가 Brinkman 벌칙법 때문에 CL/CD는 경향만 맞고 정량적으로 믿을 수 없다고 명시 — 속도 위해 정확도 포기 지점을 문서화한 예 | README.md |
| [automl/SMAC3](../analyses/automl__SMAC3.md) | v2.0 에서 pSMAC(공유 파일 병렬) 제거 — 워커 수 지정 시 dask 로 자동 병렬 | README.md |
| [bayesian-optimization/BayesianOptimization](../analyses/bayesian-optimization__BayesianOptimization.md) | register 때마다 np.concatenate 로 배열 전체 복사 — 점 n 개면 O(n²) 복사 | bayes_opt/target_space.py TargetSpace.register |
| [bayesian-optimization/BayesianOptimization](../analyses/bayesian-optimization__BayesianOptimization.md) | 매 제안마다 GP 를 처음부터 다시 맞추고 n_restarts_optimizer=5 — 관측 수가 늘면 O(n³)×6 비용, 대규모 HPO 엔 부적합 | bayes_opt/bayesian_optimization.py (GaussianProcessRegressor 설정), bayes_opt/acquisition.py _fit_gp |
| [benfred/py-spy](../analyses/benfred__py-spy.md) | 고정 주기 샘플링(에일리어싱 — issue 94) | src/timer.rs |
| [bitsandbytes-foundation/bitsandbytes](../analyses/bitsandbytes-foundation__bitsandbytes.md) | 중심값을 먼저 bf16 으로 반올림한 뒤 스케일을 곱하면 이중 반올림 오차 | csrc/gemm_4bit_sm80.cu |
| [brendangregg/FlameGraph](../analyses/brendangregg__FlameGraph.md) | 플레임 그래프 x축을 시간 흐름으로 읽음(실제는 정렬 병합) | flamegraph.pl |
| [breuerpeter/nexus](../analyses/breuerpeter__nexus.md) | 전체 실행 벽시계를 속도 지표로 쓰면 지연 커널 컴파일·초기 안정화가 섞인다 | docs/reference/benchmarking.md |
| [breuerpeter/nexus](../analyses/breuerpeter__nexus.md) | 캡처 그래프 안 센서 노이즈를 호스트 RNG로 만들면 재생마다 같은 값이 나와 추정기가 멈춘 센서로 본다 | docs/design/execution.md |
| [byuflowlab/SixDOF.jl](../analyses/byuflowlab__SixDOF.jl.md) | sixdof! 핫패스가 매 호출 [u,v,w]·3x3 관성 행렬을 힙 배열로 만들고 I \ (M - ...) 일반 풀이를 수행 — 주석에 "if we need more efficiency we can avoid allocating" TODO | src/SixDOF.jl |
| [byuflowlab/SixDOF.jl](../analyses/byuflowlab__SixDOF.jl.md) | 오일러각 운동학(tan theta, 1/cos theta)은 theta=±90°에서 특이 | src/SixDOF.jl |
| [c4dynamics/c4dynamics](../analyses/c4dynamics__c4dynamics.md) | 매 스텝 store()에서 self.X.tolist()를 파이썬 리스트에 append, __setattr__로 변수마다 배열 원소를 쓰는 개체 단위 구조라 배치·벡터화가 불가능하다 | c4dynamics/states/state.py |
| [c4dynamics/c4dynamics](../analyses/c4dynamics__c4dynamics.md) | RK4 적분이 개체 1개 파이썬 함수 호출(int3/int6) 단위라 다수 개체 시뮬에서 파이썬 오버헤드가 지배적일 것 | c4dynamics/eqm/integrate.py |
| [dagghe/pyOMA2](../analyses/dagghe__pyOMA2.md) | 기본 SSI 는 차수마다 pinv 를 다시 계산(문서가 SSI_fast 사용 권장) | src/pyoma2/functions/ssi.py |
| [deepseek-ai/DeepEP](../analyses/deepseek-ai__DeepEP.md) | PyTorch 텐서와 통신 버퍼 사이 복사 — README 는 이 복사를 없애 일반 커널의 SM 사용을 크게 줄였다고 설명 | README.md |
| [dynamicslab/hydrogym](../analyses/dynamicslab__hydrogym.md) | fp32 + BiCGStab 조합이 breakdown·NaN으로 제어 유동 발산 → 조합 거부 | hydrogym/jax/solvers/channel_fd.py |
| [dynamicslab/pysensors](../analyses/dynamicslab__pysensors.md) | 비용 제약 QR(CCQR)을 파이썬 루프로 구현 — 열 교환 R[:, [j,i]] 복사가 매 반복 전체 행 복사 | pysensors/optimizers/_ccqr.py CCQR.fit |
| [dynamicslab/pysindy](../analyses/dynamicslab__pysindy.md) | 수치 경고 발생 시 정칙화 alpha 를 암묵적으로 2배 증가 | pysindy/optimizers/stlsq.py |
| [e271828e/Flight.jl](../analyses/e271828e__Flight.jl.md) | 실시간 페이싱 대기를 바쁜 대기(busy wait)로 구현 — 주석에서도 이상적이지 않다고 인정 | lib/FlightCore/src/sim.jl (run loop, "busy wait is not ideal") |
| [emircansurucu/missile-guidance-sim](../analyses/emircansurucu__missile-guidance-sim.md) | 몬테카를로 200회 반복을 벡터화·parfor 없이 직렬 for 루프로 돌리며, 최종 스칼라 결과만 쓰면서도 sim_engine 내부에서 전체 시계열 로그 구조체를 매번 할당·기록·트림함 | monte_carlo_run.m |
| [emircansurucu/missile-guidance-sim](../analyses/emircansurucu__missile-guidance-sim.md) | 핫루프 안에서 dt 판단을 위해 engagement_geometry를 매 스텝 두 번 호출하고, strcmpi 문자열 비교를 스텝당 최대 4회 반복함 | sim_engine.m |
| [emircansurucu/missile-guidance-sim](../analyses/emircansurucu__missile-guidance-sim.md) | 수치 검증·자동 테스트가 없고 오일러 1차 적분으로 스텝 크기 수렴성 검사를 수행하지 않음 | missile_update.m |
| [erkamyaman/rust-anything](../analyses/erkamyaman__rust-anything.md) | 이식과 버그 수정을 한 변경에 섞으면 회귀와 구분 불가 — 버그도 그대로 옮기고 gate 통과 후 known-diffs.jsonl 로 따로 수정 | skills/rust-anything/SKILL.md |
| [erkamyaman/rust-anything](../analyses/erkamyaman__rust-anything.md) | cargo test 가 테스트 0개로 통과해도 증명 아님 — 기록 케이스가 증명 | skills/rust-anything/SKILL.md |
| [erkamyaman/rust-anything](../analyses/erkamyaman__rust-anything.md) | 호출당 작은 함수를 단독 이식하면 FFI 횡단 비용이 일보다 커서 느려짐 — 호출자와 같이 옮기거나 배치 | skills/rust-anything/SKILL.md |
| [esa/pygmo2](../analyses/esa__pygmo2.md) | 싼 적합도에 chunksize 없이 mp_bfe 사용 — 결정벡터마다 pickle 왕복. | pygmo/_py_bfes.py#mp_bfe.__call__ |
| [facebookresearch/HolisticTraceAnalysis](../analyses/facebookresearch__HolisticTraceAnalysis.md) | 커널 시간 합으로 GPU 사용률을 계산(스트림 겹침을 이중 계산). 구간 병합 후 계산해야 함 | hta/analyzers/breakdown_analysis.py |
| [facebookresearch/optimizers](../analyses/facebookresearch__optimizers.md) | CUDA 11.6~12.1 torch.linalg.eigh 저랭크 불안정 — 작은 start_preconditioning_step 에서 발현 | distributed_shampoo/README.md |
| [gfo-project/Gradient-Free-Optimizers](../analyses/gfo-project__Gradient-Free-Optimizers.md) | 진행 막대 렌더링이 싼 목적에서 오버헤드 → verbosity=[] 권장, 대량 반복은 memory=False 로 search_data 성장 억제 | docs/source/troubleshooting/performance.rst |
| [giovannicatalani/jax-rans](../analyses/giovannicatalani__jax-rans.md) | 기본 잔차 기준 수렴 판정은 힘이 이미 안정된 뒤에도 수천 반복을 더 돈다(forces_tol 도입 전 6000 반복). | CHANGELOG.md |
| [google-deepmind/dm_control](../analyses/google-deepmind__dm_control.md) | Composer 는 하위 스텝마다 파이썬 훅·관측 갱신을 실행 — 하위 스텝을 C 한 번으로 묶을 수 없음 | dm_control/composer/environment.py Environment.step (for i in range(self._n_sub_steps) self._substep(action)) |
| [google-deepmind/mujoco_warp](../analyses/google-deepmind__mujoco_warp.md) | cli.unroll 이 매 스텝 wp.synchronize 후 시간을 더함 — 스텝 지연이 처리량에 섞임 | mujoco_warp/_src/cli.py |
| [google-deepmind/mujoco_warp](../analyses/google-deepmind__mujoco_warp.md) | EFC 데이터를 shared memory tile 에 캐시하는 최적화는 효과 없었음(기록된 실패) | mujoco_warp/_src/solver.py |
| [hansinikb/GNSS-Dataset](../analyses/hansinikb__GNSS-Dataset.md) | Fix/Raw 로그 타임스탬프 정렬을 파이썬 while 루프 + df['col'][i] 체인 대입으로 행마다 처리(O(n) 인터프리터 루프, SettingWithCopy 경고를 warnings.filterwarnings('ignore')로 숨김). pandas.merge_asof 한 번이면 벡터화된다. | Basic_processing.py#generate_approx_labels |
| [huggingface/peft](../analyses/huggingface__peft.md) | PEFT 는 파라미터 효율이지 활성 메모리 효율이 아님 — 긴 시퀀스에선 체크포인트·청크 손실이 따로 필요 | docs/source/developer_guides/memory_efficient_training.md |
| [huggingface/trl](../analyses/huggingface__trl.md) | 어휘 청크 곱을 입력 dtype(bf16)으로 반올림 후 합산 — 스텝당 오차는 작아 보이나 엔트로피가 계속 낮아지는 편향 | trl/kernels/chunked_logprob.py |
| [huggingface/trl](../analyses/huggingface__trl.md) | 생성과 학습에 같은 GPU 를 vLLM 서버 모드로 나눠 쓰면 자원 충돌 — 서버 모드는 GPU 분리, 같은 GPU 면 colocate | docs/source/speeding_up_training.md |
| [iamaisim/ProjectAirSim](../analyses/iamaisim__ProjectAirSim.md) | 빛의 속도로 속도를 자르는 안전장치 — 발산을 숨길 수 있음 | physics/src/fast_physics.cpp |
| [jax-ml/jax](../analyses/jax-ml__jax.md) | block_until_ready 없이 시간 측정 — 비동기 디스패치 시간만 잼 | docs/async_dispatch.rst |
| [jbussemaker/SBArchOpt](../analyses/jbussemaker__SBArchOpt.md) | 숨은 제약을 단순 거부(RejectionHCStrategy)하면 실패 영역 정보가 사라져 같은 영역을 반복 제안할 수 있음 — 저장소가 예측 전략을 기본으로 둔 이유 | sb_arch_opt/algo/arch_sbo/hc_strategy.py |
| [jbussemaker/adsg-core](../analyses/jbussemaker__adsg-core.md) | 시간 상한 기반 선택에서 JIT 컴파일 시간이 섞이면 결과가 첫 실행에 좌우됨(저장소는 initialize_numba로 회피) | adsg_core/optimization/assign_enc/selector.py |
| [jgillis/fatrop_demo](../analyses/jgillis__fatrop_demo.md) | 시간 변수 하나를 모든 단계가 공유하는 Ipopt 식 정식화를 그대로 구조 솔버에 넘기면 구조 감지가 실패한다 | ipopt_nlpsol.py |
| [jjshoots/PyFlyt](../analyses/jjshoots__PyFlyt.md) | 240 Hz 물리 스텝마다 기체별 리스트 컴프리헨션 4번 + getContactPoints 결과를 파이썬 for 로 contact_array 에 기록 | PyFlyt/core/aviary.py Aviary.step |
| [jjshoots/PyFlyt](../analyses/jjshoots__PyFlyt.md) | 모터마다 applyExternalForce/applyExternalTorque 를 개별 호출(PyBullet API 왕복) | PyFlyt/core/abstractions/motors.py Motors.physics_update |
| [jjshoots/PyFlyt](../analyses/jjshoots__PyFlyt.md) | 핫패스에 np.all 범위 assert 를 매 호출 실행 | PyFlyt/core/abstractions/motors.py Motors.physics_update, lifting_surfaces.py LiftingSurfaces.physics_update |
| [jump-dev/MultiObjectiveAlgorithms.jl](../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md) | 부동소수 목적값을 그대로 정렬해 플랫폼·솔버 버전에 따라 순서가 뒤바뀜(#181) → atol 반올림 키로 해결 | src/MultiObjectiveAlgorithms.jl |
| [juyoung020/jsbsim-f16-cuda](../analyses/juyoung020__jsbsim-f16-cuda.md) | 시뮬만 빠르게 하고 학습 전체 속도 향상을 기대 — 물리 비중 18 %면 상한 1.22배 | docs/benchmarks.md |
| [juyoung020/jsbsim-f16-cuda](../analyses/juyoung020__jsbsim-f16-cuda.md) | 궤적 누적 오차로 충실도 판정 | docs/verification.md |
| [karpathy/llm.c](../analyses/karpathy__llm.c.md) | fused classifier에서 손실 계산과 기울기 덮어쓰기 사이 동기화 누락 → inf 손실(주석에 기록된 실제 버그) | llmc/fused_classifier.cuh |
| [kfxw/DiffGeo](../analyses/kfxw__DiffGeo.md) | 매 스텝 float(loss.detach().cpu()) 로 호스트 동기화(진행 표시용). 장치 누적 후 주기적으로 읽는 편이 낫다. | src/diffgeo/train_diffusion.py |
| [leadsgroup/RCAIDE_LEADS](../analyses/leadsgroup__RCAIDE_LEADS.md) | 형상과 무관한 파일 이름으로 대리모델 학습 데이터를 캐시해 낡은 데이터 재사용 위험 | RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py initialize |
| [leadsgroup/RCAIDE_LEADS](../analyses/leadsgroup__RCAIDE_LEADS.md) | 풀이 중 sys.stdout 을 바꿨다가 예외 시 복구하지 않음 | RCAIDE/Library/Mission/Solver/converge.py converge |
| [learnsyslab/gym-pybullet-drones](../analyses/learnsyslab__gym-pybullet-drones.md) | 드론마다 파이썬에서 PyBullet applyExternalForce 를 반복 호출하는 구조 - 대수 증가에 선형 이상으로 느려짐 | gym_pybullet_drones/envs/BaseAviary.py |
| [learnsyslab/gym-pybullet-drones](../analyses/learnsyslab__gym-pybullet-drones.md) | 학습 예제가 n_envs=1 로 make_vec_env 사용 - 병렬 수집 미활용 | gym_pybullet_drones/examples/learn.py |
| [learnsyslab/safe-control-gym](../analyses/learnsyslab__safe-control-gym.md) | 파이썬 루프에서 개체·하위스텝마다 PyBullet API 호출 - 수 만 물리스텝/s 상한 | safe_control_gym/envs/gym_pybullet_drones/base_aviary.py |
| [llnl/professor](../analyses/llnl__professor.md) | load_balance_inds 가 n 개 샘플마다 파이썬 루프로 rank 배정(사소하지만 벡터화 가능). | src/professor/mpi.py#load_balance_inds |
| [mathLab/EZyRB](../analyses/mathLab__EZyRB.md) | save_memory 상관행렬 계산이 원소별 이중 파이썬 루프 | ezyrb/parallel/pod.py |
| [mathworks-robotics/mujoco-simulink-blockset](../analyses/mathworks-robotics__mujoco-simulink-blockset.md) | getSensor가 센서 하나마다 뮤텍스 잠금 + std::vector push_back 할당 | src/mj.cpp |
| [mattpocock/skills](../analyses/mattpocock__skills.md) | 재현 루프 없이 코드를 읽으며 가설부터 세우기 | skills/engineering/diagnosing-bugs/SKILL.md |
| [mberto79/XCALibre.jl](../analyses/mberto79__XCALibre.jl.md) | 속도 향상 기준을 구버전 단일 코어로 잡아 배수가 커 보임(문서도 상대 비교임을 명시) | docs/src/benchmarks.md |
| [mdolab/OpenAeroStruct](../analyses/mdolab__OpenAeroStruct.md) | solve_nonlinear 와 linearize 양쪽에서 같은 AIC 행렬을 lu_factor — 분해 비용 O(n³) 중복 | openaerostruct/aerodynamics/solve_matrix.py |
| [mdolab/pygeo](../analyses/mdolab__pygeo.md) | 디버그용 J_full = JT.toarray() 같은 희소→밀집 변환 | pygeo/parameterization/DVGeo.py |
| [mdolab/pyoptsparse](../analyses/mdolab__pyoptsparse.md) | 내장 유한차분은 변수 하나씩 순차 루프(주석 'very dumb loop') — MPI 없이 쓰면 n+1(중앙차분 2n+1) 시뮬 | pyoptsparse/pyOpt_gradient.py Gradient.__call__ |
| [meco-group/CCTA-impact-2026](../analyses/meco-group__CCTA-impact-2026.md) | 실패한 반복값을 다음 주기 웜스타트로 쓰면 실패가 연쇄된다 | alvik_mpc_tutorial/mpc.py |
| [meco-group/CCTA-impact-2026](../analyses/meco-group__CCTA-impact-2026.md) | 목표 직선 보간 냉시작 추정이 장애물 근처에서 즉시 실패 | alvik_mpc_tutorial/mpc.py |
| [meco-group/impact](../analyses/meco-group__impact.md) | 쌍대 웜스타트 심볼을 바로 빈 행렬로 덮어써 hotstart 가 원시 변수만 옮긴다 | impact/mpc.py |
| [meco-group/impact](../analyses/meco-group__impact.md) | 기본 export 모드가 -O1 | impact/mpc.py |
| [microsoft/dion](../analyses/microsoft__dion.md) | int32 배치 오프셋 곱 오버플로 버그 — 수정 후 _naive_offset_probe 로 재발 방지 테스트(부정 검증) | tests/test_newton_shulz.py |
| [mit-han-lab/smoothquant](../analyses/mit-han-lab__smoothquant.md) | LLM.int8() 는 혼합 분해 때문에 FP16 보다 대개 느림 — 정확도만 맞추고 속도를 잃는 양자화의 예 | README.md |
| [mit-han-lab/tinyengine](../analyses/mit-han-lab__tinyengine.md) | CMSIS-NN 헤더 의존을 TODO로 남김, 테스트 디렉터리 없음 | TinyEngine/src/kernels/int_forward_op/patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c |
| [mlcommons/training](../analyses/mlcommons__training.md) | README 경고: 기준 구현은 최적화되지 않아 실제 성능 측정용이 아님 | README.md |
| [monemati/PX4-ROS2-Gazebo-YOLOv8](../analyses/monemati__PX4-ROS2-Gazebo-YOLOv8.md) | 프레임 콜백마다 동기 YOLO 추론 + imshow + 매 프레임 info 로그 — 추론이 느리면 큐(10)에서 프레임이 밀림 | uav_camera_det.py |
| [nasa/GlennOPT](../analyses/nasa__GlennOPT.md) | 폴링 루프에서 프로세스별 sleep으로 대기 시간이 동시 실행 수에 비례 | glennopt/base/optimizer.py |
| [nasa/SMCPy](../analyses/nasa__SMCPy.md) | log-sum-exp 를 위해 매번 전체 정렬 — 최댓값만 있으면 됨 | smcpy/smc/particles.py |
| [newton-physics/newton](../analyses/newton-physics__newton.md) | 발산하거나 접촉을 버린 run 이 빨라 보임 | docs/guide/performance.rst |
| [newton-physics/newton](../analyses/newton-physics__newton.md) | 홀수 하위스텝 이중 버퍼 캡처 → 오류 없이 시뮬 정지 | docs/guide/performance.rst |
| [newton-physics/newton](../analyses/newton-physics__newton.md) | 예제 --benchmark 는 매 프레임 동기화라 처리량 비교 부적합 | docs/guide/performance.rst |
| [nzolman/SINDy-RL_3DAirfoil](../analyses/nzolman__SINDy-RL_3DAirfoil.md) | PPO 가 단일 환경 버퍼 기반(벡터화 없음) — CFD 가 병목이라 문제 안 되지만 대리 단계도 직렬(추정) | ppo.py |
| [nzolman/sindy-rl](../analyses/nzolman__sindy-rl.md) | ray==2.6.3 에 고정, 이후 버전 미지원(README) | README.md |
| [omlins/ParallelStencil.jl](../analyses/omlins__ParallelStencil.jl.md) | GPU Array 브로드캐스트로 스텐실을 쓰면 연산마다 커널·임시배열 — 커널 작성 대비 약 20배 느림(문서 비교). | docs/src/overview.md |
| [openrocket/openrocket](../analyses/openrocket__openrocket.md) | RK 단계마다 status.clone() 과 불변 좌표 생성 — 가변 버퍼를 도입했지만 객체 할당이 핫루프에 남음 | core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java |
| [openrocket/openrocket](../analyses/openrocket__openrocket.md) | RK 단계 회전을 쿼터니언 곱으로 k별 순차 합성 — 가중합이 아닌 근사라 고차 RK의 차수가 자세에선 보장 안 될 수 있음(추정) | core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java |
| [openucx/ucx](../analyses/openucx__ucx.md) | 원본 줄에 NT 프리페치 — Modified 상태면 되돌림 쓰기로 메모리 쓰기 두 배 | src/ucs/arch/x86_64/cpu.c |
| [openxla/xla](../analyses/openxla__xla.md) | 재계산 패스 뒤 CSE 를 돌리면 재계산이 다시 합쳐져 메모리 절감이 사라짐 | xla/hlo/transforms/simplifiers/hlo_rematerialization.h |
| [peterdsharpe/AeroSandbox](../analyses/peterdsharpe__AeroSandbox.md) | solve 의 jit/expand 옵션이 문서·테스트 없이 노출("TODO document, add unit tests for jit") | aerosandbox/optimization/opti.py Opti.solve |
| [peterdsharpe/NeuralFoil](../analyses/peterdsharpe__NeuralFoil.md) | 정확도를 고정하지 않은 속도 비교는 무의미하다는 점을 README 가 직접 경고(거친 이산화로 쉽게 빨라짐) | README.md Speed 절 |
| [plasma-umass/scalene](../analyses/plasma-umass__scalene.md) | 샘플링 창 0 설정 시 매 할당 샘플 → 성능 붕괴 | src/include/sampleheap.hpp |
| [pytorch/kineto](../analyses/pytorch__kineto.md) | 프로파일 창을 길게 잡아 128MB 버퍼 초과로 뒤가 조용히 잘림 | libkineto/src/CuptiActivityApi.cpp |
| [pytorch/pytorch](../analyses/pytorch__pytorch.md) | 재컴파일 한도(recompile_limit=8) 초과 후 조용히 eager 로 떨어져 '컴파일했는데 느림' — 로그(TORCH_LOGS=recompiles)로 확인해야 함 | torch/_dynamo/config.py |
| [pytorch/pytorch](../analyses/pytorch__pytorch.md) | 동률을 개선으로 판정하면 자동 튜너가 설정 사이를 순환 | torch/_inductor/runtime/coordinate_descent_tuner.py |
| [pytorch/rl](../analyses/pytorch__rl.md) | 동기 배치 환경은 가장 느린 리셋에 전체가 대기 - 벤치에서 slow-reset 시리즈로 드러냄 | benchmarks/ASYNC_BENCHMARKS.md |
| [radarsimx/radarsimpy](../analyses/radarsimx__radarsimpy.md) | GPU 빌드의 호스트(CPU) 경로에 OpenMP 누락 → CPU 전용 빌드 대비 20배 느림 | CHANGELOG.md |
| [radarsimx/radarsimpy](../analyses/radarsimx__radarsimpy.md) | 타일 상한을 광선 개수로만 잡아 장치 메모리 초과 → 조용한 PCIe 페이징 | CHANGELOG.md |
| [radarsimx/radarsimpy](../analyses/radarsimx__radarsimpy.md) | Morton 복셀 중심이 같은 삼각형을 장면에서 지워 버리던 버그(가속 구조가 정확도를 깸) | CHANGELOG.md |
| [radarsimx/radarsimpy](../analyses/radarsimx__radarsimpy.md) | CPU 시간을 작업량으로 오해 — OpenMP spin-wait 가 누적됨 | benchmarks/bench_sbr.py |
| [sail-sg/envpool](../analyses/sail-sg__envpool.md) | 범용 ThreadPool(third_party)는 느려서 EnvPool 전용 워커 루프로 대체했다고 주석에 명시 | envpool/core/async_envpool.h |
| [samayala22/tinyvlm](../analyses/samayala22__tinyvlm.md) | LU factorize/solve 마다 info_d → info_h 복사로 매번 호스트 동기화 | vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu |
| [samayala22/tinyvlm](../analyses/samayala22__tinyvlm.md) | 경계 체크 early return 이 블록 sync 보다 앞 — 경계 블록에서 sync 불일치 가능(추정) | vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh kernel_influence |
| [sandialabs/oso-airfoils](../analyses/sandialabs__oso-airfoils.md) | 같은 kulfan.py 가 폴더마다 복제(패키지화 안 함, README 가 의도라 명시) — 수정 누락 위험 | README.md |
| [sandialabs/oso-airfoils](../analyses/sandialabs__oso-airfoils.md) | 원시 결과 3.6만 파일을 저장소에 커밋해 sparse checkout 필요 | README.md |
| [sgl-project/sglang](../analyses/sgl-project__sglang.md) | 32비트 비시간적 적재를 여러 개로 쪼개면 컴파일러가 벡터 병합을 못 하고 힌트가 사라져 HiCache 대역폭이 떨어진다(코드 주석) | python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh |
| [shacklettbp/madrona](../analyses/shacklettbp__madrona.md) | 메가커널 하나에 모든 시스템을 넣으면 가장 무거운 시스템이 레지스터 예산을 정해 나머지 occupancy를 깎음 — 그래서 설정별 메가커널 여러 개를 컴파일해 노드마다 선택 | src/mw/cuda_exec.cpp |
| [siboehm/SGEMM_CUDA](../analyses/siboehm__SGEMM_CUDA.md) | cp.async 없이 스레드를 로드/계산 역할로 나눈 2중 버퍼는 워프타일 커널보다 느림 | README.md (11번 Double Buffering 74.3%) |
| [simupy/simupy](../analyses/simupy__simupy.md) | 결과 버퍼 확장 시 np.r_ 전체 복사 | simupy/block_diagram.py |
| [smdogroup/tacs](../analyses/smdogroup__tacs.md) | 스레드 잔차 조립이 전역 뮤텍스로 더하기를 직렬화 | src/TACSAssembler_thread.cpp |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | 배치판 전체가 FP64(.double()) — 소비자 GPU에서 FP64 처리량 손해(추정), 상태·파라미터 모두 double 강제 | rotorpy/vehicles/multirotor.py BatchedMultirotorParams, examples/benchmark_batched_simulation.py get_batch_initial_states |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | GPU 벤치마크에서 torch.cuda.synchronize 없이 time.time() 측정(단, 루프 내 numpy 변환이 사실상 동기화를 강제) | examples/benchmark_batched_simulation.py main |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | 매 스텝 numpy↔torch 왕복(행동 torch.from_numpy, done/종료 판정 numpy, 환경별 파이썬 for 루프로 info·reset_idx) | rotorpy/learning/quadrotor_environments.py QuadrotorEnv.step, rotorpy/simulate.py simulate_batch |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | IMU용 statedot 을 스텝 뒤에 다시 계산(동역학을 스텝당 한 번 더 평가) | rotorpy/simulate.py simulate_batch (vehicles.statedot 호출) |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | 순차판은 scipy solve_ivp(RK45 적응형) 를 드론 1대·1스텝마다 호출 — 파이썬 콜백 오버헤드 큼 | rotorpy/vehicles/multirotor.py Multirotor.step |
| [stack-of-tasks/pinocchio](../analyses/stack-of-tasks__pinocchio.md) | 하이브리드 CPU에서 코어 종류를 고정하지 않은 병렬 측정은 틀린 결과를 낸다 | benchmark/README.md |
| [tangency-labs/fieldcraft](../analyses/tangency-labs__fieldcraft.md) | 짧은 실행(<1만 스텝)이 매 스텝 힘 이력을 리드백해 GPU가 한 제출당 한 스텝만 진행 — 작은 격자에서 고정비가 지배. | crates/lbm/src/solve.rs#run (docs/manual/fluid/gpu.md 설명) |
| [tangency-labs/fieldcraft](../analyses/tangency-labs__fieldcraft.md) | 프로파일링(timestamp query) 켠 상태의 처리량을 대표값으로 쓰기 — 디스패치마다 패스가 생겨 왜곡. | crates/lbm-gpu/tests/throughput.rs |
| [tayalmanan28/MuJoCo-Tutorial](../analyses/tayalmanan28__MuJoCo-Tutorial.md) | 도메인 랜덤화 예제가 에피소드마다 XML 에서 MjModel 을 새로 만들고 렌더러도 새로 생성 — 모델 필드만 바꾸면 됨 | examples/domain_randomization.py |
| [tayalmanan28/MuJoCo-Tutorial](../analyses/tayalmanan28__MuJoCo-Tutorial.md) | 배치 처리량 측정을 스텝마다 파이썬 루프로 호출(스캔 미사용) | tutorial/07_mjx.ipynb |
| [techwinder/flow5](../analyses/techwinder__flow5.md) | 호출마다 std::thread 생성·join (주석 처리된 QtConcurrent 흔적) — 풀 재사용 없음 | flow5-lib/analysis3d/panelanalysis.cpp |
| [the-dual-space/pymoo](../analyses/the-dual-space__pymoo.md) | 컴파일 모듈이 없을 때 stdout print 로 알리던 것을 필터 가능한 warnings 로 바꿈 | pymoo/functions/__init__.py |
| [the-dual-space/pysamoo](../analyses/the-dual-space__pysamoo.md) | pymoo==0.6.1.1 고정으로 numpy.math·cm.get_cmap 제거에 깨짐(의존성 드리프트) | docs/PERFORMANCE.md |
| [the-dual-space/pysamoo](../analyses/the-dual-space__pysamoo.md) | 아카이브 군집 LHS 에 시드 미전달 → n_max_doe 넘은 뒤에만 재현 불가 | src/pysamoo/algorithms/gpsaf.py |
| [the-dual-space/pysampling](../analyses/the-dual-space__pysampling.md) | 반복 최적화 결과를 golden 고정값으로 엄격 비교하면 numpy 빌드마다 깨짐 → 결정성·범위 검사로 대체 | tests/test_golden.py |
| [the-dual-space/pysurrogate](../analyses/the-dual-space__pysurrogate.md) | 비양정치 행렬을 숨은 nugget 증가로 몰래 고치면 하이퍼파라미터 탐색이 왜곡됨 → 명시적 noise 와 예외로 대체 | src/pysurrogate/dace/fit.py |
| [triton-lang/triton](../analyses/triton-lang__triton.md) | 제자리 갱신 커널을 restore_value 없이 자동 튜닝하면 튜닝 반복이 결과를 망침 | python/triton/runtime/autotuner.py (restore_value 문서) |
| [trixi-framework/Trixi.jl](../analyses/trixi-framework__Trixi.jl.md) | 전역 --check-bounds=no 로 벤치(구버전 Julia 에서 오히려 느려짐) | docs/src/performance.md |
| [trixi-framework/Trixi.jl](../analyses/trixi-framework__Trixi.jl.md) | PtrArray 와 Threads.@threads 혼용 시 무작위 5초 지연 Heisenbug | src/solvers/dg.jl |
| [turbo-sim/pysolver_view](../analyses/turbo-sim__pysolver_view.md) | 계측(콜백 타이머)이 켜진 실행 시간을 총 실행시간으로 보고하는 것. 저장소는 이를 피하려고 두 모드를 분리 | docs/development/timing.md |
| [turbo-sim/turboflow](../analyses/turbo-sim__turboflow.md) | 회귀 기준 데이터를 OS별로 따로 둠 — 플랫폼 간 부동소수점 차이를 허용 오차 대신 데이터 복제로 흡수 | tests/regression_data_linux, tests/regression_data_windows |
| [turbo-sim/turboflow](../analyses/turbo-sim__turboflow.md) | 최근접 운전점 탐색이 전체 이력 선형 탐색 | turboflow/axial_turbine/performance_analysis.py find_closest_operation_point |
| [turbo-sim/turboflow](../analyses/turbo-sim__turboflow.md) | LHS 표본 평가 중 예외를 bare except로 삼켜 실패 원인을 숨김 | turboflow/axial_turbine/performance_analysis.py get_initial_guess |
| [unslothai/unsloth](../analyses/unslothai__unsloth.md) | 한 행 전체(65536 폭)를 32 워프 프로그램 하나에 올리면 레지스터가 모자라 B200 에서 더 느려짐 — 작은 청크·적은 워프가 이김 | unsloth/kernels/cross_entropy_loss.py |
| [unslothai/unsloth](../analyses/unslothai__unsloth.md) | exp(x - logsumexp) - 1 을 그대로 쓰면 확신 레이블 기울기가 0 으로 사라짐 | unsloth/kernels/cross_entropy_loss.py |
| [upb-lea/gym-electric-motor](../analyses/upb-lea__gym-electric-motor.md) | 스위칭 시점마다 파이썬 리스트 컴프리헨션(u_in = [u*u_s ...])과 integrate 호출 | src/gym_electric_motor/physical_systems/physical_systems.py SCMLSystem.simulate |
| [vllm-project/vllm](../analyses/vllm-project__vllm.md) | 버킷 간격이 넓은 CUDA Graph 캡처 크기는 패딩 토큰 낭비를 만든다(코드가 unpadded/padded 를 따로 집계하는 이유) | vllm/compilation/cuda_graph.py |
| [vwxyzjn/cleanrl](../analyses/vwxyzjn__cleanrl.md) | TF_XLA_FLAGS 에 --xla_gpu_deterministic_reductions 를 켜 결정성을 얻지만 속도가 줄 수 있음 — 측정 시 설정 명시 필요(추정) | cleanrl/ppo_atari_envpool_xla_jax_scan.py |
| [wolfpld/tracy](../analyses/wolfpld__tracy.md) | 파이버 모드에서 전역 락 큐 사용 — 고빈도 존이 많으면 계측이 병목 | public/client/TracyProfiler.hpp |
