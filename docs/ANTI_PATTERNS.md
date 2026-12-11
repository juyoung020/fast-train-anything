# 반면교사 모음

| 저장소 | 내용 | 근거 |
|---|---|---|
| [AI-Hypercomputer/maxtext](../analyses/AI-Hypercomputer__maxtext.md) | 학습 루프 안 print(loss)·block_until_ready — 비동기 디스패치 깨짐 | docs/guides/data_input_pipeline/data_pipeline_perf.md |
| [ARM-software/armnn](../analyses/ARM-software__armnn.md) | FuseBatchNorm 주석 수식이 실제 코드와 다름 | src/armnn/optimizations/FuseBatchNorm.hpp |
| [Bruce-Lee-LY/cuda_hgemm](../analyses/Bruce-Lee-LY__cuda_hgemm.md) | FP16 누산 결과를 fp32 누산 cuBLAS와 "95% 이상"으로 비교 — 정밀도 조건이 다른 비교 | src/common/ptx.h (HMMA16816 f16 누산) |
| [CMA-ES/pycma](../analyses/CMA-ES__pycma.md) | 평가가 싼 함수를 multiprocessing 으로 나누면 직렬화 비용이 더 크다(n_jobs=0 기본) | cma/interfaces.py |
| [CNCKitchen/smartInfillGenerator](../analyses/CNCKitchen__smartInfillGenerator.md) | 처음에 전부 f32 로 저장했더니 세밀화할수록 더 뻣뻣해짐(f32 상쇄 잡음). 혼합 정밀도로 고쳤고 수렴 단언으로 막아 둠 | PHASE1_RESULTS.md |
| [CoolProp/CoolProp](../analyses/CoolProp__CoolProp.md) | 고수준 PropsSI 인터페이스는 매 호출 문자열 파싱·객체 생성 오버헤드로 표 보간 이득을 잃음(문서 경고) | Web/coolprop/Tabular.rst |
| [Cornell-RelaxML/quip-sharp](../analyses/Cornell-RelaxML__quip-sharp.md) | 저장소에 편집기 잔재(quiptools/.quiptools.cu.swp, model/#llama.py#)·빌드 산출물(egg-info)이 커밋돼 있음 | quiptools/.quiptools.cu.swp |
| [DEEPX-AI/dx-compiler](../analyses/DEEPX-AI__dx-compiler.md) | 컴파일러 본체 비공개 — 양자화 알고리즘(DXQ-P*) 내용을 코드로 확인 불가 | README.md |
| [DEEPX-AI/dx_rt](../analyses/DEEPX-AI__dx_rt.md) | CircularBuffer 가 Push/Pop 마다 mutex 를 잡음 — 고빈도 경로면 락 경합 가능(추정) | lib/circular_buffer.cpp |
| [DLR-RM/NeMO](../analyses/DLR-RM__NeMO.md) | 배치 이미지마다 파이썬 루프로 OpenCV PnP-RANSAC(최대 100,000 반복) 실행 | src/nemolib/model.py |
| [DLR-RM/stable-baselines3](../analyses/DLR-RM__stable-baselines3.md) | GAE 를 NumPy 역방향 파이썬 루프(버퍼 길이만큼)로 계산 | stable_baselines3/common/buffers.py |
| [Dao-AILab/flash-attention](../analyses/Dao-AILab__flash-attention.md) | 지연 max + 저정밀 P 스케일링으로 상위 확률이 포화되어 출력이 줄어든 버그(#2716) — 임계 설계 시 dtype 최대값 고려 | flash_attn/cute/flash_fwd_sm100.py (Note [Low Precision Scaling]) |
| [Dao-AILab/quack](../analyses/Dao-AILab__quack.md) | 큰 행을 레지스터에 전부 올려 대량 스필 — Liger softmax 65k 에서 처리량 급락(블로그의 NCU 분석) | media/2025-07-10-membound-sol.md (Memory throughput) |
| [Denys88/rl_games](../analyses/Denys88__rl_games.md) | torch.compile 을 기본 on 으로 했다가 off 로 되돌림 — 컴파일 비용·호환성 문제(README 1.6.5 기록) | README.md |
| [ECLIPSE-AI4Science/gradsolve](../analyses/ECLIPSE-AI4Science__gradsolve.md) | 적응 스텝 루프를 그대로 자동미분(diffrax 체크포인트)하면 비용이 5.6–14.1배 | README.md |
| [EL4CTEO/fast-anything](../analyses/EL4CTEO__fast-anything.md) | 테스트 스위트를 프로파일 워크로드로 쓰기 — 대표 워크로드여야 함 | skills/fast-anything/SKILL.md |
| [EL4CTEO/fast-anything](../analyses/EL4CTEO__fast-anything.md) | 기록(recordings.jsonl) 편집으로 verify 통과시키기 금지 | skills/fast-anything/SKILL.md |
| [Farama-Foundation/Gymnasium-Robotics](../analyses/Farama-Foundation__Gymnasium-Robotics.md) | 구버전 mujoco_py 기반 환경을 경고만 띄우고 유지 | gymnasium_robotics/envs/robot_env.py |
| [Farama-Foundation/Gymnasium](../analyses/Farama-Foundation__Gymnasium.md) | FunctionalJaxVectorEnv.step 이 jit 밖에서 jnp.any(prev_done) 로 분기하고 jnp.where 로 가변 길이 인덱스 생성 - 매 스텝 호스트 동기화, 리셋 개수마다 다른 형상 | gymnasium/envs/functional_jax_env.py |
| [Genesis-Embodied-AI/Genesis](../analyses/Genesis-Embodied-AI__Genesis.md) | 첫 커널 launch 의 CUDA 컨텍스트·SASS JIT 시간이 워밍업 예산을 먹어 기록 구간이 콜드스타트를 재던 문제 | tests/benchmarks/test_rigid.py |
| [HIPS/autograd](../analyses/HIPS__autograd.md) | 연산마다 Box 생성·딕셔너리 VJP 조회·토폴로지 정렬을 파이썬으로 수행 — 작은 연산이 많은 루프에서 파이썬 오버헤드 지배(추정) | autograd/tracer.py |
| [HazyResearch/ThunderKittens](../analyses/HazyResearch__ThunderKittens.md) | CUDA 코어에서 BF16 직접 연산은 FP32 변환 비용 때문에 FP32 보다 느림 | kernels/gemm/educational_b200/README.md (Level 01/02) |
| [IST-DASLab/marlin](../analyses/IST-DASLab__marlin.md) | 기존 4비트 커널은 배치 1에선 3.87배에 가깝지만 배치가 늘면 급감, 클럭을 낮추면 상대 속도가 더 나빠짐 — 한 점(배치 1)만 재면 속는다 | README.md |
| [IST-DASLab/sparsegpt](../analyses/IST-DASLab__sparsegpt.md) | 크기(magnitude) 기준 가지치기(--gmp)는 큰 모델에서 혼잡도가 크게 무너지는 비교 기준선으로 제공됨 | README.md |
| [ImperialCollegeLondon/FENIAX](../analyses/ImperialCollegeLondon__FENIAX.md) | 주석 처리된 @jax.jit 가 곳곳에 남아 어떤 경로가 jit 되는지 불분명 | feniax/intrinsic/dynamicShard.py |
| [ImperialCollegeLondon/PyProBE](../analyses/ImperialCollegeLondon__PyProBE.md) | lazy 결과를 실체화 없이 반복 조회하면 매번 재계산 | docs/source/examples/maximising-performance.ipynb |
| [ImperialCollegeLondon/sharpy](../analyses/ImperialCollegeLondon__sharpy.md) | balreal_iter_old 등 구판 함수가 남아 있음(새 판과 병존) | sharpy/rom/utils/librom.py |
| [Infatoshi/cuda-course](../analyses/Infatoshi__cuda-course.md) | cuBLASLt 비교 코드가 워밍업 없이 한 번 측정 | 06_CUDA_APIs/01 CUBLAS/02 cuBLASLt/02_compare.cu |
| [InternLM/xtuner](../analyses/InternLM__xtuner.md) | MoE 디코더 층 출력 경로 주석 — CPU 텐서를 pin_memory 없이 동기 복사(TODO 로 남김) | xtuner/v1/module/decoder_layer/moe_decoder_layer.py |
| [JSBSim-Team/jsbsim](../analyses/JSBSim-Team__jsbsim.md) | 표 탐색이 선형 O(n) — 큰 표·대량 개체에 비효율 | src/math/FGTable.cpp |
| [JacopoPan/aerial-autonomy-stack](../analyses/JacopoPan__aerial-autonomy-stack.md) | 에피소드 리셋마다 컨테이너 재시작과 80초 실시간 초기화 - RL 샘플 효율을 지배 | aas-gym/src/aas_gym/aas_env.py |
| [JuliaControl/ControlSystemIdentification.jl](../analyses/JuliaControl__ControlSystemIdentification.jl.md) | n4sid 의 사영을 B*B' 정규방정식+svd 로 계산(코드 주석이 QR 로 개선 가능하다고 명시) - 조건수 제곱 | src/subspace.jl |
| [JustVugg/colibri](../analyses/JustVugg__colibri.md) | 격리 마이크로벤치에서 빠른 GPU 커널(shared-expert, scatter-add)이 실행·동기화·전송 때문에 종단간 94 → 110~135 s 로 느려짐 | docs/experiments/glm52-decode-failure-ledger-2026-07-31.md |
| [JustVugg/colibri](../analyses/JustVugg__colibri.md) | GPU 가 호스트 매핑 메모리를 직접 읽는 zero-copy 는 PCIe 2.8 GB/s(대량 DMA 56 GB/s 대비) | docs/experiments/glm52-decode-failure-ledger-2026-07-31.md |
| [K-Dense-AI/scientific-agent-skills](../analyses/K-Dense-AI__scientific-agent-skills.md) | 동기화 없이 CPU 타이머로 GPU 호출을 재면 enqueue 시간만 잰다 | skills/optimize-for-gpu/SKILL.md |
| [KellerJordan/Muon](../analyses/KellerJordan__Muon.md) | grad None 파라미터를 continue 로 건너뛰면 분산 all_gather 순서가 어긋나 교착 — 코드에 주석 처리된 continue 가 흔적 | muon.py |
| [KellerJordan/modded-nanogpt](../analyses/KellerJordan__modded-nanogpt.md) | inductor coordinate_descent_tuning — 컴파일 30분이라 기록에서 금지 | train_gpt.py |
| [KellerJordan/modded-nanogpt](../analyses/KellerJordan__modded-nanogpt.md) | 독립 전치 커널(대역폭 최적이어도 +10.7 s) | track_1_short/perf/kernels/mlp.py |
| [LSDOlab/VortexAD](../analyses/LSDOlab__VortexAD.md) | 주석 처리된 이전 구현·exit()·print('yes batching') 같은 실험 흔적이 메인 솔버에 섞여 있다 | VortexAD/core/pm/source_doublet/mu_sigma_solver.py |
| [LSDOlab/aframe](../analyses/LSDOlab__aframe.md) | 전역 강성 행렬을 밀집으로 조립·풀이 — 희소 구조 미활용 | aframe/core/frame.py |
| [LSDOlab/lsdo_geo](../analyses/LSDOlab__lsdo_geo.md) | 상수 KKT를 np.linalg.inv로 명시 역행렬화(분해 재사용이 표준) | lsdo_geo/core/parameterization/parameterization_solver.py |
| [LeonardoAVONI/WingLoop](../analyses/LeonardoAVONI__WingLoop.md) | 명령 응답을 고정 wait_time 동안 busy-wait로 큐를 폴링(응답이 빨라도 항상 timer만큼 대기) | WingLoop_Library/Aswing_Director.py |
| [LeonardoAVONI/WingLoop](../analyses/LeonardoAVONI__WingLoop.md) | 파일 존재를 time.sleep(1e-8) 루프로 폴링(사실상 스핀) | WingLoop_Library/Aswing_Director.py |
| [LeonardoAVONI/WingLoop](../analyses/LeonardoAVONI__WingLoop.md) | __pycache__·Simulink slprj 빌드 산출물(.so)을 저장소에 커밋 | WingLoop_Library/slprj |
| [LuoXueling/MechFoundry](../analyses/LuoXueling__MechFoundry.md) | AMG selector SIZE_2 는 CG 반복은 줄지만 V-사이클이 비싸 벽시계 32% 증가 — 반복 수 말고 벽시계로 판단 | src/warp_wrapper/core/amgx_solver.py |
| [LuoXueling/MechFoundry](../analyses/LuoXueling__MechFoundry.md) | float16 SDF 질의가 위치 오차 4.6% 를 냈다 — 저정밀 입력은 정확도 회귀로 검증 | https://github.com/LuoXueling/MechFoundry/pull/4 |
| [M-BSquared/CorvusGCS](../analyses/M-BSquared__CorvusGCS.md) | 개발(dev) 프로파일로 성능 측정 | .opencode/agents/perf.md |
| [Maharshi-Pandya/cudacodes](../analyses/Maharshi-Pandya__cudacodes.md) | warpReduceMax에 return 문이 없음(정의되지 않은 동작) — 교육 코드도 반드시 참조 대조 테스트 | softmax/kernels/blocktiling_5.cu (warpReduceMax) |
| [Maharshi-Pandya/cudacodes](../analyses/Maharshi-Pandya__cudacodes.md) | softmax 측정에서 H2D 26ms·D2H 37ms가 커널 6.6ms보다 훨씬 큼 — 데이터는 GPU에 상주시켜야 함 | softmax/README.md |
| [Mdhvince/UAV-Autonomous-control](../analyses/Mdhvince__UAV-Autonomous-control.md) | RRT* 최근접·이웃 탐색을 모든 노드 파이썬 루프 + np.linalg.norm으로(KD-tree 없음, O(n) per query) | uav_ac/planning/rrt.py |
| [Mdhvince/UAV-Autonomous-control](../analyses/Mdhvince__UAV-Autonomous-control.md) | 궤적 샘플을 시간 루프에서 다항식 행벡터 @ 계수로 점 하나씩 append(벡터화 가능) | uav_ac/planning/minimum_snap.py |
| [MichaelTMatthews/Craftax](../analyses/MichaelTMatthews__Craftax.md) | 컴파일 시간이 길다(첫 렌더 30초, 첫 행동 20초) — 짧은 실험에서는 컴파일이 지배 | README.md |
| [ModelCloud/GPTQModel](../analyses/ModelCloud__GPTQModel.md) | 열 루프 안 .item() 이 CUDA 스트림을 열마다 드레인(이슈 #5720) — 고친 뒤 정수 표로 대체 | gptqmodel/quantization/gptq.py |
| [NVIDIA-NeMo/Emerging-Optimizers](../analyses/NVIDIA-NeMo__Emerging-Optimizers.md) | TF32 기본 정밀도로 고유값 복원 시 큰 오차 → 기울기 스파이크(primer 문서로 재현) | docs/primer/gradient_spike/tf32-eigval-precision-loss.md |
| [NVIDIA-NeMo/Megatron-Bridge](../analyses/NVIDIA-NeMo__Megatron-Bridge.md) | CUDA_DEVICE_MAX_CONNECTIONS=1 누락 시 H100에서 TP 통신이 GEMM 끝으로 밀려 겹침 실패 | docs/performance-guide.md |
| [NVIDIA-NeMo/Megatron-Bridge](../analyses/NVIDIA-NeMo__Megatron-Bridge.md) | DP 통신 겹침 실패의 흔한 원인 목록(문서 'common reason for DP communication overlap failure') | docs/performance-guide.md |
| [NVIDIA-NeMo/RL](../analyses/NVIDIA-NeMo__RL.md) | 비코로케이트 refit 에서 전체 텐서를 모든 생성 랭크로 브로드캐스트 | docs/design-docs/nccl-reshard-refit.md |
| [NVIDIA/DALI](../analyses/NVIDIA__DALI.md) | 메모리 풀 끄기(DALI_USE_DEVICE_MEM_POOL=0) — 디버깅용, 성능 급락 | docs/advanced_topics_performance_tuning.rst |
| [NVIDIA/Megatron-LM](../analyses/NVIDIA__Megatron-LM.md) | 뷰 텐서를 의사 해제 — 메모리 해제 효과 없음(단언으로 차단) | megatron/core/pipeline_parallel/schedules.py |
| [NVIDIA/Model-Optimizer](../analyses/NVIDIA__Model-Optimizer.md) | 보정기 collect 안의 torch.any assert 가 배치마다 호스트 동기화 — 학습 중 상시 보정으로 재사용하면 GPU 유휴 | modelopt/torch/quantization/calib/max.py |
| [NVIDIA/NVTX](../analyses/NVIDIA__NVTX.md) | 핫 루프에서 매번 동적 문자열(f-string)로 범위 이름 생성 | c/include/nvtx3/nvtx3.hpp |
| [NVIDIA/TensorRT-LLM](../analyses/NVIDIA__TensorRT-LLM.md) | 0 으로 채운 입력으로 성능을 재면 실제 데이터와 결과가 다를 수 있다(README 경고) — 전력·캐시 압축 효과 | cpp/kernels/xqa/README.md |
| [NVIDIA/TensorRT](../analyses/NVIDIA__TensorRT.md) | 층별 프로파일링을 켠 채 처리량을 재면 동기화 때문에 느리게 나옴 — 프로파일 실행을 분리 | samples/trtexecCommon/sampleOptions.cpp |
| [NVIDIA/TransformerEngine](../analyses/NVIDIA__TransformerEngine.md) | 사용자 함수 amax_compute_algo 는 융합 갱신 커널을 못 써 텐서마다 비융합 갱신으로 떨어짐 | transformer_engine/pytorch/quantization.py |
| [NVIDIA/accelerated-computing-hub](../analyses/NVIDIA__accelerated-computing-hub.md) | pageable 호스트 메모리로 비동기 복사를 기대 — 실제로는 동기화 | tutorials/cuda-cpp/notebooks/02.04-Pinned-Memory |
| [NVIDIA/cutlass](../analyses/NVIDIA__cutlass.md) | TMA store 완료 전에 다음 소비자에게 순서 배리어를 넘기면 smem 덮어쓰기 | include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp (store_tail 주석) |
| [NVIDIA/nccl-tests](../analyses/NVIDIA__nccl-tests.md) | algbw 를 랭크 수가 다른 실험끼리 비교 — 랭크 수에 따라 이론 상한이 바뀜(busbw 로 비교해야 함) | doc/PERFORMANCE.md |
| [NVIDIA/nccl](../analyses/NVIDIA__nccl.md) | 한 벤치에서 좋았던 NCCL_ALGO/PROTO/CTAS 환경 변수를 운영에 고정 — 문서가 명시적으로 비권장 | docs/userguide/source/troubleshooting/performance_and_tuning.rst |
| [NVIDIA/nvbench](../analyses/NVIDIA__nvbench.md) | 측정 대상 안에서 cudaDeviceSynchronize → 블로킹 커널과 교착(타임아웃 경고 메시지) | nvbench/blocking_kernel.cu |
| [NVIDIA/physicsnemo](../analyses/NVIDIA__physicsnemo.md) | 반복 솔버 수렴 검사를 매 반복 호스트로 읽으면 동기화 지옥 — 여기선 k회마다만 검사 | physicsnemo/datapipes/benchmarks/darcy.py |
| [NVIDIA/skills](../analyses/NVIDIA__skills.md) | CPU 측정이나 소스 검토만으로 GPU 가속을 주장 | skills/newton-performance/SKILL.md |
| [NVIDIA/warp](../analyses/NVIDIA__warp.md) | 정렬 안 된 vec3 배열(36B 행)을 float4 로 읽으면 넘쳐 읽기 — 벡터 경로 조건을 검사 후 사용 | warp/native/tile.h |
| [NeuroDiffGym/neurodiffeq](../analyses/NeuroDiffGym__neurodiffeq.md) | 해 보간을 점마다 구간 선형 탐색하는 이중 루프(searchsorted 미사용) | neurodiffeq/hypersolver/hypersolver.py |
| [ONSAS/ONSAS](../analyses/ONSAS__ONSAS.md) | 요소 루프 안 strcmp 문자열 분기와 구조체 필드 접근 - 인터프리터에서 요소당 고정비용이 큼 | src/core/assembler.m |
| [ONSAS/ONSAS](../analyses/ONSAS__ONSAS.md) | 최대 반복 도달을 수렴으로 처리 | src/core/convergenceTest.m |
| [OpenRLHF/OpenRLHF](../analyses/OpenRLHF__OpenRLHF.md) | 동기식 RLHF 에서 생성(80%) 동안 학습 GPU 대기 — 비동기나 코로케이트로 숨겨야 함 | README.md |
| [OpenSCvx/OpenSCvx](../analyses/OpenSCvx__OpenSCvx.md) | qpax 백엔드는 매 호출 내부 원쌍대 상태를 새로 초기화(웜 스타트 없음) — 문서가 SCvx 성능 격차로 명시 | openscvx/solvers/qpax_ptr_solver.py (모듈 docstring "No warm-start") |
| [OpenSCvx/OpenSCvx](../analyses/OpenSCvx__OpenSCvx.md) | 그래프 색칠이 파이썬 set 이중 루프 O(n²·m) — 초기화 비용(일회성) | openscvx/discretization/sparse_utils/sparse_jacobian.py color_columns |
| [OpenSourceAWE/VortexStepMethod.jl](../analyses/OpenSourceAWE__VortexStepMethod.jl.md) | 파이썬 대비 속도는 주석에만 기록, 파이썬 측정 재현 코드 없음 | test/bench_solve.jl |
| [OpenVSP/OpenVSP](../analyses/OpenVSP__OpenVSP.md) | VSP_Solver.C 한 파일이 3.6만 줄 — 핫루프 수정·검토 어려움 | src/vsp_aero/Solver/VSP_Solver.C |
| [OwenTWebb/slipstream](../analyses/OwenTWebb__slipstream.md) | 잔차만으로 수렴 판정 — 깨진 표면의 공동 제트가 힘 적분을 오염시켜도 잔차는 건강해 보인다 | backend/app/runner.py |
| [PINNeAPPle-Labs/PINNeAPPle](../analyses/PINNeAPPle-Labs__PINNeAPPle.md) | 손실 값만 보고 옵티마이저 우열을 정하면 안 됨 — SSBroyden이 손실을 10배 이상 낮췄지만 rel_l2는 Adam보다 나쁨 | benchmarks/_out/ssqn_paper_benchmarks.json |
| [PINNeAPPle-Labs/PINNeAPPle](../analyses/PINNeAPPle-Labs__PINNeAPPle.md) | 두 구현을 블록 단위로 따로 재면 부하 간섭으로 속도비가 실행마다 4배까지 달라짐 | benchmarks/native_backend.py |
| [PINNeAPPle-Labs/PINNeAPPle](../analyses/PINNeAPPle-Labs__PINNeAPPle.md) | 고정 대배치 L-BFGS 600회 단일 단계가 곡률 버퍼 메모리로 며칠 스래싱 | pinneapple_neural/trainer/lbfgs_finetune.py |
| [PKU-Alignment/safety-gymnasium](../analyses/PKU-Alignment__safety-gymnasium.md) | 자연 라이다는 빈마다 mj_ray 를 파이썬 루프로 호출(빈 16개면 스텝당 16 회 C 호출 + numpy 할당) | safety_gymnasium/bases/base_task.py _obs_lidar_natural |
| [PKU-Alignment/safety-gymnasium](../analyses/PKU-Alignment__safety-gymnasium.md) | Isaac 과제에서 reset_buf.nonzero() 로 리셋 인덱스를 뽑아 매 스텝 동기화 | safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py |
| [PaddlePaddle/Paddle-Lite](../analyses/PaddlePaddle__Paddle-Lite.md) | 커널 선택 분기에 특정 고객 충돌 회피 주석("fix xiaodu run crash") — 근본 원인 대신 분기 추가 | lite/backends/arm/math/packed_sgemm.cc |
| [PatWie/CppNumericalSolvers](../analyses/PatWie__CppNumericalSolvers.md) | cautious update s^T y > \|s\|²\|g\|·1e-6 가 큰 \|g\| 문제에서 유효 쌍 76% 거부(이전 구현) | include/cppoptlib/solver/lbfgs.h |
| [PatWie/CppNumericalSolvers](../analyses/PatWie__CppNumericalSolvers.md) | 반복마다 \|s^T y\|<eps 절대 검사로 rho 재계산 — 작은 스케일에서 쌍을 조용히 버리고 내적 2회 낭비(이전 구현) | include/cppoptlib/solver/lbfgs.h |
| [PegasusSimulator/PegasusSimulator](../analyses/PegasusSimulator__PegasusSimulator.md) | 차량마다 파이썬 update(dt) 에서 로터별 apply_force 를 개별 호출 — 다수 기체·대량 병렬에 부적합 | extensions/pegasus.simulator/pegasus/simulator/logic/vehicles/multirotor.py |
| [PineTreeLabs/archimedes](../analyses/PineTreeLabs__archimedes.md) | vmap 이 직렬 scan 위에 구현돼 이름과 달리 병렬 처리가 아님 | src/archimedes/_core/_function/_control_flow.py vmap |
| [PineTreeLabs/archimedes](../analyses/PineTreeLabs__archimedes.md) | 해시 불가 정적 인자를 str() 로 캐시 키화 | src/archimedes/_core/_function/_compile.py _specialize |
| [PsuAeroacoustics/OpenCOPTER](../analyses/PsuAeroacoustics__OpenCOPTER.md) | 성능 주장("fast and efficient")에 측정 수치·벤치 스크립트 없음 | README.md |
| [PufferAI/PufferLib](../analyses/PufferAI__PufferLib.md) | 스타일 가이드가 방어 코드·추상화를 줄이고 할당을 init 에 몰아넣도록 요구 — 런타임 할당은 드물게 | SKILL_ISSUES.md |
| [RRZE-HPC/likwid](../analyses/RRZE-HPC__likwid.md) | 스레드 고정 없이 대역폭 측정(OS 이동·NUMA 원격 접근으로 결과 흔들림) | src/pthread-overload/pthread-overload.c |
| [RobotLocomotion/drake](../analyses/RobotLocomotion__drake.md) | 벤치 결과에 git 해시·플랫폼 정보가 아직 기록되지 않음(README 자인) | multibody/benchmarking/README.md |
| [RocketPy-Team/RocketPy](../analyses/RocketPy-Team__RocketPy.md) | 예전 워커별 시드 방식은 워커 수에 따라 표본이 달라졌음(주석으로 남김) | rocketpy/simulation/monte_carlo.py |
| [SafeAILab/EAGLE](../analyses/SafeAILab__EAGLE.md) | 트리 마스크를 mask_index.tolist() 후 파이썬 루프로 CPU 에서 만든다 — 매 스텝 호스트 동기화와 파이썬 후처리(참조 구현의 한계, vLLM·SGLang 은 GPU 커널로 대체) | eagle/model/cnets.py |
| [SciML/FiniteVolumeMethod.jl](../analyses/SciML__FiniteVolumeMethod.jl.md) | 선형 템플릿이 밀집 zeros(n+1,n+1) 로 조립 후 sparse 변환 → 노드 수 n 에 대해 메모리 O(n²) | src/specific_problems/diffusion_equation.jl |
| [SciML/FiniteVolumeMethod1D.jl](../analyses/SciML__FiniteVolumeMethod1D.jl.md) | 면 플럭스 대신 노드 루프라 D(u,x,t,p) 를 노드당 3회 중복 평가(추정: 비싼 D 일 때 낭비) | src/equations.jl |
| [SciML/FiniteVolumeMethod1D.jl](../analyses/SciML__FiniteVolumeMethod1D.jl.md) | update_rhs! 가 오른쪽 Dirichlet 값을 rhs(u[begin], t) 로 계산 — u[end] 여야 할 것으로 보임(추정: u 의존 Dirichlet 이면 버그) | src/solve.jl |
| [SciML/ModelingToolkit.jl](../analyses/SciML__ModelingToolkit.jl.md) | 함수 안에서 eval 한 함수를 바로 호출하면 world-age 오류 — RGF 또는 모듈 eval 로 우회해야 함 | docs/src/basics/Precompilation.md |
| [SciML/NonlinearSolve.jl](../analyses/SciML__NonlinearSolve.jl.md) | GPU 커널에 일반 NonlinearSolve.jl 풀 캐시 알고리즘이나 가변 배열(Vector)을 넣거나, 반대로 소형(<=200 방정식) 다중 파라미터 스윕을 GPUArray 연산별 커널 연쇄로 실행하면 커널 런치 오버헤드로 성능이 크게 저하됨 | docs/src/tutorials/nonlinear_solve_gpus.md |
| [SciML/NonlinearSolve.jl](../analyses/SciML__NonlinearSolve.jl.md) | 비선형 잔차 함수에서 매 호출 새 배열을 할당(out-of-place Vector)하거나, 소형 시스템에 StaticArrays 대신 힙 Vector를 쓰면 뉴턴 반복마다 불필요한 GC 할당이 누적됨 | docs/src/tutorials/code_optimization.md |
| [SciML/Optimization.jl](../analyses/SciML__Optimization.jl.md) | 2차 미분이 필요한 솔버에 SecondOrder ADtype 없이 주면 자동 생성 조합이 비효율적일 수 있다고 경고 | lib/OptimizationBase/src/cache.jl |
| [SciML/OrdinaryDiffEq.jl](../analyses/SciML__OrdinaryDiffEq.jl.md) | 강성 판정이 NaN일 때 비교식이 false가 돼 양해 솔버에 갇히던 문제(주석으로 남은 수정) | lib/OrdinaryDiffEqDefault/src/default_alg.jl |
| [Simple-Robotics/aligator](../analyses/Simple-Robotics__aligator.md) | 짧은 지평선에 병렬 condensing을 켜면 오버헤드로 더 느려짐 | doc/advanced-user-guide.md |
| [THUDM/slime](../analyses/THUDM__slime.md) | RL 에서 GPU 를 더 넣으면 빨라진다는 가정 — 최장 샘플 디코딩 지연은 줄지 않음 | docs/en/blogs/release_v0.1.0.md |
| [Tencent/ncnn](../analyses/Tencent__ncnn.md) | 문서 how-to-write-a-neon-optimized-op-kernel.md 는 목차만 있고 본문이 비어 있음(작성 중단) | docs/developer-guide/how-to-write-a-neon-optimized-op-kernel.md |
| [TensorAeroSpace/TensorAeroSpace](../analyses/TensorAeroSpace__TensorAeroSpace.md) | 비선형 F-16 공력 계수를 스칼라마다 RegularGridInterpolator 로 질의(호출당 배열 생성)해 RL 대량 스텝에 느림 | tensoraerospace/aerospacemodel/f16/nonlinear/angular/aero.py |
| [TensorAeroSpace/TensorAeroSpace](../analyses/TensorAeroSpace__TensorAeroSpace.md) | 배치 환경 리셋 경로의 .item()/torch.where 호스트 동기화 | tensoraerospace/envs/b747_vec_torch.py |
| [UCBCFD/AirDbM](../analyses/UCBCFD__AirDbM.md) | 평가 1회마다 디렉터리 복사 + 파이썬 프로세스 생성 + DB 전체 로드 + XFOIL 파일 입출력 — 전·후처리가 해석 못지않게 무거운 구조(추정) | airfoil_wrapper.m |
| [UCBCFD/AirDbM](../analyses/UCBCFD__AirDbM.md) | xfoil_alpha 가 aseq 실행마다 rm·system 셸 호출을 여러 번 — 프로세스 생성 비용 누적 | airfoilEval/xfoil_alpha.m |
| [UIUC-ESDL/SPI2py](../analyses/UIUC-ESDL__SPI2py.md) | 선형 풀이에 jax.scipy cg를 허용오차·전처리 지정 없이 기본값으로 호출 | src/SPI2py/models/physics/distributed/solver.py |
| [WassimTenachi/PhySO](../analyses/WassimTenachi__PhySO.md) | 프로세스 병렬 평가가 통신 때문에 보통 더 느리다고 스스로 명시 | physo/physym/batch_execute.py |
| [YudoTLE/openballistics](../analyses/YudoTLE__openballistics.md) | "high-performance" 를 내세우지만 벤치마크·테스트가 저장소에 없음 | README.md |
| [airockchip/rknn-toolkit2](../analyses/airockchip__rknn-toolkit2.md) | 핵심 변환기·런타임이 바이너리 휠/so 로만 배포되어 동작을 코드로 검증할 수 없음 | README.md |
| [albertstarfield/project-zephyrine](../analyses/albertstarfield__project-zephyrine.md) | volatile 곱셈 루프 하나를 high_resolution_clock으로 재고 반복당 피코초로 보고하는 마이크로벤치(워밍업·반복 통계 없음, 측정 오차가 신호보다 큼) | AdelaideZephyrineSystem/src/ModuleSensorActuator_ELP2/trickshot_bench_core.cpp |
| [alex-petrenko/sample-factory](../analyses/alex-petrenko__sample-factory.md) | 여러 장치에서 온 샘플은 cat 이 실패 — 샘플링 장치와 추론 장치 일치 전제(TODO 주석) | sample_factory/algo/sampling/inference_worker.py |
| [alibaba/MNN](../analyses/alibaba__MNN.md) | Strassen penalty 상수에 FIXME — 비용 모델 계수를 실측 보정하지 않음 | source/backend/cpu/compute/StrassenMatmulComputor.cpp |
| [alibaba/Pai-Megatron-Patch](../analyses/alibaba__Pai-Megatron-Patch.md) | 업스트림 Megatron 특정 커밋의 optimizer offload 버그 — 레시피가 패치 파일로 우회 | megatron_patch/fixes/optimizer_offloading/fix_optimizer_offloading.patch |
| [allenai/OLMo-core](../analyses/allenai__OLMo-core.md) | 매 스텝 지표 로깅 — 호스트-장치 동기로 처리량 저하(문서가 직접 지적) | src/olmo_core/train/trainer.py |
| [alphabench/aeroid](../analyses/alphabench__aeroid.md) | 앙상블 MCMC(Goodman–Weare)가 워커를 직렬 평가 — 반쪽 앙상블은 서로 독립이라 배치/vmap 가능한데 루프로 돈다 | src/aeroid/inference.py |
| [andikleen/pmu-tools](../analyses/andikleen__pmu-tools.md) | 정상 상태가 아닌 작업에 다중화 카운터를 쓰고 비율을 신뢰 | toplev.py |
| [anomalyco/rune](../analyses/anomalyco__rune.md) | 측정된 할당 원인을 보지 않고 아레나·청크 API 같은 큰 구조 변경부터 하기(문서가 프로파일 결과로 기각). | perf/streaming-commit.md |
| [apple-aiml-research/ml-ane-transformers](../analyses/apple-aiml-research__ml-ane-transformers.md) | rough_timeit 이 워밍업 없이 time.time 평균만 계산 | ane_transformers/testing_utils.py |
| [apple-aiml-research/ml-cross-entropy](../analyses/apple-aiml-research__ml-cross-entropy.md) | torch.compile 구현은 가장 빠를 수 있지만 메모리를 가장 많이 씀 — 참조·Triton 없는 환경용 | README.md |
| [apple-aiml-research/ml-stable-diffusion](../analyses/apple-aiml-research__ml-stable-diffusion.md) | reduceMemory 옵션은 모델을 매번 로드·해제해 종단 지연이 최대 2초 늘어남 | README.md |
| [apple/axlearn](../analyses/apple__axlearn.md) | SparseCore allreduce 오프로드 품질 차이(주석) — 속도 플래그도 정확도 검증 필요 | axlearn/common/compiler_options.py |
| [areal-project/AReaL](../analyses/areal-project__AReaL.md) | 동기 RL 은 긴 롤아웃 동안 GPU 를 놀림 | docs/en/algorithms/async.md |
| [arriemeijer-creator/AeroJAX](../analyses/arriemeijer-creator__AeroJAX.md) | README가 Brinkman 벌칙법 때문에 CL/CD는 경향만 맞고 정량적으로 믿을 수 없다고 명시 — 속도 위해 정확도 포기 지점을 문서화한 예 | README.md |
| [astroautomata/PySR](../analyses/astroautomata__PySR.md) | 버전 벤치 표가 노드가 완전 점유되지 않은 공유 클러스터에서 측정됨(본인 명시) — 잡음 가능 | benchmarks/README.md |
| [astroautomata/SymTorch](../analyses/astroautomata__SymTorch.md) | benchmark_symbolicmodel.py 가 반복마다 torch.cuda.synchronize 를 호출해 동기화 비용이 측정에 섞인다(pinn_timing.py 는 묶음 앞뒤만). | benchmarking/benchmark_symbolicmodel.py |
| [astroautomata/SymTorch](../analyses/astroautomata__SymTorch.md) | pinn_timing.py 가 존재하지 않는 SymbolicMLP 를 import 하고 정의되지 않은 MLP_SR 을 사용 — 낡은 API 로 남아 실행 불가(추정: 이름 변경 전 스크립트). | case_studies/pinn_demo/pinn_timing.py |
| [astroautomata/SymTorch](../analyses/astroautomata__SymTorch.md) | 수식 모드 forward 가 출력 차원별 파이썬 루프 + torch.stack, 폭 4 같은 작은 블록에서도 차원 수만큼 런치. | src/symtorch/SymbolicModel.py |
| [automl/SMAC3](../analyses/automl__SMAC3.md) | v2.0 에서 pSMAC(공유 파일 병렬) 제거 — 워커 수 지정 시 dask 로 자동 병렬 | README.md |
| [axolotl-ai-cloud/axolotl](../analyses/axolotl-ai-cloud__axolotl.md) | 프로세스 안에만 autotune 결과를 두면 매 실행·매 랭크 재측정 → EP 장벽에서 스트래글러 | src/axolotl/integrations/kernels/README.md |
| [bayesian-optimization/BayesianOptimization](../analyses/bayesian-optimization__BayesianOptimization.md) | register 때마다 np.concatenate 로 배열 전체 복사 — 점 n 개면 O(n²) 복사 | bayes_opt/target_space.py TargetSpace.register |
| [bayesian-optimization/BayesianOptimization](../analyses/bayesian-optimization__BayesianOptimization.md) | 매 제안마다 GP 를 처음부터 다시 맞추고 n_restarts_optimizer=5 — 관측 수가 늘면 O(n³)×6 비용, 대규모 HPO 엔 부적합 | bayes_opt/bayesian_optimization.py (GaussianProcessRegressor 설정), bayes_opt/acquisition.py _fit_gp |
| [benfred/py-spy](../analyses/benfred__py-spy.md) | 고정 주기 샘플링(에일리어싱 — issue 94) | src/timer.rs |
| [bheisler/criterion.rs](../analyses/bheisler__criterion.rs.md) | 상수 오버헤드가 섞인 평균 시간만 보고(선형 회귀 기울기를 써야 함) | src/analysis/mod.rs |
| [bitsandbytes-foundation/bitsandbytes](../analyses/bitsandbytes-foundation__bitsandbytes.md) | 중심값을 먼저 bf16 으로 반올림한 뒤 스케일을 곱하면 이중 반올림 오차 | csrc/gemm_4bit_sm80.cu |
| [bold-lab-ai/JaxMARL](../analyses/bold-lab-ai__JaxMARL.md) | 코드 주석에 'get collision forces ... BUG' 표기가 남아 있음 — 원본과 차이 가능성 | jaxmarl/environments/mpe/simple.py |
| [brendangregg/FlameGraph](../analyses/brendangregg__FlameGraph.md) | 플레임 그래프 x축을 시간 흐름으로 읽음(실제는 정렬 병합) | flamegraph.pl |
| [breuerpeter/nexus](../analyses/breuerpeter__nexus.md) | 전체 실행 벽시계를 속도 지표로 쓰면 지연 커널 컴파일·초기 안정화가 섞인다 | docs/reference/benchmarking.md |
| [breuerpeter/nexus](../analyses/breuerpeter__nexus.md) | 캡처 그래프 안 센서 노이즈를 호스트 RNG로 만들면 재생마다 같은 값이 나와 추정기가 멈춘 센서로 본다 | docs/design/execution.md |
| [bytedance/flux](../analyses/bytedance__flux.md) | torch 기준선이 최적화되지 않은 상태라 배수가 과장될 수 있다(문서가 스스로 명시) | docs/performance.md |
| [byuflowlab/SixDOF.jl](../analyses/byuflowlab__SixDOF.jl.md) | sixdof! 핫패스가 매 호출 [u,v,w]·3x3 관성 행렬을 힙 배열로 만들고 I \ (M - ...) 일반 풀이를 수행 — 주석에 "if we need more efficiency we can avoid allocating" TODO | src/SixDOF.jl |
| [byuflowlab/SixDOF.jl](../analyses/byuflowlab__SixDOF.jl.md) | 오일러각 운동학(tan theta, 1/cos theta)은 theta=±90°에서 특이 | src/SixDOF.jl |
| [byuflowlab/flightlab](../analyses/byuflowlab__flightlab.md) | flightlab/vlm/analyses.py에서 5개 미분 우변(alpha, beta, p, q, r)을 딕셔너리 컴프리헨션으로 sla.lu_solve를 5번 개별 호출해 BLAS-3 다중 우변 일괄 풀이 기회를 일부 놓침(추정) | flightlab/vlm/analyses.py |
| [c4dynamics/c4dynamics](../analyses/c4dynamics__c4dynamics.md) | 매 스텝 store()에서 self.X.tolist()를 파이썬 리스트에 append, __setattr__로 변수마다 배열 원소를 쓰는 개체 단위 구조라 배치·벡터화가 불가능하다 | c4dynamics/states/state.py |
| [c4dynamics/c4dynamics](../analyses/c4dynamics__c4dynamics.md) | RK4 적분이 개체 1개 파이썬 함수 호출(int3/int6) 단위라 다수 개체 시뮬에서 파이썬 오버헤드가 지배적일 것 | c4dynamics/eqm/integrate.py |
| [camUrban/PteraSoftware](../analyses/camUrban__PteraSoftware.md) | 5.2.0 이 작은 정상 구성에서 5.1.0 대비 0.80배 — 작은 문제 회귀를 구성별 차트로 드러냄(저장소가 원인 미기재) | docs/_static/benchmarks/solver_run_time.csv |
| [casadi/casadi](../analyses/casadi__casadi.md) | openmp/thread 맵이 빌드 옵션 없으면 조용히(경고만) 직렬 | casadi/core/map.cpp |
| [dagghe/pyOMA2](../analyses/dagghe__pyOMA2.md) | 기본 SSI 는 차수마다 pinv 를 다시 계산(문서가 SSI_fast 사용 권장) | src/pyoma2/functions/ssi.py |
| [deepseek-ai/3FS](../analyses/deepseek-ai__3FS.md) | FUSE read 경로로 작은 임의 읽기 — 커널 스핀락 경합으로 약 400K IOPS 에서 멈춤 | docs/design_notes.md |
| [deepseek-ai/DeepEP](../analyses/deepseek-ai__DeepEP.md) | PyTorch 텐서와 통신 버퍼 사이 복사 — README 는 이 복사를 없애 일반 커널의 SM 사용을 크게 줄였다고 설명 | README.md |
| [deepseek-ai/DeepGEMM](../analyses/deepseek-ai__DeepGEMM.md) | FP8 캐스팅·전치를 별도 PyTorch 연산으로 하면 느림 — 앞 커널에 융합하라고 README 가 명시 | README.md (Interfaces/Notices) |
| [deepseek-ai/DeepInfer](../analyses/deepseek-ai__DeepInfer.md) | CP 는 DP 대비 최대 5% 느리고 EP 부하 균형을 악화 — 운영에서 미사용 | doc/inference_deployment_qa.md |
| [deepseek-ai/DeepInfer](../analyses/deepseek-ai__DeepInfer.md) | TP 는 통신 비용이 커 메모리·SLA 가 허락하면 쓰지 않음 | doc/inference_deployment_qa.md |
| [deepseek-ai/DeepSeek-V3](../analyses/deepseek-ai__DeepSeek-V3.md) | 데모 MoE.forward 는 전문가마다 파이썬 루프+bincount().tolist() 호스트 동기화 — 성능 경로 아님 | inference/model.py |
| [dietmarwo/SQP-craft](../analyses/dietmarwo__SQP-craft.md) | 남은 회귀(Clarabel orbit-20 230→244 ms, CSR 커널 4% 느림)를 숨기지 않고 공개. 회귀를 감추지 않는 방식의 모범 | docs/performance-30/RESULTS.md |
| [djl11/ivy](../analyses/djl11__ivy.md) | README 성능 비교가 워밍업 없는 time.time() 단발 측정이고 원 함수만 첫 호출 비용을 포함 | ivy/tracer/README.md |
| [dunnolab/xland-minigrid](../analyses/dunnolab__xland-minigrid.md) | vmap 하 lax.switch 가 모든 규칙을 평가 — 저자 주석 'very costly' | src/xminigrid/core/rules.py |
| [dustbowlair424/NavCore-Pixhawk](../analyses/dustbowlair424__NavCore-Pixhawk.md) | 칼만 이득을 np.linalg.inv(S) 로 직접 역행렬, 공분산 갱신을 (I-KH)P 로 — Joseph 형식이 아니라 수치적 대칭·양정치 손실 위험 | src/ekf_core.py update_baro / update_mag |
| [dustbowlair424/NavCore-Pixhawk](../analyses/dustbowlair424__NavCore-Pixhawk.md) | 상태 야코비안 일부를 유한차분(eps)으로 계산 | src/ekf_core.py _compute_F |
| [dynamicslab/hydrogym](../analyses/dynamicslab__hydrogym.md) | fp32 + BiCGStab 조합이 breakdown·NaN으로 제어 유동 발산 → 조합 거부 | hydrogym/jax/solvers/channel_fd.py |
| [dynamicslab/pysensors](../analyses/dynamicslab__pysensors.md) | 비용 제약 QR(CCQR)을 파이썬 루프로 구현 — 열 교환 R[:, [j,i]] 복사가 매 반복 전체 행 복사 | pysensors/optimizers/_ccqr.py CCQR.fit |
| [dynamicslab/pysindy](../analyses/dynamicslab__pysindy.md) | 수치 경고 발생 시 정칙화 alpha 를 암묵적으로 2배 증가 | pysindy/optimizers/stlsq.py |
| [e271828e/Flight.jl](../analyses/e271828e__Flight.jl.md) | 실시간 페이싱 대기를 바쁜 대기(busy wait)로 구현 — 주석에서도 이상적이지 않다고 인정 | lib/FlightCore/src/sim.jl (run loop, "busy wait is not ideal") |
| [e271828e/Redstone.jl](../analyses/e271828e__Redstone.jl.md) | 단일 컴포넌트 배열 크기가 512 원소를 넘으면 리프 단위 컴파일 전개가 과도해져 컴파일 시간이 급증(n=2000 미실행) | design/reports/20261210_pathsim_comparison/report.md |
| [e271828e/Redstone.jl](../analyses/e271828e__Redstone.jl.md) | 명시적 적분기(RK4, Heun, BS3)만 제공해 Robertson 같은 강성(stiff) 문제에서는 암시적 풀이기 대비 약 80배 느림(5.5 s vs 0.07 s) | design/reports/20261210_pathsim_comparison/report.md |
| [e271828e/Redstone.jl](../analyses/e271828e__Redstone.jl.md) | 런타임 데이터 플레인 스냅샷 발행(publish!)마다 힙 할당이 발생해 실시간 데드라인에 GC 지터를 유발할 수 있음(오픈 이슈로 명시) | design/reports/20261210_pathsim_comparison/report.md |
| [ekondis/mixbench](../analyses/ekondis__mixbench.md) | 결과 미사용 커널(컴파일러 제거) — 실행 안 되는 저장으로 회피 | mixbench-cuda/mix_kernels_cuda.cu |
| [emircansurucu/missile-guidance-sim](../analyses/emircansurucu__missile-guidance-sim.md) | 몬테카를로 200회 반복을 벡터화·parfor 없이 직렬 for 루프로 돌리며, 최종 스칼라 결과만 쓰면서도 sim_engine 내부에서 전체 시계열 로그 구조체를 매번 할당·기록·트림함 | monte_carlo_run.m |
| [emircansurucu/missile-guidance-sim](../analyses/emircansurucu__missile-guidance-sim.md) | 핫루프 안에서 dt 판단을 위해 engagement_geometry를 매 스텝 두 번 호출하고, strcmpi 문자열 비교를 스텝당 최대 4회 반복함 | sim_engine.m |
| [emircansurucu/missile-guidance-sim](../analyses/emircansurucu__missile-guidance-sim.md) | 수치 검증·자동 테스트가 없고 오일러 1차 적분으로 스텝 크기 수렴성 검사를 수행하지 않음 | missile_update.m |
| [erkamyaman/rust-anything](../analyses/erkamyaman__rust-anything.md) | 이식과 버그 수정을 한 변경에 섞으면 회귀와 구분 불가 — 버그도 그대로 옮기고 gate 통과 후 known-diffs.jsonl 로 따로 수정 | skills/rust-anything/SKILL.md |
| [erkamyaman/rust-anything](../analyses/erkamyaman__rust-anything.md) | cargo test 가 테스트 0개로 통과해도 증명 아님 — 기록 케이스가 증명 | skills/rust-anything/SKILL.md |
| [erkamyaman/rust-anything](../analyses/erkamyaman__rust-anything.md) | 호출당 작은 함수를 단독 이식하면 FFI 횡단 비용이 일보다 커서 느려짐 — 호출자와 같이 옮기거나 배치 | skills/rust-anything/SKILL.md |
| [esa/pygmo2](../analyses/esa__pygmo2.md) | 싼 적합도에 chunksize 없이 mp_bfe 사용 — 결정벡터마다 pickle 왕복. | pygmo/_py_bfes.py#mp_bfe.__call__ |
| [facebookresearch/HolisticTraceAnalysis](../analyses/facebookresearch__HolisticTraceAnalysis.md) | 커널 시간 합으로 GPU 사용률을 계산(스트림 겹침을 이중 계산). 구간 병합 후 계산해야 함 | hta/analyzers/breakdown_analysis.py |
| [facebookresearch/optimizers](../analyses/facebookresearch__optimizers.md) | CUDA 11.6~12.1 torch.linalg.eigh 저랭크 불안정 — 작은 start_preconditioning_step 에서 발현 | distributed_shampoo/README.md |
| [facebookresearch/schedule_free](../analyses/facebookresearch__schedule_free.md) | optimizer.eval() 없이 평가·체크포인트 저장하면 y 지점 가중치가 저장됨 | README.md |
| [facebookresearch/spdl](../analyses/facebookresearch__spdl.md) | GPU 를 쓰니 CPU 는 데이터 로딩에 최대한 쓰자는 생각 — 커널 실행 지연으로 학습 저하 | docs/source/optimization_guide/noisy_neighbour.rst |
| [facebookresearch/xformers](../analyses/facebookresearch__xformers.md) | IPC 이벤트 기반 구버전은 launch 자체가 동기화 장벽이 되어 launch 오버헤드 증가(문서화된 교체 이유) | xformers/ops/sequence_parallel_fused_ops.py (docstring) |
| [fla-org/flash-linear-attention](../analyses/fla-org__flash-linear-attention.md) | 부분 청크 감쇠 지수 오버플로(0*inf=nan) — 마스크 필요 | fla/ops/common/chunk_h.py (USE_G_GAMMA 주석) |
| [flashinfer-ai/flashinfer](../analyses/flashinfer-ai__flashinfer.md) | 온도 스케일을 곱셈으로 하면 저온에서 확률이 1 초과 — 나눗셈/로그 영역 처리 | include/flashinfer/sampling.cuh (PR |
| [flight-test-engineering/PSim-RCAM](../analyses/flight-test-engineering__PSim-RCAM.md) | Numba로 컴파일한 RCAM_model을 SciPy integrate.ode(dopri5)에 넘기기 위해 Python 래퍼(RCAM_model_wrapper)로 감싸 매 RK 스테이지마다 Python↔C 경계 비용이 발생함(적분기 자체를 Numba 루프 안에 넣어야 완전 제거됨) | psim/physics.py |
| [flight-test-engineering/PSim-RCAM](../analyses/flight-test-engineering__PSim-RCAM.md) | 엔진 덱 3중 선형 보간이 매 호출 pandas DataFrame.query()를 4회 실행하고 비정렬 리스트 선형 스캔 + np.where를 반복해 10 Hz 별도 프로세스로 격리해야 할 정도로 느려짐(정렬된 3D NumPy 격자 + 이분 탐색이면 마이크로초 수준으로 단축 가능, 추정) | psim/propulsion.py |
| [flight-test-engineering/PSim-RCAM](../analyses/flight-test-engineering__PSim-RCAM.md) | array_interp가 @jit(nopython=True) 내부에서 매 호출 np.copy(data_array)로 전체 테이블을 불필요하게 복사함 | psim/physics.py |
| [flight-test-engineering/PSim-RCAM](../analyses/flight-test-engineering__PSim-RCAM.md) | control_norm에 Numba를 켜면 기체가 불안정해진다는 주석과 함께 원인 규명 없이 JIT을 주석 처리함 | psim/physics.py |
| [gau-nernst/learn-cuda](../analyses/gau-nernst__learn-cuda.md) | 같은 최적화 단계 순서가 새 드라이버/CUDA에서 재현되지 않아 표를 새로 작성(어텐션 v4→v5) — 최적화 효과는 환경 버전과 함께 기록 | 07_attention/README.md (Update 2026/10/03) |
| [gfo-project/Gradient-Free-Optimizers](../analyses/gfo-project__Gradient-Free-Optimizers.md) | 진행 막대 렌더링이 싼 목적에서 오버헤드 → verbosity=[] 권장, 대량 반복은 memory=False 로 search_data 성장 억제 | docs/source/troubleshooting/performance.rst |
| [giovannicatalani/jax-rans](../analyses/giovannicatalani__jax-rans.md) | 기본 잔차 기준 수렴 판정은 힘이 이미 안정된 뒤에도 수천 반복을 더 돈다(forces_tol 도입 전 6000 반복). | CHANGELOG.md |
| [google-ai-edge/LiteRT](../analyses/google-ai-edge__LiteRT.md) | 등록 로직 리팩터 TODO — 정렬 불일치 시 CPU 경로로 조용히 빠짐 | litert/runtime/compiled_model.cc |
| [google-deepmind/dm_control](../analyses/google-deepmind__dm_control.md) | Composer 는 하위 스텝마다 파이썬 훅·관측 갱신을 실행 — 하위 스텝을 C 한 번으로 묶을 수 없음 | dm_control/composer/environment.py Environment.step (for i in range(self._n_sub_steps) self._substep(action)) |
| [google-deepmind/mujoco](../analyses/google-deepmind__mujoco.md) | 접촉 많은 장면에서 XLA(정적 shape·분기 없음)가 손 커널보다 느려 MJX-Warp 로 이동 중 | mjx/mujoco/mjx/warp |
| [google-deepmind/mujoco_warp](../analyses/google-deepmind__mujoco_warp.md) | EFC 데이터 공유메모리 캐시는 효과 없었음(설계 주석의 실패 사례) | mujoco_warp/_src/solver.py |
| [google-deepmind/mujoco_warp](../analyses/google-deepmind__mujoco_warp.md) | 매 스텝 synchronize 후 시간 합산은 처리량에 지연을 섞음 | mujoco_warp/_src/cli.py |
| [google-research/tuning_playbook](../analyses/google-research__tuning_playbook.md) | Gradient accumulation 으로 큰 배치 흉내 — 처리량 이득 없음 | README.md |
| [google-research/tuning_playbook](../analyses/google-research__tuning_playbook.md) | 시간 간격 주기 평가 — 선점·지연 때 곡선 해석 불가 | README.md |
| [google/benchmark](../analyses/google__benchmark.md) | 결과를 쓰지 않는 벤치(컴파일러가 루프 전체 제거) | include/benchmark/utils.h |
| [google/brax](../analyses/google__brax.md) | 새 jax.pmap 에서 x[0] 식 인덱싱은 성능 저하 — addressable_shards 로 꺼내도록 수정 | brax/training/agents/ppo/train.py |
| [google/highway](../analyses/google__highway.md) | 대상 속성 영역 밖에서 SIMD 를 쓰면 런타임 디스패치 시 SIGILL | README.md |
| [google/ruy](../analyses/google__ruy.md) | compare_exchange_weak 는 64B 예약 단위 거짓 공유로 거짓 실패가 많아 부적합 | ruy/trmul.cc |
| [gpu-mode/lectures](../analyses/gpu-mode__lectures.md) | 축약 마지막에 float atomicAdd — 비결정적 결과 | lecture_009/reduce_coarsening.cu |
| [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md) | FdmState 808 B AoS — 비병합 메모리 접근을 그대로 둠 | cuda_fdm/gen/fdm.cuh |
| [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md) | 벤치 루프 안 states.copy_ 가 측정에 섞임 | cuda_fdm/tests/profile_regcap.py |
| [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md) | IC 풀 첫 리셋의 nonzero().tolist() 호스트 동기화 | cuda_fdm/rl_env.py |
| [halide/Halide](../analyses/halide__Halide.md) | 상한 없는 스핀 대기는 다른 스레드풀 코어를 빼앗음 — keep_awake_max_spins 로 막음 | src/runtime/thread_pool_common.h |
| [hansinikb/GNSS-Dataset](../analyses/hansinikb__GNSS-Dataset.md) | Fix/Raw 로그 타임스탬프 정렬을 파이썬 while 루프 + df['col'][i] 체인 대입으로 행마다 처리(O(n) 인터프리터 루프, SettingWithCopy 경고를 warnings.filterwarnings('ignore')로 숨김). pandas.merge_asof 한 번이면 벡터화된다. | Basic_processing.py#generate_approx_labels |
| [haosulab/ManiSkill](../analyses/haosulab__ManiSkill.md) | apply/fetch 순서를 어기면 디버그 불가능한 상태 손상 — assert 로 막음 | mani_skill/envs/scene.py |
| [hiyouga/LlamaFactory](../analyses/hiyouga__LlamaFactory.md) | 패킹 경계 계산에 .item() 사용 — 스텝마다 호스트 동기화 | src/llamafactory/model/model_utils/packing.py |
| [huggingface/accelerate](../analyses/huggingface__accelerate.md) | 디스패처 모드는 rank0 단일 읽기 + 배치마다 객체 브로드캐스트 — 다중 노드에서 데이터 대기 원인 | src/accelerate/data_loader.py |
| [huggingface/optimum-quanto](../analyses/huggingface__optimum-quanto.md) | 최적화 반복마다 .mean() 결과를 float() 로 꺼내 GPU 를 동기화 | optimum/quanto/tensor/optimizers/hqq_optimizer.py |
| [huggingface/optimum-quanto](../analyses/huggingface__optimum-quanto.md) | unpack_4bit_kernel 은 바이트당 스레드 1개·벡터화 없음 — 단순하지만 대역폭을 다 못 씀(추정) | optimum/quanto/library/extensions/cuda/unpack.cu |
| [huggingface/peft](../analyses/huggingface__peft.md) | PEFT 는 파라미터 효율이지 활성 메모리 효율이 아님 — 긴 시퀀스에선 체크포인트·청크 손실이 따로 필요 | docs/source/developer_guides/memory_efficient_training.md |
| [huggingface/trl](../analyses/huggingface__trl.md) | 어휘 청크 곱을 입력 dtype(bf16)으로 반올림 후 합산 — 스텝당 오차는 작아 보이나 엔트로피가 계속 낮아지는 편향 | trl/kernels/chunked_logprob.py |
| [huggingface/trl](../analyses/huggingface__trl.md) | 생성과 학습에 같은 GPU 를 vLLM 서버 모드로 나눠 쓰면 자원 충돌 — 서버 모드는 GPU 분리, 같은 GPU 면 colocate | docs/source/speeding_up_training.md |
| [iamaisim/ProjectAirSim](../analyses/iamaisim__ProjectAirSim.md) | 빛의 속도로 속도를 자르는 안전장치 — 발산을 숨길 수 있음 | physics/src/fast_physics.cpp |
| [idaholab/raven](../analyses/idaholab__raven.md) | 베이지안 최적화가 배치 크기를 1 로 강제(병렬 EI 미구현 FIXME) — 병렬 자원 유휴 | ravenframework/Optimizers/BayesianOptimizer.py |
| [idaholab/raven](../analyses/idaholab__raven.md) | (수정 전) 대기 스레드 바쁜 폴링이 큐 락을 잡아 폴링 스레드를 굶겨 영구 정지 | ravenframework/JobHandler.py |
| [intel/neural-compressor](../analyses/intel__neural-compressor.md) | 가중치 패킹 루프 안에서 열마다 accelerator.synchronize() — 큰 모델 패킹 시간이 장치 동기화로 지배됨 | neural_compressor/torch/algorithms/weight_only/modules.py |
| [intel/optimization-manual](../analyses/intel__optimization-manual.md) | 병합 마스크로 인한 목적 레지스터 거짓 의존 — 0 마스크와 비교 예제 제공 | chap18/ex5/mul_mask_avx512.s |
| [isaac-sim/IsaacLab](../analyses/isaac-sim__IsaacLab.md) | render_interval 이 decimation 보다 작으면 스텝마다 렌더 반복 — 경고로 알림 | source/isaaclab/isaaclab/envs/direct_rl_env.py |
| [jax-md/jax-md](../analyses/jax-md__jax-md.md) | 넘침 비트를 확인하지 않고 계속 시뮬하면 이웃이 조용히 빠짐 | jax_md/partition.py |
| [jax-ml/jax-triton](../analyses/jax-ml__jax-triton.md) | delay_release 없이 wgmma 를 대기하지 않으면 조용한 데이터 경쟁 | https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md |
| [jax-ml/jax](../analyses/jax-ml__jax.md) | block_until_ready 없이 시간 측정 — 비동기 디스패치 시간만 잼 | docs/async_dispatch.rst |
| [jax-ml/scaling-book](../analyses/jax-ml__scaling-book.md) | 배치 크기를 시퀀스 수로 계산 — 루프라인은 토큰 수 기준 | roofline.md (takeaway footnote) |
| [jbussemaker/SBArchOpt](../analyses/jbussemaker__SBArchOpt.md) | 숨은 제약을 단순 거부(RejectionHCStrategy)하면 실패 영역 정보가 사라져 같은 영역을 반복 제안할 수 있음 — 저장소가 예측 전략을 기본으로 둔 이유 | sb_arch_opt/algo/arch_sbo/hc_strategy.py |
| [jbussemaker/adsg-core](../analyses/jbussemaker__adsg-core.md) | 시간 상한 기반 선택에서 JIT 컴파일 시간이 섞이면 결과가 첫 실행에 좌우됨(저장소는 initialize_numba로 회피) | adsg_core/optimization/assign_enc/selector.py |
| [jeffhammond/STREAM](../analyses/jeffhammond__STREAM.md) | 캐시에 들어가는 작은 배열로 '메모리 대역폭' 측정 | stream.c |
| [jgillis/fatrop_demo](../analyses/jgillis__fatrop_demo.md) | 시간 변수 하나를 모든 단계가 공유하는 Ipopt 식 정식화를 그대로 구조 솔버에 넘기면 구조 감지가 실패한다 | ipopt_nlpsol.py |
| [jjshoots/PyFlyt](../analyses/jjshoots__PyFlyt.md) | 240 Hz 물리 스텝마다 기체별 리스트 컴프리헨션 4번 + getContactPoints 결과를 파이썬 for 로 contact_array 에 기록 | PyFlyt/core/aviary.py Aviary.step |
| [jjshoots/PyFlyt](../analyses/jjshoots__PyFlyt.md) | 모터마다 applyExternalForce/applyExternalTorque 를 개별 호출(PyBullet API 왕복) | PyFlyt/core/abstractions/motors.py Motors.physics_update |
| [jjshoots/PyFlyt](../analyses/jjshoots__PyFlyt.md) | 핫패스에 np.all 범위 assert 를 매 호출 실행 | PyFlyt/core/abstractions/motors.py Motors.physics_update, lifting_surfaces.py LiftingSurfaces.physics_update |
| [jump-dev/MultiObjectiveAlgorithms.jl](../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md) | 부동소수 목적값을 그대로 정렬해 플랫폼·솔버 버전에 따라 순서가 뒤바뀜(#181) → atol 반올림 키로 해결 | src/MultiObjectiveAlgorithms.jl |
| [juyoung020/jsbsim-f16-cuda](../analyses/juyoung020__jsbsim-f16-cuda.md) | 시뮬만 빠르게 하고 학습 전체 속도 향상을 기대 — 물리 비중 18 %면 상한 1.22배 | docs/benchmarks.md |
| [juyoung020/jsbsim-f16-cuda](../analyses/juyoung020__jsbsim-f16-cuda.md) | 궤적 누적 오차로 충실도 판정 | docs/verification.md |
| [jxjo/AirfoilEditor](../analyses/jxjo__AirfoilEditor.md) | core_api.py가 모듈 임포트 시점에 필요한 단일 모델 대신 8개 크기(xxsmall~xxxlarge)의 .npz 가중치를 전부 즉시 메모리에 올리고, 매 추론 호출마다 딕셔너리 키 파싱으로 layer_indices를 다시 정렬하며 입력 대칭성을 위해 x와 x_flipped를 합치지 않고 net()을 2회 별도 호출함 | airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py |
| [karpathy/llm.c](../analyses/karpathy__llm.c.md) | fused classifier에서 손실 계산과 기울기 덮어쓰기 사이 동기화 누락 → inf 손실(주석에 기록된 실제 버그) | llmc/fused_classifier.cuh |
| [kfxw/DiffGeo](../analyses/kfxw__DiffGeo.md) | 매 스텝 float(loss.detach().cpu()) 로 호스트 동기화(진행 표시용). 장치 누적 후 주기적으로 읽는 편이 낫다. | src/diffgeo/train_diffusion.py |
| [kyegomez/OpenMythos](../analyses/kyegomez__OpenMythos.md) | (thread-sync-reduction 반례) MoE 디스패치가 top-k × 전문가 수 이중 파이썬 루프 + 전문가마다 mask.any()(호스트 동기화) + 불리언 인덱싱 — 정렬/그룹 GEMM 디스패치 대비 매우 느림 | open_mythos/main.py |
| [kyegomez/OpenMythos](../analyses/kyegomez__OpenMythos.md) | KV 캐시를 매 토큰 torch.cat 으로 늘림 — O(T^2) 복사, 사전 할당 링버퍼가 정석 | open_mythos/main.py |
| [leadsgroup/RCAIDE_LEADS](../analyses/leadsgroup__RCAIDE_LEADS.md) | 형상과 무관한 파일 이름으로 대리모델 학습 데이터를 캐시해 낡은 데이터 재사용 위험 | RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py initialize |
| [leadsgroup/RCAIDE_LEADS](../analyses/leadsgroup__RCAIDE_LEADS.md) | 풀이 중 sys.stdout 을 바꿨다가 예외 시 복구하지 않음 | RCAIDE/Library/Mission/Solver/converge.py converge |
| [learnsyslab/crazyflow](../analyses/learnsyslab__crazyflow.md) | 반복마다 block_until_ready — 실제 학습 루프의 비동기 디스패치와 다른 조건에서 측정 | benchmark/main.py |
| [learnsyslab/gym-pybullet-drones](../analyses/learnsyslab__gym-pybullet-drones.md) | 드론마다 파이썬에서 PyBullet applyExternalForce 를 반복 호출하는 구조 - 대수 증가에 선형 이상으로 느려짐 | gym_pybullet_drones/envs/BaseAviary.py |
| [learnsyslab/gym-pybullet-drones](../analyses/learnsyslab__gym-pybullet-drones.md) | 학습 예제가 n_envs=1 로 make_vec_env 사용 - 병렬 수집 미활용 | gym_pybullet_drones/examples/learn.py |
| [learnsyslab/safe-control-gym](../analyses/learnsyslab__safe-control-gym.md) | 파이썬 루프에서 개체·하위스텝마다 PyBullet API 호출 - 수 만 물리스텝/s 상한 | safe_control_gym/envs/gym_pybullet_drones/base_aviary.py |
| [leggedrobotics/foci](../analyses/leggedrobotics__foci.md) | (수정 전) num_points=1 에서 수십만 스레드가 같은 주소로 atomic_add — 19배 느림 | src/environment/convolution.py |
| [leimao/CUDA-GEMM-Optimization](../analyses/leimao__CUDA-GEMM-Optimization.md) | 스레드 타일이 작은 단계에서 벡터 적재를 쓰면 오히려 느려짐(V03 8.9→4.0 TFLOPS) — 벡터화는 레지스터 타일과 함께 | README.md |
| [libeigen/eigen](../analyses/libeigen__eigen.md) | 물리 L1 을 무시한 블록 부풀림이 L1 을 넘침 — 85 % 로 재보정한 이력 | Eigen/src/Core/products/GeneralBlockPanelKernel.h |
| [libxsmm/libxsmm](../analyses/libxsmm__libxsmm.md) | 큰 행렬에 작은 행렬 JIT 를 쓰면 코드 폭증·캐시 블록킹 부재로 느림 | README.md |
| [linkedin/Liger-Kernel](../analyses/linkedin__Liger-Kernel.md) | 커널 블록 구성이 특정 GPU(H100)에 맞춰져 다른 세대(B200)에서 occupancy 부족 | src/liger_kernel/ops/swiglu.py (Blackwell column-tiling 주석) |
| [llnl/professor](../analyses/llnl__professor.md) | load_balance_inds 가 n 개 샘플마다 파이썬 루프로 rank 배정(사소하지만 벡터화 가능). | src/professor/mpi.py#load_balance_inds |
| [llnl/sundials](../analyses/llnl__sundials.md) | 융합 연산이 기본 꺼짐 — GPU 에서 켜지 않으면 연산마다 커널 | src/cvode/cvode.c |
| [lucidrains/lion-pytorch](../analyses/lucidrains__lion-pytorch.md) | README 업데이트 기록 — lr 을 AdamW 와 같게 두면 훨씬 나쁨, 논문의 10배 축소 규칙은 최악 — 규칙만 믿지 말고 튜닝 | README.md |
| [lululxvi/deepxde](../analyses/lululxvi__deepxde.md) | PyTorch 에서 Jacobians 캐시를 반복 간 재사용하면 그래프가 남아 메모리 누수 — 매 반복 초기화해야 함(코드 주석) | deepxde/gradients/jacobian.py |
| [mathLab/BladeX](../analyses/mathLab__BladeX.md) | reconstruct_f 가 RBF 가중치 행렬을 만들어 놓고 출력은 파이썬 이중 루프로 누적(행렬-벡터 곱 weights_rbf @ weights_coeff 한 번이면 됨) | bladex/ndinterpolator.py reconstruct_f |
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
| [meta-pytorch/torchft](../analyses/meta-pytorch__torchft.md) | 고장 한 번에 전체 작업 재시작 — 큰 클러스터에서는 하루 수회 고장이 나므로(Llama 3 54일 419회) 재시작 비용이 누적 | README.md |
| [meta-pytorch/torchtune](../analyses/meta-pytorch__torchtune.md) | 청크 분할과 CE 를 함께 컴파일하면 메모리 요구가 더 커짐 | torchtune/modules/loss/cross_entropy_loss.py |
| [meta-pytorch/torchtune](../analyses/meta-pytorch__torchtune.md) | QLoRA 는 LoRA 보다 느림 — 메모리가 충분하면 쓸 이유 없음 | docs/source/tutorials/memory_optimizations.rst |
| [microsoft/AirSim](../analyses/microsoft__AirSim.md) | 물리 dt 를 벽시계 경과 시간으로 정함 — 부하가 늘면 dt 가 커져 결과가 실행마다 달라짐(재현성 저하) | AirLib/include/physics/FastPhysicsEngine.hpp |
| [microsoft/T-MAC](../analyses/microsoft__T-MAC.md) | 열 제한 상태에서 다중 스레드 기준선을 측정하면 기준선 자체가 불안정 — 전원 모드 고정 후 재측정 | README.md |
| [microsoft/dion](../analyses/microsoft__dion.md) | int32 배치 오프셋 곱 오버플로 버그 — 수정 후 _naive_offset_probe 로 재발 방지 테스트(부정 검증) | tests/test_newton_shulz.py |
| [microsoft/onnxruntime](../analyses/microsoft__onnxruntime.md) | 같은 프로세스에서 여러 스레드풀이 각자 스핀하면 코어 과다구독 — 스핀 비활성화 옵션 제공 | include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h |
| [mirage-project/mirage](../analyses/mirage-project__mirage.md) | 지속 커널 블록 수가 작업자 수 배수가 아니면 꼬리 지연 | README.md |
| [mit-han-lab/omniserve](../analyses/mit-han-lab__omniserve.md) | 기존 INT4 방법은 가중치·부분합 역양자화 오버헤드가 20~90% — 비트만 줄이고 CUDA 코어 작업을 늘리면 큰 배치에서 손해 | README.md |
| [mit-han-lab/smoothquant](../analyses/mit-han-lab__smoothquant.md) | LLM.int8() 는 혼합 분해 때문에 FP16 보다 대개 느림 — 정확도만 맞추고 속도를 잃는 양자화의 예 | README.md |
| [mit-han-lab/tinyengine](../analyses/mit-han-lab__tinyengine.md) | CMSIS-NN 헤더 의존을 TODO로 남김, 테스트 디렉터리 없음 | TinyEngine/src/kernels/int_forward_op/patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c |
| [ml-explore/mlx](../analyses/ml-explore__mlx.md) | 스위즐 값을 장치별로 튜닝하지 않음(TODO 주석) | mlx/backend/metal/matmul.cpp |
| [mlau154/pymead](../analyses/mlau154__pymead.md) | 결과 반영 시 수렴 개체마다 전체 인구를 리스트 컴프리헨션으로 다시 만들어 O(N^2) 재배열 | pymead/optimization/pop_chrom.py Population.eval_pop_fitness / generate_chromosomes_parallel |
| [mlau154/pymead](../analyses/mlau154__pymead.md) | 작업자마다 개체 평가 상태를 print 로 출력(대량 병렬 시 stdout 경합) | pymead/optimization/pop_chrom.py eval_chromosome_fitness |
| [mlcommons/algorithmic-efficiency](../analyses/mlcommons__algorithmic-efficiency.md) | 평가를 시간에 넣거나 빼는 기준이 제각각인 비교 — 이 벤치는 평가 제외·평가 준비 포함으로 규칙화 | submission_runner.py |
| [mlcommons/training](../analyses/mlcommons__training.md) | README 경고: 기준 구현은 최적화되지 않아 실제 성능 측정용이 아님 | README.md |
| [mlcommons/training_results_v6.0](../analyses/mlcommons__training_results_v6.0.md) | 단일 실행 시간으로 점수 판단(시드·노이즈) — 제출은 10회 실행 로그를 모두 냄 | NVIDIA/results/theia_ngpu512_ngc26.04_nemo/llama2_70b_lora/ |
| [mlfoundations/open_lm](../analyses/mlfoundations__open_lm.md) | 마스터 랭크가 매 스텝 global_loss_tensor.item() 으로 손실을 미터에 넣음 — 로깅 주기와 무관한 매 스텝 호스트 동기화(GPU 큐 비움). time.time() 기반 forward/backward 시간도 동기화 없이 재면 비동기 실행 때문에 부정확 | open_lm/train.py |
| [modelscope/ms-swift](../analyses/modelscope__ms-swift.md) | SynchronizedGroupOffloadHandler 는 계산 스트림에서 D2H/H2D 를 해 복사가 계산을 그대로 막는다 — 비동기 이중 버퍼판이 따로 있는 이유 | swift/callbacks/activation_cpu_offload.py |
| [monemati/PX4-ROS2-Gazebo-YOLOv8](../analyses/monemati__PX4-ROS2-Gazebo-YOLOv8.md) | 프레임 콜백마다 동기 YOLO 추론 + imshow + 매 프레임 info 로그 — 추론이 느리면 큐(10)에서 프레임이 밀림 | uav_camera_det.py |
| [mosaicml/composer](../analyses/mosaicml__composer.md) | 층 동결 — 처리량 ~5% 늘지만 정확도 0.5-1% 하락, 파레토 개선 없음 | composer/algorithms/layer_freezing/README.md |
| [mosaicml/streaming](../analyses/mosaicml__streaming.md) | cache_limit 을 최대 샤드 4배 미만으로 — 다운로드/삭제 반복 | streaming/base/dataset.py |
| [nasa/GlennOPT](../analyses/nasa__GlennOPT.md) | 폴링 루프에서 프로세스별 sleep으로 대기 시간이 동시 실행 수에 비례 | glennopt/base/optimizer.py |
| [nasa/SMCPy](../analyses/nasa__SMCPy.md) | log-sum-exp 를 위해 매번 전체 정렬 — 최댓값만 있으면 됨 | smcpy/smc/particles.py |
| [nasa/UQPCE](../analyses/nasa__UQPCE.md) | evaluate_points 가 샘플마다 파이썬 루프로 lambdify 함수 호출, 크기 판정을 위해 첫 샘플을 3번 평가 | uqpce/pce/_helpers.py evaluate_points |
| [nasa/UQPCE](../analyses/nasa__UQPCE.md) | 정규방정식 + 명시적 역행렬로 계수·야코비안 계산(QR/lstsq 대비 조건수 제곱) | uqpce/pce/_helpers.py solve_coeffs, uqpce/mdao/coeffcomp.py |
| [nasa/cea](../analyses/nasa__cea.md) | mixture_calc_thermo에서 화학종마다 calc_cp, calc_cv, calc_enthalpy, calc_entropy, calc_energy를 5번 개별 호출해 온도 구간 선형 탐색을 5회 중복하고, calc_cv가 calc_cp를, calc_energy가 calc_enthalpy를 다시 평가함(코드 내 TODO로도 명시됨) | source/mixture.f90 |
| [nasa/cea](../analyses/nasa__cea.md) | Fortran 열 우선(column-major) 배열에 대해 gauss와 solve_multiple_rhs가 행 방향 슬라이스(LU(i, k+1:nrow), G(i, j) 내부 j 루프)로 소거해 스트라이드 메모리 접근이 발생하며 BLAS/LAPACK 대신 자체 루프를 사용함 | source/equilibrium.f90 |
| [nasa/fmdtools](../analyses/nasa__fmdtools.md) | 풀 사용 시 시나리오마다 모델 사본과 공칭 이력 전체를 피클로 보냄 - 이력이 크면 직렬화가 병목이 될 수 있음(추정) | src/fmdtools/sim/propagate.py MultiEventSimulation.gen_inputs (call_kwar nomhist) |
| [nasa/progpy](../analyses/nasa__progpy.md) | 몬테카를로 예측의 기본 경로가 샘플마다 파이썬 while 루프와 deepcopy(params). | src/progpy/predictors/monte_carlo.py |
| [nasa/pysips](../analyses/nasa__pysips.md) | smcpy 내부 속성(_mutator._compute_cov)을 직접 덮어씀 — 의존 라이브러리 버전 변경에 취약 | pysips/sampler.py |
| [nasa/turbo-design](../analyses/nasa__turbo-design.md) | ODE RHS(ode_radeq_streamtube) 안에서 매 호출마다 interp1d 객체를 10개 이상 새로 만들고 np.gradient 를 다시 계산 — 보간기 생성·미분을 RHS 밖으로 빼야 함 | turbodesign/radeq.py |
| [nasa/turbo-design](../analyses/nasa__turbo-design.md) | adjust_streamlines 루프 안에서 유선마다 interp1d 를 4번 생성 + print | turbodesign/solve_radeq.py |
| [newton-physics/newton](../analyses/newton-physics__newton.md) | 짝수 버퍼 교대(double buffer)를 홀수 하위 스텝으로 그래프 캡처하면 교대가 꼬임(씨앗 메모) | docs/guide/performance.rst |
| [nextpilot/nextpilot-flight-control](../analyses/nextpilot__nextpilot-flight-control.md) | uORB 읽기 경로의 원자 구간(ATOMIC_ENTER/LEAVE)이 주석 처리돼 큐 크기 1 토픽은 쓰기와 읽기가 겹치면 찢어진 복사 가능(추정) | pkgs/lib/uORB/DeviceNode.cpp DeviceNode::copy |
| [nunchux-ai/nunchaku](../analyses/nunchux-ai__nunchaku.md) | 저랭크 보조 가지를 별도 커널로 돌리면 16비트 입력 재읽기·출력 재쓰기로 57% 지연 추가 | README.md |
| [nzolman/SINDy-RL_3DAirfoil](../analyses/nzolman__SINDy-RL_3DAirfoil.md) | PPO 가 단일 환경 버퍼 기반(벡터화 없음) — CFD 가 병목이라 문제 안 되지만 대리 단계도 직렬(추정) | ppo.py |
| [nzolman/sindy-rl](../analyses/nzolman__sindy-rl.md) | ray==2.6.3 에 고정, 이후 버전 미지원(README) | README.md |
| [omlins/ParallelStencil.jl](../analyses/omlins__ParallelStencil.jl.md) | GPU Array 브로드캐스트로 스텐실을 쓰면 연산마다 커널·임시배열 — 커널 작성 대비 약 20배 느림(문서 비교). | docs/src/overview.md |
| [onurtuncer/Aetherion](../analyses/onurtuncer__Aetherion.md) | RadauIIA_RKMK_ProductSE3::step이 고정 차원 NewtonDim=39를 알고 있음에도 Eigen::VectorXd와 KeptEvaluator 동적 경로로 호출하고, 매 뉴턴 반복마다 일반 colPivHouseholderQr().solve(-r)를 새로 분해함(LU 또는 야코비안 재사용 수정 뉴턴으로 비용 절감 가능, 추정) | Aetherion/ODE/RKMK/Integrators/RadauIIA_RKMK_ProductSE3.h |
| [onurtuncer/Aetherion](../analyses/onurtuncer__Aetherion.md) | NewtonOptions 기본값이 report_step_norm=true, jacobian_single_sweep=false여서 사용자가 명시적으로 끄지 않으면 최종 수렴 반복에서 불필요한 야코비안 평가와 n회 다중 스윕 비용을 기본 지불함 | Aetherion/ODE/RKMK/Core/NewtonOptions.h |
| [onurtuncer/Hemerion](../analyses/onurtuncer__Hemerion.md) | Windows 기본 타이머 해상도에서 50us 백오프가 15.6 ms 틱으로 늘어 비행컴퓨터 루프 ~400 ms, 바로미터 데이터 레지스터 덮어쓰기(고친 원인 기록). | examples/common/pacing.hpp |
| [onurtuncer/Hemerion](../analyses/onurtuncer__Hemerion.md) | 고정 UDP 포트·공유메모리 기본 이름 때문에 한 호스트에서 몬테카를로 시드를 병렬로 못 돌림. | scripts/run_navigation_batch.py |
| [openai/tiktoken](../analyses/openai__tiktoken.md) | BPE 병합을 O(mn) 벡터로 — n 이 작아 캐시 지역성이 힙보다 낫다는 의도적 선택, 큰 조각은 _byte_pair_merge_large 로 분기 | src/lib.rs |
| [openrocket/openrocket](../analyses/openrocket__openrocket.md) | RK 단계마다 status.clone() 과 불변 좌표 생성 — 가변 버퍼를 도입했지만 객체 할당이 핫루프에 남음 | core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java |
| [openrocket/openrocket](../analyses/openrocket__openrocket.md) | RK 단계 회전을 쿼터니언 곱으로 k별 순차 합성 — 가중합이 아닌 근사라 고차 RK의 차수가 자세에선 보장 안 될 수 있음(추정) | core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java |
| [openucx/ucx](../analyses/openucx__ucx.md) | 원본 줄에 NT 프리페치 — Modified 상태면 되돌림 쓰기로 메모리 쓰기 두 배 | src/ucs/arch/x86_64/cpu.c |
| [openxla/xla](../analyses/openxla__xla.md) | 재계산 패스 뒤 CSE 를 돌리면 재계산이 다시 합쳐져 메모리 절감이 사라짐 | xla/hlo/transforms/simplifiers/hlo_rematerialization.h |
| [optiland/optiland](../analyses/optiland__optiland.md) | 루프 중첩에 실행되지 않는 코드가 있어도 다른 기계어 때문에 5~7% 느려짐(측정으로 발견해 커널 분리) | docs/developers_guide/performance_internals.rst (Two kernels) |
| [optuna/optuna](../analyses/optuna__optuna.md) | n_jobs 스레드 병렬을 순수 파이썬 CPU 목적함수에 쓰면 GIL 때문에 빨라지지 않음 — 문서 권장대로 프로세스/저장소 공유 | optuna/study/_optimize.py |
| [peterdsharpe/AeroSandbox](../analyses/peterdsharpe__AeroSandbox.md) | solve 의 jit/expand 옵션이 문서·테스트 없이 노출("TODO document, add unit tests for jit") | aerosandbox/optimization/opti.py Opti.solve |
| [peterdsharpe/NeuralFoil](../analyses/peterdsharpe__NeuralFoil.md) | 정확도를 고정하지 않은 속도 비교는 무의미하다는 점을 README 가 직접 경고(거친 이산화로 쉽게 빨라짐) | README.md Speed 절 |
| [plasma-umass/scalene](../analyses/plasma-umass__scalene.md) | 샘플링 창 0 설정 시 매 할당 샘플 → 성능 붕괴 | src/include/sampleheap.hpp |
| [pnnl/neuromancer](../analyses/pnnl__neuromancer.md) | 이전 System 롤아웃이 매 스텝 torch.cat 으로 3차원 텐서를 재할당(O(T^2)) - RolloutBuffers 로 교체됨 | src/neuromancer/system.py |
| [pranjalssh/fast.cu](../analyses/pranjalssh__fast.cu.md) | 텐서맵·스케줄 표를 크기별로 캐시하고 크기 바뀌면 assert — 범용 라이브러리로 쓰면 바로 터짐 | h100/matmul/matmul_12.cuh (_prev_m 캐시) |
| [projectchrono/chrono](../analyses/projectchrono__chrono.md) | 핫 커널 안의 printf 진단(NaN·범위 밖)은 디버그 빌드로 분리하는 편이 낫다(추정) | src/chrono_fsi/sph/physics/SphCollisionSystem.cu |
| [pydy/pydy](../analyses/pydy__pydy.md) | 적분기가 넘기는 배열 메모리 순서 불일치로 매 호출 복사 발생 가능 | pydy/codegen/ode_function_generators.py |
| [pytorch/ao](../analyses/pytorch__ao.md) | lpmm 4비트 옵티마이저의 비컴파일 경로(*)는 처리량이 26.7 imgs/s 로 절반 — 같은 알고리즘이라도 커널 융합 여부가 속도를 가른다 | torchao/optim/README.md |
| [pytorch/benchmark](../analyses/pytorch__benchmark.md) | 프로파일러를 켠 실행의 벽시계를 성능 수치로 사용 | userbenchmark/dynamo/dynamobench/common.py |
| [pytorch/executorch](../analyses/pytorch__executorch.md) | pick_shared_obj 가 선형 탐색(TODO) | exir/memory_planning.py |
| [pytorch/kineto](../analyses/pytorch__kineto.md) | 프로파일 창을 길게 잡아 128MB 버퍼 초과로 뒤가 조용히 잘림 | libkineto/src/CuptiActivityApi.cpp |
| [pytorch/pytorch](../analyses/pytorch__pytorch.md) | 재컴파일 한도(recompile_limit=8) 초과 후 조용히 eager 로 떨어져 '컴파일했는데 느림' — 로그(TORCH_LOGS=recompiles)로 확인해야 함 | torch/_dynamo/config.py |
| [pytorch/pytorch](../analyses/pytorch__pytorch.md) | 동률을 개선으로 판정하면 자동 튜너가 설정 사이를 순환 | torch/_inductor/runtime/coordinate_descent_tuner.py |
| [pytorch/rl](../analyses/pytorch__rl.md) | mp.Event 기반 대기는 매 스텝 futex 시스템 콜 — 공유 플래그 스핀으로 교체했다는 주석 | torchrl/envs/batched_envs.py |
| [pytorch/torchtitan](../analyses/pytorch__torchtitan.md) | FP8 혼용 시 MFU 정의가 모호 — MFU 대신 TPS로 보고(문서 자체가 지적) | docs/benchmarks/llama3_h100_202412_torchtitan.md |
| [radarsimx/radarsimpy](../analyses/radarsimx__radarsimpy.md) | GPU 빌드의 호스트(CPU) 경로에 OpenMP 누락 → CPU 전용 빌드 대비 20배 느림 | CHANGELOG.md |
| [radarsimx/radarsimpy](../analyses/radarsimx__radarsimpy.md) | 타일 상한을 광선 개수로만 잡아 장치 메모리 초과 → 조용한 PCIe 페이징 | CHANGELOG.md |
| [radarsimx/radarsimpy](../analyses/radarsimx__radarsimpy.md) | Morton 복셀 중심이 같은 삼각형을 장면에서 지워 버리던 버그(가속 구조가 정확도를 깸) | CHANGELOG.md |
| [radarsimx/radarsimpy](../analyses/radarsimx__radarsimpy.md) | CPU 시간을 작업량으로 오해 — OpenMP spin-wait 가 누적됨 | benchmarks/bench_sbr.py |
| [ref/deepseek](../analyses/ref__deepseek.md) | LogFMT 저비트 통신 형식은 정확도는 좋지만 all-to-all 에 인코딩 융합 시 50~100% 오버헤드로 채택 안 함 | https://arxiv.org/abs/2505.09343 |
| [ref/nvidia](../analyses/ref__nvidia.md) | 최적화 안 된 all-to-all 이 DeepSeek-V3형 학습 시간의 최대 60% | https://arxiv.org/abs/2603.07685 |
| [sail-sg/envpool](../analyses/sail-sg__envpool.md) | 범용 ThreadPool(third_party)는 느려서 EnvPool 전용 워커 루프로 대체했다고 주석에 명시 | envpool/core/async_envpool.h |
| [salykova/matmul.c](../analyses/salykova__matmul.c.md) | 패킹 버퍼를 전역 정적 배열로 둠 — 동시에 두 matmul을 부르면 깨짐 | src/matmul.c (static float blockA_packed) |
| [samayala22/tinyvlm](../analyses/samayala22__tinyvlm.md) | LU factorize/solve 마다 info_d → info_h 복사로 매번 호스트 동기화 | vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu |
| [samayala22/tinyvlm](../analyses/samayala22__tinyvlm.md) | 경계 체크 early return 이 블록 sync 보다 앞 — 경계 블록에서 sync 불일치 가능(추정) | vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh kernel_influence |
| [sandialabs/oso-airfoils](../analyses/sandialabs__oso-airfoils.md) | 같은 kulfan.py 가 폴더마다 복제(패키지화 안 함, README 가 의도라 명시) — 수정 누락 위험 | README.md |
| [sandialabs/oso-airfoils](../analyses/sandialabs__oso-airfoils.md) | 원시 결과 3.6만 파일을 저장소에 커밋해 sparse checkout 필요 | README.md |
| [sandialabs/pancax](../analyses/sandialabs__pancax.md) | 에폭 루프가 파이썬 for 이고 스텝마다 jit 함수 1회 호출 — scan 으로 에폭 묶기 없음 | pancax/trainer.py (Trainer.train) |
| [sgl-project/sglang](../analyses/sgl-project__sglang.md) | 32비트 비시간적 적재를 여러 개로 쪼개면 컴파일러가 벡터 병합을 못 하고 힌트가 사라져 HiCache 대역폭이 떨어진다(코드 주석) | python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh |
| [shacklettbp/madrona](../analyses/shacklettbp__madrona.md) | 메가커널 하나에 모든 시스템을 넣으면 가장 무거운 시스템이 레지스터 예산을 정해 나머지 occupancy를 깎음 — 그래서 설정별 메가커널 여러 개를 컴파일해 노드마다 선택 | src/mw/cuda_exec.cpp |
| [shahilrozmi/c172s-flight-dynamics-autopilot-lab](../analyses/shahilrozmi__c172s-flight-dynamics-autopilot-lab.md) | 매 RK4 스테이지마다 호출되는 6DOF 핫함수(c172sRigidBody6DofEom) 안에서 validateattributes 6회, isfield 루프, 프로베니우스 노름 대칭성 검사, chol(inertia) 양의정부호 검사, inertia\ 일반 선형풀이를 매번 반복함(MATLAB 33.37 s 병목의 핵심 원인으로 추정) | c172sRigidBody6DofEom.m |
| [shahilrozmi/c172s-flight-dynamics-autopilot-lab](../analyses/shahilrozmi__c172s-flight-dynamics-autopilot-lab.md) | 관성 행렬이 상수인데 역행렬을 사전 계산하지 않고 매 호출 백슬래시(\) 분해를 수행하며, 스텝 루프 안에서 26개 출력 배열을 행 방향(result.plantState(k,:))으로 채워 컬럼-메이저 MATLAB에서 비연속 쓰기를 발생시킴 | simulateC172sNonlinearAutopilot.m |
| [shanselman/gputaskman](../analyses/shanselman__gputaskman.md) | 모든 장치·프로세스를 매 새로고침마다 전수 스캔하면 모니터가 부하가 됨 — scan_budget | src/gputaskman/collector.py |
| [sharkdp/hyperfine](../analyses/sharkdp__hyperfine.md) | 아주 짧은 명령을 셸 경유로 측정(셸 시작 시간이 지배) | src/output/warnings.rs |
| [siboehm/SGEMM_CUDA](../analyses/siboehm__SGEMM_CUDA.md) | cp.async 없이 스레드를 로드/계산 역할로 나눈 2중 버퍼는 워프타일 커널보다 느림 | README.md (11번 Double Buffering 74.3%) |
| [simd-everywhere/simde](../analyses/simd-everywhere__simde.md) | 에뮬레이션 계층을 그대로 두고 성능 목표 달성으로 간주 — 1:1 대응 없는 명령은 다중 명령으로 풀림 | README.md |
| [simupy/simupy](../analyses/simupy__simupy.md) | 결과 버퍼 확장 시 np.r_ 전체 복사 | simupy/block_diagram.py |
| [smdogroup/tacs](../analyses/smdogroup__tacs.md) | 스레드 잔차 조립이 전역 뮤텍스로 더하기를 직렬화 | src/TACSAssembler_thread.cpp |
| [sotetsuk/pgx](../analyses/sotetsuk__pgx.md) | 영역 계산(_count_ji)은 lax.while_loop 플러드필 — vmap 하에서 가장 느린 env 의 반복 수만큼 모두 진행 | pgx/_src/games/go.py |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | 배치판 전체가 FP64(.double()) — 소비자 GPU에서 FP64 처리량 손해(추정), 상태·파라미터 모두 double 강제 | rotorpy/vehicles/multirotor.py BatchedMultirotorParams, examples/benchmark_batched_simulation.py get_batch_initial_states |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | GPU 벤치마크에서 torch.cuda.synchronize 없이 time.time() 측정(단, 루프 내 numpy 변환이 사실상 동기화를 강제) | examples/benchmark_batched_simulation.py main |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | 매 스텝 numpy↔torch 왕복(행동 torch.from_numpy, done/종료 판정 numpy, 환경별 파이썬 for 루프로 info·reset_idx) | rotorpy/learning/quadrotor_environments.py QuadrotorEnv.step, rotorpy/simulate.py simulate_batch |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | IMU용 statedot 을 스텝 뒤에 다시 계산(동역학을 스텝당 한 번 더 평가) | rotorpy/simulate.py simulate_batch (vehicles.statedot 호출) |
| [spencerfolk/rotorpy](../analyses/spencerfolk__rotorpy.md) | 순차판은 scipy solve_ivp(RK45 적응형) 를 드론 1대·1스텝마다 호출 — 파이썬 콜백 오버헤드 큼 | rotorpy/vehicles/multirotor.py Multirotor.step |
| [stack-of-tasks/pinocchio](../analyses/stack-of-tasks__pinocchio.md) | 하이브리드 CPU에서 코어 종류를 고정하지 않은 병렬 측정은 틀린 결과를 낸다 | benchmark/README.md |
| [stas00/ml-engineering](../analyses/stas00__ml-engineering.md) | 반복마다 동기화 후 이벤트 기록 → 런치 지연(6-8us)·DVFS 재상승이 측정에 섞임 | compute/accelerator/benchmarks/mamf-finder.py |
| [su2code/SU2](../analyses/su2code__SU2.md) | 프로파일 존이 커널 시간을 재게 하려고 GPU 함수마다 cudaStreamSynchronize를 넣으면 호스트-장치 겹침이 사라진다(계측과 운영 경로를 분리해야 함, 추정) | Common/src/linear_algebra/CSysMatrixGPU.cu |
| [tangency-labs/fieldcraft](../analyses/tangency-labs__fieldcraft.md) | 짧은 실행(<1만 스텝)이 매 스텝 힘 이력을 리드백해 GPU가 한 제출당 한 스텝만 진행 — 작은 격자에서 고정비가 지배. | crates/lbm/src/solve.rs#run (docs/manual/fluid/gpu.md 설명) |
| [tangency-labs/fieldcraft](../analyses/tangency-labs__fieldcraft.md) | 프로파일링(timestamp query) 켠 상태의 처리량을 대표값으로 쓰기 — 디스패치마다 패스가 생겨 왜곡. | crates/lbm-gpu/tests/throughput.rs |
| [tayalmanan28/MuJoCo-Tutorial](../analyses/tayalmanan28__MuJoCo-Tutorial.md) | 도메인 랜덤화 예제가 에피소드마다 XML 에서 MjModel 을 새로 만들고 렌더러도 새로 생성 — 모델 필드만 바꾸면 됨 | examples/domain_randomization.py |
| [tayalmanan28/MuJoCo-Tutorial](../analyses/tayalmanan28__MuJoCo-Tutorial.md) | 배치 처리량 측정을 스텝마다 파이썬 루프로 호출(스캔 미사용) | tutorial/07_mjx.ipynb |
| [techwinder/flow5](../analyses/techwinder__flow5.md) | 호출마다 std::thread 생성·join (주석 처리된 QtConcurrent 흔적) — 풀 재사용 없음 | flow5-lib/analysis3d/panelanalysis.cpp |
| [tensorforce/tensorforce](../analyses/tensorforce__tensorforce.md) | 유지보수 종료(README) — TF 버전 호환 문제 | README.md |
| [the-dual-space/pymoo](../analyses/the-dual-space__pymoo.md) | 컴파일 모듈이 없을 때 stdout print 로 알리던 것을 필터 가능한 warnings 로 바꿈 | pymoo/functions/__init__.py |
| [the-dual-space/pysamoo](../analyses/the-dual-space__pysamoo.md) | pymoo==0.6.1.1 고정으로 numpy.math·cm.get_cmap 제거에 깨짐(의존성 드리프트) | docs/PERFORMANCE.md |
| [the-dual-space/pysamoo](../analyses/the-dual-space__pysamoo.md) | 아카이브 군집 LHS 에 시드 미전달 → n_max_doe 넘은 뒤에만 재현 불가 | src/pysamoo/algorithms/gpsaf.py |
| [the-dual-space/pysampling](../analyses/the-dual-space__pysampling.md) | 반복 최적화 결과를 golden 고정값으로 엄격 비교하면 numpy 빌드마다 깨짐 → 결정성·범위 검사로 대체 | tests/test_golden.py |
| [the-dual-space/pysurrogate](../analyses/the-dual-space__pysurrogate.md) | 비양정치 행렬을 숨은 nugget 증가로 몰래 고치면 하이퍼파라미터 탐색이 왜곡됨 → 명시적 noise 와 예외로 대체 | src/pysurrogate/dace/fit.py |
| [thinking-machines-lab/batch_invariant_ops](../analyses/thinking-machines-lab__batch_invariant_ops.md) | '동시성+부동소수점'만 탓하기 — 실제 원인은 서버 부하에 따라 바뀌는 배치 크기(배치 불변성 결여) | https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ |
| [tinygrad/tinygrad](../analyses/tinygrad__tinygrad.md) | 복사·계산 버퍼를 같은 메모리 레인에 두면 재사용이 copy→compute→copy 의존을 만들어 겹치기를 깨뜨림 | tinygrad/codegen/memory.py |
| [triton-lang/triton](../analyses/triton-lang__triton.md) | 제자리 갱신 커널을 restore_value 없이 자동 튜닝하면 튜닝 반복이 결과를 망침 | python/triton/runtime/autotuner.py (restore_value 문서) |
| [trixi-framework/Trixi.jl](../analyses/trixi-framework__Trixi.jl.md) | 전역 --check-bounds=no 로 벤치(구버전 Julia 에서 오히려 느려짐) | docs/src/performance.md |
| [trixi-framework/Trixi.jl](../analyses/trixi-framework__Trixi.jl.md) | PtrArray 와 Threads.@threads 혼용 시 무작위 5초 지연 Heisenbug | src/solvers/dg.jl |
| [tspeterkim/flash-attention-minimal](../analyses/tspeterkim__flash-attention-minimal.md) | 바깥 K/V·안쪽 Q 순서로 출력 누산기를 매 반복 HBM 왕복 — FA2 순서가 정답 | flash.cu (O[qkv_offset + ...] 읽기·쓰기) |
| [turbo-sim/pysolver_view](../analyses/turbo-sim__pysolver_view.md) | 계측(콜백 타이머)이 켜진 실행 시간을 총 실행시간으로 보고하는 것. 저장소는 이를 피하려고 두 모드를 분리 | docs/development/timing.md |
| [turbo-sim/turboflow](../analyses/turbo-sim__turboflow.md) | 회귀 기준 데이터를 OS별로 따로 둠 — 플랫폼 간 부동소수점 차이를 허용 오차 대신 데이터 복제로 흡수 | tests/regression_data_linux, tests/regression_data_windows |
| [turbo-sim/turboflow](../analyses/turbo-sim__turboflow.md) | 최근접 운전점 탐색이 전체 이력 선형 탐색 | turboflow/axial_turbine/performance_analysis.py find_closest_operation_point |
| [turbo-sim/turboflow](../analyses/turbo-sim__turboflow.md) | LHS 표본 평가 중 예외를 bare except로 삼켜 실패 원인을 숨김 | turboflow/axial_turbine/performance_analysis.py get_initial_guess |
| [turboderp-org/exllamav3](../analyses/turboderp-org__exllamav3.md) | 예전 컴파일러용 인라인 asm 우회(강제 MAD)가 새 nvcc 에서는 오히려 느려짐 — asm 최적화는 컴파일러 버전마다 다시 측정 | exllamav3/exllamav3_ext/quant/codebook.cuh |
| [unslothai/unsloth](../analyses/unslothai__unsloth.md) | 한 행 전체(65536 폭)를 32 워프 프로그램 하나에 올리면 레지스터가 모자라 B200 에서 더 느려짐 — 작은 청크·적은 워프가 이김 | unsloth/kernels/cross_entropy_loss.py |
| [unslothai/unsloth](../analyses/unslothai__unsloth.md) | exp(x - logsumexp) - 1 을 그대로 쓰면 확신 레이블 기울기가 0 으로 사라짐 | unsloth/kernels/cross_entropy_loss.py |
| [upb-lea/gym-electric-motor](../analyses/upb-lea__gym-electric-motor.md) | 스위칭 시점마다 파이썬 리스트 컴프리헨션(u_in = [u*u_s ...])과 integrate 호출 | src/gym_electric_motor/physical_systems/physical_systems.py SCMLSystem.simulate |
| [verl-project/verl](../analyses/verl-project__verl.md) | 엔진 간 gpu_memory_utilization 값을 그대로 복사 — 정의가 달라 OOM | docs/perf/perf_tuning.rst |
| [verl-project/verl](../analyses/verl-project__verl.md) | 마이크로배치를 길이 합으로만 균형 — 어텐션 L² 항 무시 | verl/utils/tensor/seqlen_balancing.py |
| [vllm-project/llm-compressor](../analyses/vllm-project__llm-compressor.md) | 주석: 두 스레드가 기본 null 스트림을 쓰면 모든 연산이 직렬화되어 프리페치 겹침이 사라짐 | src/llmcompressor/pipelines/cache.py |
| [vllm-project/vllm](../analyses/vllm-project__vllm.md) | 버킷 간격이 넓은 CUDA Graph 캡처 크기는 패딩 토큰 낭비를 만든다(코드가 unpadded/padded 를 따로 집계하는 이유) | vllm/compilation/cuda_graph.py |
| [vwxyzjn/cleanrl](../analyses/vwxyzjn__cleanrl.md) | TF_XLA_FLAGS 에 --xla_gpu_deterministic_reductions 를 켜 결정성을 얻지만 속도가 줄 수 있음 — 측정 시 설정 명시 필요(추정) | cleanrl/ppo_atari_envpool_xla_jax_scan.py |
| [webdataset/webdataset](../analyses/webdataset__webdataset.md) | 시드 없는 셔플(pid+시각 시드)로 재현 불가 | src/webdataset/filters.py |
| [wilsonrljr/sysidentpy](../analyses/wilsonrljr__sysidentpy.md) | ERR 구조선택 루프가 반복마다 int(_to_numpy(xp.argmax(...)))·float(...) 로 호스트 값을 꺼냄 — 추정: GPU 백엔드에서 반복마다 동기화(그래도 25k 에서 37.9배) | sysidentpy/model_structure_selection/ofr_base.py |
| [wolfpld/tracy](../analyses/wolfpld__tracy.md) | 파이버 모드에서 전역 락 큐 사용 — 고빈도 존이 많으면 계측이 병목 | public/client/TracyProfiler.hpp |
| [xuecy22/AeroPlanax](../analyses/xuecy22__AeroPlanax.md) | lef 증분 계수에서 _Cx 등 (DH, beta, alpha) 표를 (alpha, beta, 0) 순서로 호출 — 정답 대조 테스트가 없어 남은 물리 버그 | envs/core/simulators/fighterplane/dynamics.py (delta_Cx_lef = _Cx_lef((alpha, beta)) - _Cx((alpha, beta, 0))) |
| [xuecy22/AeroPlanax](../analyses/xuecy22__AeroPlanax.md) | 같은 F-16 모델 소스가 dynamics/F16_jax 와 envs/core/simulators 에 중복 — 한쪽만 고쳐질 위험 | dynamics/F16_jax/hifi_F16_AeroData.py, envs/core/simulators/fighterplane/aero_data.py |
| [xuecy22/NeuralPlane](../analyses/xuecy22__NeuralPlane.md) | cuda.synchronize 없이 time.time() 으로 GPU 시간을 잼 — 비동기 실행으로 과소 측정 가능 | envs/measure_env.py |
| [xuecy22/NeuralPlane](../analyses/xuecy22__NeuralPlane.md) | 비교 대상 JSBSim 루프에 매 스텝 print — 기준선이 불리 | envs/measure_env.py |
| [xuecy22/NeuralPlane](../analyses/xuecy22__NeuralPlane.md) | 매 스텝 torch.tensor([0., dt], device=...) 생성(호스트→장치 복사, gpu-residency 위반)과 hstack 4회 연쇄 | envs/models/F16_model.py |
| [xuecy22/NeuralPlane](../analyses/xuecy22__NeuralPlane.md) | odeint_adjoint 를 롤아웃(기울기 불필요)에 사용 — 순방향만 필요하면 odeint 로 충분(추정) | envs/models/F16_model.py |
