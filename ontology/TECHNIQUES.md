# 기법 카탈로그 (정본)
이 표가 기법 id·분류·대표 이름의 단일 원천이다. `tfa build` 가 기법 페이지·index.json 의 제목과 분류를 여기서 가져오고, 저장소 기록에만 있는 새 id 는 끝에 덧붙인다(`tfa onto update` 는 작업 꾸러미의 catalog 행으로 덧붙임). 같은 기법이면 기존 id 재사용, 옛 id 는 ALIASES.md.

| id | category | 한 줄 |
|---|---|---|
| amdahl-split-timing | diagnose | 물리/전체 시간 분리, Amdahl 상한 계산 |
| layered-profiling | diagnose | 벽시계 → Nsight Systems → Nsight Compute |
| kernel-attribute-dump | diagnose | 레지스터·스필·occupancy를 코드로 출력 |
| effective-bandwidth-metric | diagnose | T_eff = 읽고 쓴 바이트/시간, memcopy 상한 대비 |
| thread-per-entity | kernel-structure | 스레드 1개 = 개체 1개 |
| substeps-in-kernel | kernel-structure | 하위 스텝 루프를 커널/scan 안에, 상태 레지스터 상주 |
| megakernel-whole-solve | kernel-structure | 연산별 커널 대신 풀이 전체 하나 |
| warp-per-entity | kernel-structure | 큰 상태는 워프 1개가 개체 1개 |
| lazy-auxiliary-compute | kernel-structure | 충돌·고장 등 부가 계산은 필요할 때만 |
| soa-layout | memory-layout | 필드별 배열, coalesced 접근 |
| table-interp-search | memory-layout | 이분/균등 격자 인덱스, 축 인덱스 공유 |
| fixed-capacity-buffers | memory-layout | 사전 할당 + atomic append + overflow 플래그 |
| auto-dense-sparse | memory-layout | 크기에 따라 dense/CSR 자동 선택 |
| shared-memory-stencil-cache | memory-layout | 재사용 있는 스텐실 입력을 공유메모리·레지스터에 |
| register-cap-sweep | registers-occupancy | 레지스터 상한 스윕 |
| compile-time-dims | registers-occupancy | 차원·설정을 컴파일 상수로 |
| fp32-default | precision | 소비자 GPU는 FP32 기본 |
| relative-coordinates | precision | 큰 절대좌표 대신 국소 원점 |
| single-source-dual-precision | precision | 소스 하나에서 FP64/FP32 생성 |
| mixed-precision-refinement | precision | 잔차 FP64 + 반복 FP32 |
| fma-control | precision | 검증 빌드 --fmad=false |
| compile-time-branching | divergence | 설정 분기를 템플릿·static 인자로 제거 |
| mask-instead-of-branch | divergence | where/마스크로 리셋·다중 주기 |
| fixed-step-integration | divergence | 고정 dt로 분기·꼬리 지연 제거 |
| per-entity-early-exit | divergence | 수렴한 개체 빠지고 남은 것만 |
| launch-coalescing | divergence | 독립 작업 여러 개를 launch 하나로 |
| cuda-graph-capture | launch-sync | 스텝 커널 묶음 녹화·재생 |
| conditional-graph-nodes | launch-sync | 수렴 루프를 장치 조건 노드로 |
| no-host-sync | launch-sync | .item/.tolist/nonzero/print 제거 |
| side-streams | launch-sync | 독립 단계 병렬 스트림 |
| jit-whole-step | jit-compilation | 스텝 전체 jit |
| static-args-recompile-guard | jit-compilation | static 인자·캐시로 재컴파일 방지 |
| vmap-batching | vectorization | vmap 으로 개체 축 배치 |
| fused-obs-reward-reset | training-loop | 관측·보상·종료·리셋 커널 융합 |
| ic-pool-masked-reset | training-loop | 초기조건 풀 + 마스크 리셋 |
| staggered-episode-start | training-loop | 에피소드 위상 엇갈림 |
| gpu-resident-rollout | training-loop | 롤아웃·GAE·업데이트 GPU 상주 |
| hotloop-dead-compute-removal | training-loop | 롤아웃에서 안 쓰는 계산 제거 + 계약 테스트 |
| prepare-feedback-split | training-loop | 관측 무관 계산 선행 |
| codegen-from-model | codegen | 모델 데이터에서 상수·테이블·커널 생성 |
| template-dsl-backends | codegen | 템플릿 DSL로 백엔드별 커널 |
| constant-matrix-autotune | codegen | 상수 행렬 박은 커널 후보 자동 튜닝 |
| nvrtc-runtime-cache | codegen | NVRTC 런타임 컴파일 + 디스크 캐시 |
| generator-safety-checks | codegen | 생성 코드 해시·잔차 검사 |
| matrix-free-newton-krylov | linear-algebra | JVP 기반 행렬 없는 풀이 |
| factor-apply-split | linear-algebra | 전처리 분해/적용 분리 |
| parallel-cyclic-reduction | linear-algebra | 순차 3중대각 대신 순환 축소 |
| small-block-elementwise | linear-algebra | 작은 블록은 GEMM 대신 원소곱 |
| riccati-structure | linear-algebra | Riccati 재귀 + 소형 행렬 커널 |
| partial-condensing | linear-algebra | 지평선 블록 묶기 |
| time-parallel-condensing | linear-algebra | 시간축 분할 병렬 |
| objective-based-convergence | convergence-control | 목적량(힘 등)으로 수렴 판정 |
| world-axis-sharding | multi-device | 개체 축 다중 GPU 분할 |
| halo-exchange-overlap | multi-device | 헤일로 교환 + 통신 숨기기 |
| record-replay-adjoint | differentiation | 순방향 dt·분기 기록, 역방향 고정 scan |
| measure-warmup-batch-sync | measurement | warm-up 제외, 배치 앞뒤 sync |
| matched-accuracy-benchmark | measurement | 같은 달성 오차에서 비교 |
| report-health-with-speed | measurement | 발산·overflow 0 함께 출력 |
| result-changing-opt-gate | measurement | 결과 변경형 최적화는 정확도로 판정 |
| bench-record-provenance | measurement | git 리비전·장비 JSON 기록 |
| ci-perf-gate | measurement | 고정 HW 기준 회귀 차단 |
| reference-parity-test | verification | 참조 구현과 필드별 대조 |
| negative-verification | verification | 버그 되살려 검증기 검증 |
| cpu-build-of-gpu-source | verification | 같은 커널 소스 CPU 빌드 테스트 |
| bit-determinism-test | verification | 두 번 실행 비트 비교 |
| validation-case-folder | verification | case/numerical/reference.json 구조 |
| adam-then-bfgs-polyalgorithm | algo-selection | 결정론적 손실이면 Adam으로 거칠게 → BFGS로 마무리하는 폴리알고리즘 |
| adaptive-mesh-refinement | algo-selection | 필요한 곳만 정밀화하는 적응 격자 |
| algo-selection-optimize-vs-rootfind | algo-selection | 정방계면 fsolve, 아니면 SLSQP 로 임무 풀이 선택 |
| algo-variant-per-size | algo-selection | 메시지 크기·토폴로지별로 all-pair 패킷 / NVLS / rsag 파이프라인 / zero-copy 변형 커널을 따로 둠 |
| alpha-beta-cost-model-select | algo-selection | 프로토콜 후보마다 성능 함수(지연+크기/대역폭)를 추정해 크기 구간별로 최적 프로토콜 선택 |
| associative-scan-linear-recurrence | algo-selection | 선형 순환을 (a,b)∘(a',b') = (a'a, a'b + b') 결합 연산의 블록 병렬 스캔으로(cub::BlockScan WARP_SCANS) |
| backend-partition-delegation | algo-selection | NPU가 못 하는 연산은 ONNX Runtime CPU 작업으로 넘기는 이종 작업 그래프(useORT) |
| backend-priority-dispatch | algo-selection | 입력 조건(dtype·헤드 차원·바이어스·장치)을 각 백엔드가 not_supported_reasons 로 검사하고 우선순위 목록 첫 통과 백엔드 선택 |
| batch-size-kernel-switch | algo-selection | 배치가 작으면 압축 가중치에서 바로 matvec, 크면(학습·프리필) 한 번 역양자화 후 cuBLAS matmul 로 런타임 자동 전환 |
| cell-list-binning | algo-selection | 셀 해시 계산 → thrust::sort_by_key → 공유메모리에 앞 원소 해시까지 올려 경계에서 cellStart/cellEnd 기록 |
| cheap-model-budget-matching | algo-selection | 목적 비용에 맞춘 알고리즘 선택(싼 목적=랜덤/언덕, 비싼 목적=SMBO, 반복 많으면 숲) |
| chunkwise-parallel-recurrence | algo-selection | Mamba-2 SSD — 청크 내부는 행렬곱(텐서코어) |
| coarse-probe-then-dense | algo-selection | 받음각 1° 거친 스캔 후 최대점 주변만 0.25° 세밀 스캔 |
| comm-steps-bytes-table | algo-selection | 알고리즘마다 "통신 단계 수"와 "회선 위 바이트"를 표로 두고 망 특성(지연/대역폭)에 맞춰 선택 |
| conv-algorithm-variants | algo-selection | 같은 층에 여러 구현(6중 루프, im2col+GEMM nn/nt/tn/tt |
| cpu-default-small-models | algo-selection | 작은 모델은 CPU 가 가장 빠르다며 장치 기본값을 CPU 로(NNODELY_DEVICE=gpu 로 전환) |
| cpu-for-small-mlp-policy | algo-selection | MLP 정책 온폴리시 학습은 CPU 권장(GPU 사용 시 경고) |
| delegate-to-native-library | algo-selection | 비지배 정렬·하이퍼볼륨을 C 라이브러리(moocore)에 위임, 한도 밖만 자체 구현 |
| dense-output-root-search | algo-selection | 재적분 없이 조밀 출력 보간 위에서 1차원 최소화(Brent) |
| dual-backend-dispatch | algo-selection | numpy/CasADi 이중 백엔드 디스패치로 물리 코드 하나를 수치·기호 양쪽에 |
| early-stop-partial-sort | algo-selection | 필요한 개수만큼 순위가 매겨지면 정렬 중단(n_stop_if_ranked, n_fronts) |
| edge-hash-adjacency | algo-selection | 정점 쌍 해시(KA·a+KB·b)로 인접 관계 O(N) 구성 |
| encoder-auto-selection-timeboxed | algo-selection | 후보 인코딩을 시간 상한 안에서 시험해 최적 인코더 자동 선택 |
| fast-multipole-interaction | algo-selection | N체 입자 상호작용을 FMM(p=4, ncrit=50, θ=0.4)으로 O(N) |
| fast-vs-complete-analyzer | algo-selection | 정확한 분석기와 빠른 근사 분석기 두 가지(크기에 따라 선택) |
| fsal-reuse | algo-selection | FSAL(마지막 단계 f를 다음 스텝 첫 단계로 재사용) |
| golden-section-1d | algo-selection | 1차원 황금분할 탐색 |
| gp-hedge-portfolio | algo-selection | 여러 획득함수를 softmax 이득으로 고르는 포트폴리오 |
| grid-conv-for-irregular-tpu | algo-selection | TPU에서는 입자를 복셀 칸(칸당 1개, 중심 오프셋 저장)에 넣고 이웃 변위를 (분리) 합성곱으로 계산 |
| gumbel-sequential-halving-search | algo-selection | 루트에서 Gumbel-top-k 후보를 뽑고 sequential halving 으로 시뮬레이션 배분 → 시뮬레이션 수가 적어도 정책 개선 |
| halving-doubling-allreduce | algo-selection | 재귀적 벡터 절반·거리 두 배(reduce-scatter) + 역순 all-gather 로 2·lg(P) 단계만에 all-reduce |
| harmonic-balance-periodic | algo-selection | 주기 정상 응답을 시간 전진 대신 조화균형(푸리에 계수)으로 풀이 |
| ipopt-options-tuning | algo-selection | IPOPT adaptive mu + fast_step_computation, 선택적 CasADi jit·expand |
| layernorm-pqn-no-replay | algo-selection | 리플레이 버퍼·타깃망 없이 LayerNorm + Q(λ) + 다수 병렬 env 로 안정화한 PQN |
| linear-state-space-exact-sim | algo-selection | 선형 구조계를 상태공간으로 바꿔 lsim(이산 정확해)로 적분 |
| mass-matrix-form-selection | algo-selection | 전체 우변/전체 질량행렬/최소 질량행렬 세 형태 자동 판별, 수치 solve 는 numpy/scipy/사용자 함수 |
| mixed-integer-de-then-polish | algo-selection | 혼합 정수 공간은 시드 넣은 차분진화 후 연속 변수만 국소 다듬기 |
| model-subset-selection | algo-selection | 모델 부분집합 전수 탐색으로 최소 분산 조합 선택 |
| on-policy-distillation-cheaper-than-rl | algo-selection | 작은 모델은 RL 대신 큰 모델로부터 on-policy 증류 |
| order-vs-stepsize-tradeoff | algo-selection | 작업량=f 평가 수로 보고, 허용오차에서 h 를 최대로 하는 차수 선택(실무 3~9차) |
| paired-explicit-rk | algo-selection | 안정성 다항식 최적화로 만든 PERK(쌍 명시 RK) 다중률 적분 |
| pivoted-qr-greedy-selection | algo-selection | 열 피벗 QR 한 번으로 센서(행) 순위를 탐욕 선택 |
| point-octree-neighbor-query | algo-selection | 점 옥트리로 삽입 후보 근접 거리 검사 |
| polyalgorithm-warm-retain | algo-selection | 정적 튜플 폴리아고리즘 사다리로 고속 준뉴턴→강건 신뢰영역 순 에스컬레이션 및 성공 알고리즘 기억(retain_best) |
| problem-class-algorithm-dispatch | algo-selection | 기본 알고리즘 자동 선택(solve(prob) without alg) 과 강성 여부별 솔버 |
| prune-then-einsum-contraction | algo-selection | 질의 전 무관 노드(barren)·증거 축소로 모델을 잘라낸 뒤, 변수 소거를 einsum 축약으로 바꿔 opt_einsum 탐욕 경로로 계산 |
| scalar-residual-bracketed-root | algo-selection | 연립 유도계수 반복 대신 유입각 φ 1변수 잔차로 재정식화, 사분면 순서대로 괄호 찾고 Brent로 근 찾기(수렴 보장) |
| semicoarsening | algo-selection | 축마다 따로 반감하는 다중격자 조대화. 얇은 판도 면내 계층을 유지하고 벽돌 셀의 KE 를 다시 적분 |
| sequential-thresholded-least-squares | algo-selection | 릿지 회귀 → 작은 계수 0 → 남은 열만 재회귀, 지지집합이 안 바뀌면 종료 |
| sorted-vocab-prefix-sharing | algo-selection | 어휘를 사전순 정렬해 이전 토큰과의 최장 공통 접두사(LCP)만큼 파서 상태를 유지하고 다른 부분만 롤백·재매칭 |
| spectral-poisson-fft | algo-selection | 주기/디리클레/노이만 경계에 FFT·DCT·DST로 포아송 직접 풀이 |
| strassen-cost-gated-recursion | algo-selection | 메모리 읽기·쓰기 비용 모델로 이득일 때만 Strassen 한 단계 재귀 |
| stratified-resampling | algo-selection | 층화 재표집 |
| threshold-filter-radix-topk | algo-selection | 임계 T 이하는 버리고 초과만 후보 버퍼에 append, 버퍼가 k+B2 를 넘으면 radix select 로 k 개로 줄이고 T 갱신 |
| two-stage-gradient-then-simplex | algo-selection | SLSQP(기울기) 후 그 해에서 Nelder-Mead(벌점) 다듬기 |
| winograd-tile-selection | algo-selection | 채널 수·옵션에 따라 Winograd F(2,3)/F(4,3)/F(6,3)·im2col-GEMM·직접 합성곱 선택 |
| actor-learner-device-split | async-pipelining | Sebulba: 호스트당 8 TPU 코어를 액터 코어/학습자 코어로 나누고 궤적은 장치 간 직접 전송 |
| async-nonblocking-env-polling | async-pipelining | 원격 환경을 비차단으로 폴링해 준비된 환경만 처리, 모두 미준비면 짧게 sleep |
| async-output-copy-stream | async-pipelining | 샘플 토큰을 copy_to_host_async 로 먼저 띄우고 다음 step 진행, 디토큰화는 별도 스레드가 한 스텝 늦게 |
| async-prefetch-offloaded-activations | async-pipelining | CPU 로 오프로드한 보정 중간값을 핀 메모리에 두고 |
| async-prefetch-overlap | async-pipelining | 배경 스레드가 next(dataloader)+전용 스트림 non_blocking H2D |
| async-producer-semaphore-pipeline | async-pipelining | 생산자 Func 을 별도 태스크로 떼어 세마포어로 소비자와 동기화(생산·소비 겹치기, 실패 전파는 태스크 시스템) |
| async-rollout-off-policy | async-pipelining | sampling_steps_ahead(최대 정책 지연)로 샘플링과 학습을 동시에, 지연은 async/staleness_* 로 기록 |
| async-submit-callback-ring | async-pipelining | RunAsync로 입력을 연속 제출하고 완료는 콜백으로 받음 — bufferCount 개 버퍼가 진행 중 작업 수(파이프라인 깊이)를 정함 |
| async-tile-generation-cache | async-pipelining | 지형 쿼드트리 타일 메시·충돌체를 AsyncComputeTaskPool 에서 생성, DashMap 캐시 |
| bucketed-weight-broadcast-pipeline | async-pipelining | 가중치를 버킷으로 나눠 H2D·broadcast·엔진 reload 를 이중 버퍼로 겹치는 RL 가중치 동기화 |
| deferred-weight-grad | async-pipelining | 역전파를 입력 기울기(B)와 가중치 기울기(W)로 나누고 W 계산을 큐에 넣어 버블 자리에서 실행(제로버블) |
| double-buffered-sampling | async-pipelining | env 를 buffers 개 묶음으로 나눠 묶음별 pthread 가 정책 forward→D2H→OpenMP env step→H2D 를 번갈아 수행 |
| double-slot-copy-compute-overlap | async-pipelining | 스테이징 복사는 별도 스트림, 슬롯 두 쪽을 번갈아 써서 스텝 w 복사는 w-2 계산과만 충돌 — 짝·홀 이벤트로 순서 보장 |
| epilogue-pipelining | async-pipelining | 누산기를 epi_tile 조각으로 나눠 SMEM 슬롯 2개에 번갈아 쓰고 TMA 로 GMEM 에 비동기 저장 |
| event-fence-async-chaining | async-pipelining | 출력 버퍼에 동기화 이벤트를 붙여 반환 — 호스트 대기 없이 다음 GPU/NPU 단계가 이벤트를 기다림 |
| fine-grained-tma-gemm-pipelining | async-pipelining | 큰 K 블록(64x576)을 TMA 9개(64x64)로 쪼개 각 조각 도착 즉시 GEMM 시작 |
| intra-warpgroup-softmax-gemm-overlap | async-pipelining | 워프그룹 내 2단 파이프라인 — 반복 n 의 QK^T GEMM 과 n+1 의 PV GEMM 을 비동기 발행하고 그 사이 softmax |
| l2-bulk-prefetch | async-pipelining | 곧 읽을 가중치·KV 구간을 cp.async.bulk.prefetch.L2 로 L2 에 미리 올림 |
| layer-offload-dual-stream | async-pipelining | 층 단위 CPU 오프로드 — 계산 스트림·로드 스트림 2개와 이벤트로 i층 계산 중 i+1층 가중치 업로드·i-1층 해제를 겹침, 첫 블록은 상주 |
| loop-unroll-double-buffer | async-pipelining | 반복 횟수 알려진 루프를 2배 언롤(홀수면 첫 반복 peel)해 반복 간 입력·출력 이중 버퍼링 |
| modulo-scheduled-loop-pipelining | async-pipelining | 루프 본문 연산에 단계(stage) 번호를 매겨 프롤로그·정상상태·에필로그로 재작성하는 범용 소프트웨어 파이프라이닝(scf.for) |
| multistage-async-copy-pipeline | async-pipelining | num_pipeline_stages-1 개 타일을 cp.async 로 미리 적재(commit/wait_group) |
| overlap-cpu-schedule-gpu-forward | async-pipelining | GPU 가 forward(N)·sample(N) 하는 동안 CPU 가 post-process |
| oversample-partial-rollout | async-pipelining | 목표보다 많은 그룹을 과샘플링하고 완료 그룹이 차면 나머지를 중단, 접두사를 저장해 다음 롤아웃에 이어 생성 |
| page-prefetch-schedule | async-pipelining | 에폭 순서를 미리 알고 각 페이지의 첫·마지막 사용 배치를 계산해 슬롯 재사용 + 3 배치 앞 프리페치 |
| parallel-collect-train-threads | async-pipelining | 오프폴리시(SAC/TQC)에서 경험 수집과 기울기 갱신을 두 스레드로 동시 진행 |
| partial-rollout-resume | async-pipelining | 롤아웃 토큰 예산을 고정, 못 끝난 긴 궤적은 버퍼에 두고 다음 반복에서 이어 생성 |
| register-double-buffer-ps2r | async-pipelining | smem→레지스터 적재도 2단(RA/RB[reg_load_idx]) 이중 버퍼로 mma와 겹치기 |
| render-thread-decoupling | async-pipelining | 물리 스텝과 렌더(GUI·오프스크린 카메라)를 별도 스레드로 분리, 데이터 뮤텍스 + 이진 세마포어로 프레임 요청 동기화 |
| seamless-rollout-continuous-async-reward | async-pipelining | 연속 롤아웃 + 비동기 보상 계산 + 조기 종료로 동적 샘플링 GPU 유휴 제거 |
| seesaw-split-output-schedule | async-pipelining | 출력 행렬이 한 워프그룹 레지스터에 안 들어가면 좌우로 나눠 두 워프그룹이 KV 블록 2개를 교차 갱신(시소 스케줄) |
| smem-double-buffering | async-pipelining | smem 2단 버퍼 + 스레드 절반은 적재, 절반은 계산하는 파이프라인 분담 |
| streaming-ppo-chunks | async-pipelining | 완료된 롤아웃 그룹 청크부터 가치 순전파·정책 순전파·GAE·정책 역전파를 진행하고 마지막에 한 번만 옵티마이저 스텝 |
| tma-cache-hint-evict-first | async-pipelining | TMA 1D 대량 비동기 복사(cp.async.bulk) + mbarrier 완료 + L2 캐시 힌트(적재 evict_first, 저장 evict_normal) |
| tma-multicast-cluster | async-pipelining | 스레드블록 클러스터 안에서 같은 A/B 타일을 TMA 멀티캐스트로 한 번만 읽기 |
| trace-based-param-prefetch | async-pipelining | ZeRO-3 첫 스텝에 서브모듈 실행 순서를 기록하고 이후 스텝은 그 추적으로 파라미터 all-gather를 미리(prefetch_bucket_sz) 발행 |
| warp-specialized-pingpong | async-pipelining | 메모리 스레드(워프그룹) 1 + 계산 워프그룹 2, 계산 스레드는 RHS 열을 나눠 같은 LHS 공유, 누산기는 compute_context 안에서만 생성 |
| warp-specialized-producer-consumer | async-pipelining | Triton TensorDescriptor(TMA) 로드/스토어 + warp_specialize K 루프 + 설정 사전 가지치기 |
| dsa-lightning-indexer-topk | attention-kernels | 소수 헤드의 FP8 인덱서가 q·k 를 ReLU 후 헤드 가중합해 점수, 쿼리마다 top-k(2048) 키만 메인 어텐션에 남김 |
| fixed-split-size-kv-decode | attention-kernels | split-KV 디코딩에서 분할 개수 대신 분할 크기를 고정(예 KV 1000 → 256×3 + 232) |
| gqa-head-packing | attention-kernels | 디코드 어텐션에서 K/V 헤드 하나를 공유하는 Q 헤드 묶음(GQA 그룹)을 MMA 의 M 축으로 쌓아 텐서코어 사용 |
| hybrid-linear-softmax-attention | attention-kernels | 7개 lightning(선형) 어텐션 층마다 softmax 1층(1/8), 블록 내 left-product·블록 간 KV 상태 right-product |
| native-sparse-attention-three-branch | attention-kernels | 압축(l=32,d=16)·선택(블록 64, 16개)·슬라이딩 창(512) 세 갈래 희소 어텐션을 처음부터 학습 |
| online-softmax-flash-tiling | attention-kernels | 타일 연산(row_max·sub_row·exp2·mul_row·div_row)으로 쓴 FA3 급 어텐션, log2e*스케일 상수 접기 |
| quantized-kv-flash-decode | attention-kernels | 양자화(q4/q8/fp8) KV 캐시에 대해 Q 를 int8 로 양자화해 KQ 를 정수 내적, 온라인 softmax 를 레지스터에서 |
| split-kv-flash-decoding | attention-kernels | 긴 KV 를 여러 CTA 가 나눠 부분 softmax(max, sum)를 만들고 마지막에 병합(멀티블록·flash-decoding) |
| analytic-search-space-pruning | autotuning | GEMM 타일 탐색 공간을 레지스터 용량(최대 출력 타일)·공유메모리(최대 K 타일·단계)·산술강도 대비 ridge point(워프 수)로 잘라 측정 후보를 줄임 |
| analytic-sm-qp-count | autotuning | 통신 커널이 쓸 SM 수·QP 수를 토폴로지와 통신량으로 해석적으로 계산(자동 튜닝 제거) |
| analytic-tile-cost-model | autotuning | 후보 타일·클러스터마다 L1/L2 이동 바이트와 웨이브 효율로 사이클을 추정해 최소인 구성 선택(측정 없는 튜닝) |
| autotune-config-sweep | autotuning | 아키텍처·타입별 튜닝 정책(threads_per_block |
| autotune-dispatch-cache-file | autotuning | Triton autotune 승자를 공유 파일에 저장해 다음 실행·모든 랭크가 재사용(체크포인트마다 랭크 합집합 기록) |
| autotune-neighborhood-search | autotuning | 새 크기 버킷의 autotune 은 이미 측정한 이웃 버킷 승자에서 파라미터 1~2개만 바꾼 후보만 측정 |
| autotuning-codegen-per-device | autotuning | TVM 으로 커널 후보(타일·묶음 크기) 를 생성해 대상 장비에서 측정, 장비·모델별 결과(kcfg.ini, kernels.cc) 를 저장해 배포 |
| benchmark-gated-fusion | autotuning | 융합 후보를 실제로 컴파일·측정해 빨라질 때만 융합(템플릿 에필로그 포함) |
| coordinate-descent-autotune | autotuning | 휴리스틱 최선 설정에서 출발해 블록 크기·워프·단계를 한 축씩 이웃값으로 바꿔 0.1% 이상 빨라질 때만 이동 |
| cost-model-kernel-selection | autotuning | estimate_cycles = MAC/kernel_macs_cycle + 패킹 바이트/prepare_bytes_cycle + 병합 바이트/merge_byte… |
| differential-evolution-autotune | autotuning | 커널 하나에서 자동 도출한 설정 공간(블록·루프순서·L2 그룹·언롤·워프특화·스테이지·다중버퍼·인덱싱·PID 매핑)을 차분 진화(개체 40 |
| kernel-variant-tuning-knob | autotuning | 정확산술상 동일한 커널 변형(HalfSweep/FullSweep/FullSweepGlobal)을 설정으로 선택 |
| learned-cost-model-beam-search | autotuning | 스케줄 결정을 하나씩 내리는 거친→고운 빔 탐색, 각 부분 상태를 작은 신경망 비용 모델(특징 = 루프 중첩 통계)로 평가, 무작위 드롭아웃으로 다양화 |
| learned-cost-model-evolutionary-tuning | autotuning | 스케줄 후보를 진화 탐색(돌연변이)으로 만들고 XGBoost 비용 모델로 순위를 매겨 상위+ε-탐욕 무작위만 실측, 측정값으로 모델 재학습 |
| measured-beam-search-early-stop | autotuning | 커널 최적화 동작(upcast·local·TC·padto) 후보를 프로세스 풀에서 병렬 컴파일(10초 타임아웃·uop 3000 상한) |
| measured-plan-search | autotuning | 플래너가 후보 분해를 실제 실행 시간으로 평가(measure_execution_time) |
| microarch-tuned-kernel-variants | autotuning | 인오더 Cortex-A53 용 어셈블리 — 128비트 로드를 64비트 LDR + INS 로 쪼개 FMLA 와 이중 발행 |
| parameter-axis-sweep | autotuning | 값 축·2의 거듭제곱 축·타입 축(템플릿 인스턴스)의 데카르트 곱을 자동 벤치하고 처리량(GB/s·elem/s) 함께 보고 |
| per-arch-measured-tile-table | autotuning | GPU 세대별(Ampere·Blackwell·RDNA·CDNA·Pascal) 양자화 형식×열 수 별 스레드·occupancy·타일·stream-k 설정 표 |
| ram-budget-autotune-workers | autotuning | 원소 몇 개를 표본 측정해 평균 크기로 RAM 예산 / 크기 = 워커 수·프리페치 버퍼 크기 자동 결정 |
| rebenchmark-suspicious-finalists | autotuning | 탐색 중 측정은 빠르게 하고, 상위 후보(기본 8개)만 별도 작업자 프로세스에서 표준 반복으로 다시 재서 우연히 빠르게 찍힌 설정을 걸러냄 |
| runtime-autotune-in-custom-call | autotuning | 자동 튜닝 설정별 컴파일 커널을 모두 한 사용자 정의 호출에 넣고 첫 실행 때 장치에서 측정해 선택, 입력-출력 별칭 버퍼는 크기를 넘겨 측정 중 덮어쓰기 복원 |
| wave-quantization-tile-select | autotuning | 텐서코어 정렬(128B/원소크기 배수)·출력 타일(128x256) 배수·타일 수가 SM 수 배수(꽉 찬 마지막 웨이브)인 형상 선택 |
| allocator-aware-chunking | cache-blocking | 배열이 OS 할당 임계(Windows 약 1 MB VirtualAlloc)를 넘지 않게 65536 광선 단위로 분할 추적 |
| analytical-cache-blocksize-model | cache-blocking | SVE 블록 크기를 캐시 연관도(W)·세트 수(N)·라인 크기(C) 로 해석적으로 계산: kc = floor((W_L1-1)/(1+nr/mr))·N_L1·C_L1 |
| cache-resident-ray-blocks | cache-blocking | 광선을 256개 블록으로 나눠 블록이 모든 면을 통과하는 동안 버퍼를 L1/L2 에 상주, 최종 전파도 16384 묶음 직후 수행 |
| cache-size-tile-selection | cache-blocking | queryCacheSizes 로 L1/L2/L3·코어당 L3 몫을 읽어 kc(L1 에 mr×kc lhs + kc×nr rhs + 결과 블록) |
| five-loop-gemm-blocking | cache-blocking | GotoBLAS/BLIS 5중 루프 — jc(nc |
| fractal-block-traversal | cache-blocking | 작업집합이 로컬 캐시를 넘으면 블록 순회를 fractal Z/U 순서, 마지막 레벨 캐시까지 넘으면 Hilbert 곡선 순서 |
| gemm-operand-packing | cache-blocking | A 는 L2 로 한 번 패킹(ICOPY), B 는 3*UNROLL_N 열씩 잘게 패킹(OCOPY) 하고 곧바로 커널 호출 |
| hierarchical-tiling-block-warp-thread | cache-blocking | 블록 타일(smem) → 워프 타일 → 스레드 타일(레지스터 외적) 3단 계층 타일링 |
| l2-tile-rasterization-swizzle | cache-blocking | 프로그램 id를 GROUP_SIZE_M 묶음 순서로 재배치(tl.swizzle2d)해 같은 A 행 타일을 연속 블록이 공유, L2 적중률 향상 |
| layer-condition-cache-prediction | cache-blocking | 스텐실의 재사용 거리와 캐시 크기로 어느 레벨에서 적중/미스할지 해석적으로 예측(레이어 조건) |
| multi-level-tiling-sketch | cache-blocking | 공간축 S·축소축 R 을 "SSSRRSRS" 식 다단으로 쪼개 블록·vthread·스레드·레지스터에 대응 |
| sliding-window-recompute-elimination | cache-blocking | 직렬 루프에서 이전 반복이 이미 계산한 생산자 값은 건너뛰고 새로 필요한 부분만 계산(소비자 우선 순서로 워밍업 가드) |
| small-matrix-no-pack-path | cache-blocking | sup(small/unpacked) 경로 — m,n,k 중 하나라도 임계(MT/NT/KT=201) 미만이면 패킹을 건너뛰고 원본 보폭에서 바로 계산하는 전용 커널 |
| smem-promotion-subview | cache-blocking | 타일링된 linalg 연산의 피연산자 부분 뷰를 빠른 메모리(공유메모리) 버퍼로 승격하고 복사 삽입 |
| tiled-inverse-bit-identical | cache-blocking | 캐시 친화적인 패널(tiled) 역행렬이 원래 내적과 열 의존 순서를 유지해 비트 동일한 결과를 낸다 |
| weight-vs-activation-parallel-unpack | cache-blocking | 2비트 가중치 풀기 비용을 여러 활성 행에 나눠 쓰는 '활성 병렬' vs 여러 가중치 행을 한 호출에 처리하는 '가중치 병렬'을 배치 크기로 선택 |
| ad-tape-codegen-compiled-lib | codegen | CppAD 테이프를 C 소스로 생성해 -Ofast 컴파일한 동적 라이브러리로 평가 |
| algorithm-schedule-separation | codegen | 계산 정의와 실행 스케줄(tile·vectorize·parallel·compute_at·store_at)을 분리해 같은 알고리즘을 정확도 변화 없이 여러 스케… |
| autotune-runtime-feedback | codegen | 자동 튜닝 후보 생성기에 직전 후보의 실측 시간·레지스터·스필을 되먹임 |
| build-mode-optimization-flags | codegen | 빌드 모드별 최적화 플래그(standard -O1, release -O3, release_native -O3 -march=native) |
| compiled-hotspot-with-python-fallback | codegen | 핫 함수는 Cython(C++) 판과 순수 파이썬 판을 같은 이름표로 등록, 자동 선택 |
| constant-folding-functions | codegen | XML 함수 트리에서 상수 인자 연산을 로드 시 상수로 치환 + 값 캐시 |
| cse-symbolic-codegen | codegen | 함수 생성 시 공통 부분식 제거(cse 옵션, N log N) 후 평가·코드 생성 |
| cuda-device-rust-nvptx-link | codegen | 실험적 cuda-device: no_std Rust 장치 함수를 rustc --target=nvptx64-nvidia-cuda 로 PTX→ptxas cubin |
| cython-unchecked-indexing | codegen | Cython 경계검사·음수인덱스·0나눗셈 검사 끄기 + C++ vector |
| dag-scheduled-codelet-generator | codegen | genfft — 고정 크기 DFT 를 식 DAG 로 만들고 대수 단순화·CSE(해시 기반)·DAG 재귀 분할 스케줄링으로 레지스터 친화적 직선 코드 생성 |
| daveml-to-code | codegen | DAVE-ML 공력 데이터·식을 파이썬 모듈로 변환(표는 ndsplines 보간) |
| executor-priority-dispatch | codegen | trace 의 각 연산을 실행기 목록 우선순위대로 청구(전용 커널 실행기 먼저, 남은 것은 융합 실행기, 마지막은 항상 실행기) |
| expression-dag-to-flat-tape | codegen | 식 DAG(아레나, u32 id, 자식<부모 불변식)를 고정 크기 명령 테이프 + 단일 스크래치 버퍼 + 상수 풀로 낮춰 인터프리트 |
| fusion-superoptimizer-search | codegen | 커널·블록·스레드 3단계 그래프(μGraph)를 열거해 수학적으로 동등한 융합 커널을 탐색, 확률적 등가 검사로 검증 |
| generated-simd-kernel | codegen | xngen 템플릿(.c.in/.S.in) 에서 MR×NR·ld64/ld128·acc2/acc4 변형을 대량 생성, 벤치로 고름 |
| graph-to-c-static-workspace | codegen | 그래프에서 C 생성 — arg/res/work 구조체 사전 할당, malloc 없음 |
| model-codegen-compiled-solver | codegen | EKF 관측 야코비안·혁신 분산·칼만 이득을 symforce 기호식에서 C++ 템플릿 함수로 생성(공통 부분식 제거, 연산 수 주석) |
| native-c-abi-kernels-numpy-reference | codegen | NumPy 구현을 정의로, C 커널을 가속기로 — 버전 붙은 C ABI·ctypes 로딩·컴파일러 없으면 참조로 후퇴 |
| rule-based-schedule-fallback | codegen | 손 규칙 최적화 — 텐서코어 먼저(안 맞으면 패딩) |
| runtime-jit-asm-kernel | codegen | GEMM 서술자(M,N,K,ld,데이터형,플래그) 마다 m_blocking×n_blocking 누산기·완전 언롤 기계어를 직접 인코딩해 생성("build once |
| selective-op-build | codegen | 모델에서 뽑은 연산자 목록으로 필요한 커널만 등록·링크(바이너리 축소) |
| shape-range-kernel-dispatch | codegen | 대칭 변수(배치) 범위별로 다른 스케줄(배치 2·4 GEMV, 그 이상 Matmul)을 생성해 커널 안 스레드 불변 If 로 분기 |
| symbolic-jacobian-codegen | codegen | 심볼릭 해석 야코비안 + 희소 패턴을 코드로 생성(tearing 그래프에서 패턴 직접) |
| symbolic-prior-model-casadi | codegen | CasADi 기호 모델에서 연속·이산 동역학, 야코비안, 비용 헤시안을 함수로 생성 |
| template-source-codegen-exec | codegen | 인덱스 템플릿 제약을 한 번 파이썬 소스(for 루프 + linear_indices.append)로 생성·exec 해 모든 인덱스에 재사용 |
| all-to-all-megabatch-unshard | communication-overlap | 샤딩된 행렬 묶음을 all-to-all 한 번으로 '모으기+분배' 하고 랭크마다 다른 행렬 전체를 계산 |
| bf16-grad-reduce | communication-overlap | 기울기 reduce를 BF16으로, 파라미터 gather를 FP8로 해 DP 통신량 절감(DP≥128 링 알고리즘은 수치 주의, SHARP는 안전) |
| bucketed-grad-reduce-overlap | communication-overlap | 파라미터·기울기를 연속 버퍼로 두고 버킷 단위로 기울기가 준비되는 즉시 async reduce-scatter/all-reduce 발행 |
| collective-combine-threshold | communication-overlap | all-gather/reduce-scatter/all-reduce 결합 임계 바이트 조정 |
| collective-matmul-ring-overlap | communication-overlap | AsyncTP — TP의 all-gather/reduce-scatter를 GEMM과 청크 단위로 분해해 대칭 메모리로 겹침(micro-pipelining) |
| collective-pipeliner-next-iter | communication-overlap | 층 반복 while 루프에서 집합통신을 다음 반복으로 밀어 다음 층 계산 전체와 겹침(루프 peeling) |
| comm-compute-reorder | communication-overlap | 컴파일러 스케줄러가 집합통신을 앞당기고 wait 를 늦춰 독립 계산과 겹침(최대 메모리 증가 시 중단) |
| comm-fused-tile-scheduler-local-first | communication-overlap | AllGather+GEMM 타일 순서를 내 랭크 조각부터 시작하도록 회전(도착 순서 = 계산 순서) |
| comm-sm-budget-warp-specialized-a2a | communication-overlap | all-to-all 커널을 132 SM 중 20 SM(10 채널)만 쓰게 하고 워프 특화(IB 송신·IB→NVLink 전달·NVLink 수신 워프 수 동적 조정) |
| communication-overlap-streams | communication-overlap | all-gather 복사(전용 memcpy 스트림)와 순위별 matmul(두 계산 스트림 번갈아)을 겹침 |
| copy-engine-collective-matmul-decompose | communication-overlap | Async TP — all-gather+matmul 을 피어별 조각 matmul 로 쪼개고 전송은 SymmetricMemory + cudaMemcpyAsync |
| cpu-issued-rdma-zero-sm-comm | communication-overlap | RDMA PostSend 를 CPU 스레드가 발행해 통신에 GPU SM 0개 사용 |
| cross-layer-fsdp-prefetch | communication-overlap | scan 을 custom_vjp 파이프라인으로 바꿔 layer k 계산 중 W(k+1) all-gather |
| ddp-no-sync-grad-accumulation | communication-overlap | 그래디언트 누적 중 마지막 마이크로배치에서만 DP 기울기 동기화(no_sync / set_requires_gradient_sync) |
| deferred-epilogue-overlap | communication-overlap | 통신을 먼저 발행하고 결과가 필요한 지점에서 wait 할 때 에필로그(복사·감산)를 실행 |
| deferred-grad-reduce-scatter | communication-overlap | layer k 의 기울기 reduce-scatter 를 scan carry 로 넘겨 layer k-1 재계산+VJP 와 겹침(피크 4층) |
| domino-ep-microbatch-overlap | communication-overlap | 한 MoE 층 호출에 같은 모양 마이크로배치 여럿을 넣고 단계별로 번갈아 돌려 |
| dp-allgather-prefetch-rs-per-chunk | communication-overlap | ZeRO all-gather 를 반복 시작에 데이터 적재와 겹쳐 미리, reduce-scatter 는 모델 청크 역전파마다 즉시 |
| dual-microbatch-comm-overlap | communication-overlap | 장치 배치를 mb0/mb1로 나눠 한 마이크로배치의 EP 토큰 dispatch/combine을 다른 마이크로배치의 어텐션·전문가 계산과 8단계로 인터리브 |
| ep-etp-token-group-overlap | communication-overlap | MoE 에 ETP·EDP 그룹을 따로 두고 토큰 그룹 단위로 all-to-all 과 전문가 계산을 겹침 |
| ep-overlap-more-warmup-microbatches | communication-overlap | interleaved 1F1B 의 warm-up 마이크로배치 수를 늘려 EP all-to-all 을 계산과 겹치고 wgrad 분리로 PP 통신 겹침 |
| explicit-reshard-to-collectives | communication-overlap | 전파 뒤 피연산자 분할이 연산 요구와 다른 곳에 명시적 reshard 를 넣고 |
| flat-grad-single-allreduce | communication-overlap | multi_gpu_grad_sync='flat_allreduce' 로 DDP 대신 평탄 기울기 all_reduce 선택 |
| fp8-weight-allgather | communication-overlap | FSDP 에서 같은 모양 가중치를 하나로 쌓아 블록별 FP8 스케일을 한 번에 계산 |
| fsdp-prefetch-limit-allgathers | communication-overlap | FSDP backward_prefetch=BACKWARD_PRE + limit_all_gathers + bf16 MixedPrecision + HYBRID_S… |
| gdr-rdma-swap-in | communication-overlap | KV 블록처럼 잘게 쪼개진 H2D 복사를 CUDA 복사 엔진 대신 GPUDirect RDMA NIC 로 |
| generator-async-comm-overlap | communication-overlap | 파이썬 제너레이터 yield 를 통신 지점으로 써서 여러 배치의 계산·통신을 교차 실행 |
| gpu-initiated-rdma | communication-overlap | 전문가 부하 allreduce 를 torch.distributed 대신 커널 안에서 NVSHMEM putmem_signal |
| hierarchical-2d-all-to-all | communication-overlap | 2DH all-to-all — 노드 안(NVLink)에서 먼저 모으고 노드 간은 큰 메시지로 한 번 |
| latency-hiding-scheduler | communication-overlap | LIBTPU 플래그: async collective fusion |
| low-precision-communication | communication-overlap | FP8 양자화 reduce-scatter — 행 단위 스케일로 FP8 |
| low-rank-compressed-dp-sync | communication-overlap | 데이터 병렬 기울기 all-reduce 대신 저랭크 행렬만 동기화(PowerSGD 계열, 결과 동일) |
| moe-comm-gemm-reschedule-hfusion | communication-overlap | MoE layer0 은 M 축, layer1 은 N 축으로 타일 재배치 + 통신 전용 CTA 를 수평 융합(Comet) |
| nvls-multimem-reduce | communication-overlap | NVSwitch 멀티캐스트 multimem.ld_reduce 로 스위치에서 감산(NVLS) |
| optimizer-comm-schedule-overlap | communication-overlap | 옵티마이저 step 안에서 뱅크별 reduce_scatter → 갱신 → all_gather 순서를 명시적으로 짜고 희소 행 교환을 그 사이에 끼워 통신 겹침 |
| p2p-weight-transfer-elastic-join | communication-overlap | 새로 합류한 추론 인스턴스는 기존 인스턴스 CPU 에서 RDMA P2P(Mooncake transfer engine)로 가중치 수신 |
| planned-cross-sharding-param-sync | communication-overlap | 학습↔추론 서로 다른 샤딩 간 가중치 동기화 계획을 초기화 때 한 번 만들어 검증 후 매 반복 재사용 |
| pod-level-dp-chunked-dcn-flows | communication-overlap | 포드 내 12-way 모델 x 256-way FSDP, 포드 간 2-way DP; 호스트 1:1 기울기 전송을 작은 청크·다중 흐름으로 쪼개 DCN 혼잡 완화 |
| reduce-scatter-in-gemm-epilogue | communication-overlap | GEMM 에필로그에서 타일 결과를 해당 랭크 버퍼로 바로 원격 쓰기(GEMM+ReduceScatter 융합) |
| shard-to-shard-reshard-refit | communication-overlap | 학습 랭크는 자기 샤드만 보내고 생성 랭크는 (다르게 병렬화된) 자기 샤드 바이트만 받는 M-to-N 리샤드 refit |
| sliced-step-fifo-pipeline | communication-overlap | 버퍼를 NCCL_STEPS 칸 FIFO 로 나누고 head/tail 크레딧으로 슬라이스 단위 파이프라인 |
| sparse-delta-weight-sync | communication-overlap | 이전 동기화 대비 바뀐 원소의 위치(int32)+값만 전송하고 해시 체크섬 |
| sparsecore-collective-offload | communication-overlap | 집합통신을 SparseCore 로 오프로드(v7x), EP 토큰 통신은 SC0·FSDP 는 SC1 에 고정해 큐 분리 |
| streaming-diloco-fragment-sync | communication-overlap | 모델을 조각으로 나눠 조각마다 다른 오프셋에 바깥(outer) 동기화, 동기화는 별도 스트림에서 sync_delay 스텝만큼 늦게 적용해 계산과 겹침 |
| tile-centric-comm-primitives | communication-overlap | 타일 단위 wait/consume_token/notify 를 컴파일러 원시연산으로(통신 의존을 데이터 의존으로 표현) |
| tile-flag-spin-wait-in-gemm | communication-overlap | GEMM 생산자 워프가 청크별 시스템 플래그를 ld.acquire.sys 로 스핀 대기 후 TMA 적재 |
| tp-batch-split-overlap | communication-overlap | Domino — 배치를 독립 조각으로 나눠 한 조각의 TP 통신을 다른 조각 계산과 겹침 |
| tp-comm-wgrad-overlap | communication-overlap | 역전파에서 입력 all-gather/dgrad reduce-scatter를 async로 먼저 띄우고 그 사이 dgrad·wgrad GEMM 실행 |
| batched-raycast-shared-cast | contact-collision | 환경의 모든 라이다 빔을 한 번에 배치 교차 계산, 첫 요청 센서가 캐스트하고 나머지는 결과만 읽음 |
| bounding-circle-three-edge-test | contact-collision | 원형 물체는 외접원 교차 먼저, 바깥에서 들어오면 진입각 주변 다각형 변 3개만 검사(정리로 증명) |
| collision-function-grouping | contact-collision | geom 쌍을 (유형1, 유형2, 메시 크기 등) 키로 묶어 충돌 함수별로 vmap |
| contact-reduction-slots | contact-collision | 메시 쌍의 수천 접촉을 (법선 구간×2D 극점 방향) + 구간별 최대 깊이 + 복셀별 최대 깊이 슬롯으로 대표 부분집합만 남김 |
| gpu-friendly-model-variant | contact-collision | GPU 시뮬용 모델 변형 — 메시 대신 원시도형 충돌, 볼록 껍질 정점 상한(maxhullvert=32), 타원→피라미드 원뿔, impratio·condim 축소 |
| island-sleeping | contact-collision | 섬 단위 수면(속도 임계 이하가 일정 시간 지속되면 제외) |
| pairwise-vmap-masked-forces | contact-collision | 개체 쌍 n×n 충돌력을 이중 vmap 으로 계산하고 idx_b<=idx_a·비충돌 쌍은 select 로 0 |
| sap-newton-exact-line-search | contact-collision | SAP 접촉 문제를 볼록 뉴턴 + 정확/백트래킹 선탐색으로, 초기 추정이 이미 수렴이면 분해 생략 |
| single-query-batched-collision | contact-collision | 물체마다 공간트리 질의하지 않고 STRtree 한 번 질의 + 벡터화 intersects 한 번 |
| acceptance-ratio-trust-region-autotune | convergence-control | 실제/예측 감소 비율 4구간으로 근접(trust-region) 가중치를 순수 함수로 자동 조정 |
| adaptive-proposal-scaling | convergence-control | 수락률에 따라 제안 공분산 자동 조정 |
| adaptive-tempering-ess-bisection | convergence-control | ESS 목표로 다음 템퍼링 지수를 이분법 선택 |
| alm-penalty-tolerance-schedule | convergence-control | 증강 라그랑지안/페널티 외부 루프 — 페널티 ×5 증가, 내부 허용오차 ε←max(ε, βε) 점진 강화 |
| anderson-acceleration | convergence-control | 대수 루프 닫는 연결(ConnectionBooster)에만 Anderson 가속 고정점 반복 |
| bcl-tolerance-schedule | convergence-control | 증강 라그랑지안 외부 루프의 BCL식 허용오차·벌점 스케줄 |
| bounded-search-budget | convergence-control | 한 주기 검사 작업 수·시간 상한(bf_max_job_test=500, bf_max_time) |
| compute-budget-profile-ladder | convergence-control | 계획 시간이 예산을 넘으면 더 가벼운 후보 수 프로필로 내리고, 예산 45 % 미만이면 다시 올리는 적응형 MPC 부하 조절 |
| converged-quantity-triggered-refinement | convergence-control | 관심 출력(CD·CL 등)이 직전 2단계 대비 상대 1 % 안에 들면 다음 해상도로(최대 단계 수 상한) |
| decision-variable-scaling | convergence-control | 파라미터를 초기값 크기로 나눈 무차원 공간에서 최적화(diff_step·경계도 같은 공간) |
| defect-and-change-tolerance | convergence-control | 잔차·해 변화 두 기준 동시 종료 판정 |
| early-stop-condition | convergence-control | 손실·복잡도 조건식(사용자 줄리아 함수)으로 조기 종료, timeout·max_evals 예산 |
| eisenstat-walker-inexact-newton | convergence-control | Eisenstat-Walker forcing term으로 비선형 잔차 크기에 맞춰 Krylov 선형풀이 허용오차를 적응 완화 |
| embedded-rk-fsal-dense | convergence-control | Dormand–Prince 임베디드 오차 + FSAL + 조밀 출력 |
| eval-budget-domain-error | convergence-control | 평가 예산·정의역 오류를 명시적 예외로 처리 |
| eval-budget-sampler-selection | convergence-control | 시간 예산·평가 횟수 예산에 따라 샘플러 종류를 바꿈 |
| event-root-finding | convergence-control | 이벤트 함수 부호 변화 감지 후 brentq 로 정확한 불연속 시점 탐색 |
| exploration-decay-schedule | convergence-control | UCB kappa·EI xi 탐색 계수 감쇠 |
| f32-noise-aware-tolerance | convergence-control | fp32 잡음 바닥(_ALPHA_NOISE_EPS × /q1/)을 수렴 허용오차에 반영해 도달 불가능한 gtol 로 헛반복하지 않기 |
| failed-eval-penalty-value | convergence-control | 실패·발산한 시뮬은 목적값을 큰 값(value_if_failed)으로 두어 진화에서 자연 도태 |
| gradient-history-step-adapt | convergence-control | 연속 경사 방향이 같으면 스텝 ×1.25, 뒤집히면 ÷1.15 |
| gradient-projection-correction | convergence-control | 추론 후 제약 위반 에너지의 기울기로 몇 스텝 투영 보정 |
| hp-mesh-refinement | convergence-control | 구간 중점 잔차 기반 hp 적응 격자 세분 (직교 배치) |
| instability-fix-ladder | convergence-control | 불안정 처방 순서 — lr 을 5~10배 키워 불안정 확인 → warmup |
| jacobian-column-equilibration | convergence-control | 야코비안 열 노름으로 수치 좌표 평형화(단조 감소 계수) |
| layered-termination-criteria | convergence-control | 경사·목적·스텝 크기 수렴 + persistence(연속 충족 횟수) + 같은 점에 겹친 궤적 종료 |
| levenberg-regularization-schedule | convergence-control | 정규화 μ를 스텝 길이에 따라 ×10 증가 / ÷5 감소 |
| limit-solve-time | convergence-control | 솔버 최대 시간을 샘플 주기 Ts 로 제한 |
| lipschitz-backtracking-step | convergence-control | 국소 Lipschitz 추정으로 초기 γ, 하강 조건 위반 시 L×2·γ÷2 백트래킹 |
| log-space-damped-newton | convergence-control | 몰수·온도를 로그 공간에서 갱신하고 주성분·미량종 변동 상한으로 해석적 감쇠 계수 lambda를 산출해 선탐색 재평가 없이 양수성 보장 |
| lr-sweep-max-steps-estimate | convergence-control | 상수 lr 그리드 스윕에서 가장 빨리 훈련셋을 '완벽히 맞춘' 시도의 스텝 수를 max_train_steps 초기값으로 |
| lr-warmup-weighted-averaging | convergence-control | 평균 가중치를 (k+1)^r · lr_max^p 로 — 워밍업 초기 반복의 평균 기여를 줄임 |
| multi-criteria-adaptive-dt | convergence-control | 물리 한계 여러 개의 최솟값으로 dt 고르기 |
| multi-solver-multi-guess-fallback | convergence-control | 초기값 여러 개 x 풀이기 여러 개 순차 재시도 |
| noisy-solver-fd-trim-settings | convergence-control | 반복 CFD 와 결합된 트림은 FD 스텝을 크게(epsfcn 1e-3 |
| nonfinite-guard-early-return | convergence-control | NaN/Inf 에 도달하면 마지막 유한 상태 반환해 무한 반복 방지 |
| nonfinite-update-skip | convergence-control | skip_not_finite/skip_large_updates — NaN·Inf·거대 업데이트를 장치 안 불리언으로 판정해 해당 스텝만 건너뜀 |
| optimal-hard-threshold-rank | convergence-control | Gavish–Donoho 최적 하드 문턱·에너지 비율로 POD 랭크 자동 선택 |
| partial-convergence-acceptance | convergence-control | 최대 반복에서 잔차 대부분이 공력 상태에 있으면 부분 수렴으로 인정하고 진행(선택) |
| perturbed-retry-on-nonconvergence | convergence-control | 미수렴 점을 Re 1% 낮춰 재시도, 이상치 검출 |
| ph-adaptive-grid-refinement | convergence-control | 구간별 오차 추정 후 차수 증가량 P = log(오차/허용)/log(차수) 로 p 세분, 넘치면 구간 분할(h) |
| physical-sanity-early-abort | convergence-control | 최대 속도가 자유류의 10배를 넘으면 비물리 해로 판정(시작 과도 구간 이후에만) |
| physics-bounded-bracket | convergence-control | 작동점 RPM 브래킷을 물리로 제한(최대 전진비→rpm_min |
| pi-step-controller | convergence-control | 시간 클리핑 PI 스텝 크기 제어기(safety 0.95, factor 0.2~10, 지수 0.3/0.4) |
| pi-step-controller-learned-dtmax | convergence-control | PI 오차 제어 + 거부 이력으로 안정 dt 상한을 학습(탐침·후퇴) |
| pid-adaptive-dt | convergence-control | 발산 오차 기반 PID 시간 간격 제어 + 비유한 시 dt 절반(lax.cond) |
| polar-express-per-iteration-coefficients | convergence-control | Newton-Schulz 계수 세트 레지스트리(quintic |
| precision-aware-tolerance | convergence-control | float32 반복해의 잔차 바닥을 고려한 허용오차·정체 판정 |
| rank-revealing-pivot-threshold | convergence-control | 피벗 QR 의 수치 랭크 판정을 1e-6×최대피벗으로 엄격히 |
| relaxed-fixed-point-retry | convergence-control | 완화 고정점 반복(0.03) 미수렴 시 완화계수 절반으로 재시도 |
| residual-check-after-bracket-solve | convergence-control | 근 찾기 xtol 이 아니라 물리 잔차(질량유량 상대오차)로 수렴을 다시 확인 |
| resolution-escalation-retry | convergence-control | 솔버 수렴 실패 시 패널 수를 100→150→200 으로 올려 재시도 |
| secant-steffensen-fixed-point-acceleration | convergence-control | MultiApp 피카르 고정점 반복을 이전 두 반복값으로 Secant/Steffensen 가속 후 이완 |
| sequential-domain-reduction | convergence-control | 진동·이동 감지로 탐색 범위 순차 축소(SDR) |
| sliding-window-termination | convergence-control | x·f·제약위반 변화량을 기간(period) 동안 관찰하는 견고한 종료 |
| time-budget-propagation | convergence-control | 남은 시간 예산을 내부 솔버에 전달 |
| two-tier-event-dt | convergence-control | 임계 사건 근접 구간에서만 세밀 시간스텝(dt_fine)으로 전환 |
| unbias-refit | convergence-control | 지지집합 확정 후 비정칙화 최소제곱으로 계수 편향 제거 |
| under-relaxed-outer-iteration | convergence-control | 외부 반복(목표 출력→질량유량)을 완화 계수로 섞어 갱신 |
| variable-scale-log-transform | convergence-control | 변수 스케일 지정 + 양수 변수 로그 변환 |
| wallclock-budget-schedule | convergence-control | 남은 시간 예산에 맞춰 단계 크기 키우기 |
| access-conflict-parallel-scheduler | cpu-parallel | 시스템별 컴포넌트 접근 집합 충돌 비트셋으로 비충돌 시스템 자동 병렬 실행 |
| async-distributed-evaluation | cpu-parallel | 평가 분산 백엔드(multiprocessing/joblib/dask/ray), 비동기형은 끝나는 대로 처리 |
| async-multirate-worker-queue | cpu-parallel | 무거운 저주파 서브모델(엔진 덱 10 Hz)과 I/O(시각화 60 Hz·디스크 로깅)를 별도 프로세스·스레드와 maxsize=1 최신값 큐로 비동기 분리 |
| async-parallel-trial-workers | cpu-parallel | n_jobs 병렬 시도 + JournalFileBackend 저장소로 여러 프로세스가 한 스터디 공유, max_total_trials 상한 |
| barrier-parallel-postupdate | cpu-parallel | PostUpdate 시스템별 상주 스레드 + 시작/종료 배리어 |
| batch-fitness-evaluator | cpu-parallel | 알고리즘과 분리된 배치 적합도 평가기(bfe) — 결정벡터 묶음을 한 번에 프로세스 풀로 |
| block-thread-split | cpu-parallel | 패널을 블록으로 나눠 블록당 std::thread, join 후 부분합 |
| cacheline-aligned-work-slots | cpu-parallel | 작업을 워커별 연속 구간으로 나누고(L2 친화), 슬롯을 64바이트 정렬해 거짓 공유 제거, 끝나면 링 순서로 남의 구간 훔치기 |
| chunked-static-schedule | cpu-parallel | 작업량·스레드 수·최대 청크로 static 청크 크기를 계산, 병렬 복사·설정은 청크 2048 static |
| cooperative-time-slicing | cpu-parallel | 핫루프에서 10 ms 마다 이벤트 루프에 양보 |
| future-pool-throttled-montecarlo | cpu-parallel | 몬테카를로 샘플을 std::async future 목록으로 num_threads 개까지만 띄우고 완료된 것만 회수 |
| hot-loop-batch-class | cpu-parallel | 항목 배열을 한 번 Rust 로 넘겨 보관하는 FnBatch 클래스 생성, run/rank 가 rayon par_iter 로 모든 코어에서 실행 |
| island-model-parallel-evolution | cpu-parallel | 비동기 섬 모델 — 섬마다 독립 진화, 토폴로지 따라 이주(병렬성과 다양성을 동시에) |
| lockfree-action-state-queues | cpu-parallel | 원자 포인터 링 버퍼 + 경량 세마포어 행동 큐, 슬롯 원자 오프셋 상태 버퍼 |
| low-overhead-thread-pool | cpu-parallel | 태스크 스케줄러를 우회하는 경량 스레드(Polyester @batch) + 1스레드면 직렬 |
| map-replica-workspace-partition | cpu-parallel | Function.map(n, openmp/thread) — 복제 i 마다 arg/res/iw/w 를 i*sz 로 분할, 메모리 객체 미리 체크아웃해 락 없이 병렬 |
| mpi-dynamic-task-farm | cpu-parallel | MPI 마스터가 ready 신호를 보낸 워커에 다음 하중 케이스를 보내는 동적 분배(ready/start/done/exit 태그), 결과는 케이스별 HDF5 |
| mpi-multistart-best-of | cpu-parallel | MPI 랭크별 무작위 초기 표본 다중 시작 후 최선 수집 |
| mpi-round-robin-population-eval | cpu-parallel | 개체 i 를 rank = i % size 에 배정해 평가, gather/bcast 로 세대 동기화 |
| mpi-scatter-model-eval | cpu-parallel | 모델 평가만 MPI scatter/allgather |
| multi-instance-isolated-sims | cpu-parallel | INSTANCE 번호로 도커 네트워크·서브넷·컨테이너 이름을 분리해 병렬 시뮬 |
| native-kernel-ctypes-offload | cpu-parallel | 핫 루프(UVLM·보 솔버)는 C++/Fortran 공유 라이브러리, 파이썬은 ctypes 로 조립만 |
| nogil-dynamic-part-scheduling | cpu-parallel | nogil 컴파일 커널을 스레드 풀이 공유 카운터로 다음 조각을 가져가며 실행(스레드당 약 4 조각, 최소 8 블록), 결과 비트 동일 |
| numa-first-touch | cpu-parallel | CPU 다중 스레드에서 배열을 쓸 스레드가 먼저 초기화(first-touch) |
| numa-interleave-bandwidth | cpu-parallel | 데이터를 사용할 스레드가 병렬 초기화(첫 접촉)해 NUMA 지역 메모리에 배치 |
| numa-irq-pinning | cpu-parallel | 통신 프로세스를 NIC 가 붙은 NUMA 노드에 고정하고 NIC 인터럽트도 같은 노드로 |
| offthread-native-call | cpu-parallel | Rust 호출 중 GIL 해제(py.detach) + 파이썬 ThreadPoolExecutor(num_threads=8) 배치 인코딩 |
| omp-schedule-hybrid-cores | cpu-parallel | P/E 혼합 코어는 OMP_SCHEDULE=dynamic, 동종 코어(AMD)는 static/auto |
| openmp-dynamic-schedule | cpu-parallel | 루프마다 상호작용 목록 길이가 달라 OpenMP schedule(dynamic) + 스레드별 임시 목록 |
| openmp-matrix-free-stencil | cpu-parallel | C++ 유한체적 A·x(내부+경계 잔차)를 |
| openmp-stage-parallel | cpu-parallel | 지평선 단계별 선형화·메모리 연결을 omp for nowait 로 병렬, 끝나면 스레드 수 복원 |
| optional-ray-remote-decorator | cpu-parallel | ray 가 있으면 remote 함수로, 없으면 직접 호출로 떨어지는 병렬화 데코레이터 |
| parallel-chunked-pread | cpu-parallel | 큰 I/O 를 4MiB 작업으로 쪼개 스레드 풀에서 병렬 pread/pwrite, 1MiB 미만은 스레드 풀 우회 |
| parallel-input-sets-bit-identical | cpu-parallel | 입력 파라미터 집합 여러 개를 rayon 풀로 병렬 풀이, 직렬 루프와 비트 동일 |
| parallel-mode-availability-check | cpu-parallel | 다중 프로세스 실행 가능·유리 여부를 환경으로 자동 판정, 기본은 비활성 |
| parallel-population-evaluation | cpu-parallel | ga/gamultiobj UseParallel + parpool(128) 로 개체 병렬 평가 |
| parallel-tree-predict | cpu-parallel | 랜덤 포레스트 트리별 예측을 스레드 병렬(sharedmem)로 |
| parallelism-mode-switch | cpu-parallel | serial / multithreading / multiprocessing / 클러스터(slurm 등) 선택, 결정론은 serial 에서만 |
| per-node-parallel-derivatives | cpu-parallel | 지평선 노드별 동역학·비용·미분 계산을 스레드 병렬(parallelFor), 비용 합은 omp simd reduction |
| per-thread-duplicate-accumulator | cpu-parallel | 병렬 루프 안 공유 카운터 대신 점별 카운터 배열에 쓰고 루프 후 직렬 합산(경합·원자 연산 없음) |
| pluggable-parallel-eval-backend | cpu-parallel | 함수 평가 병렬 백엔드(joblib·futures·mpire)를 프로토콜로 교체 |
| problem-size-resource-request | cpu-parallel | 현재 메시 정점 수 / 코어당 정점 수로 계산 노드 수를 자동 요청 |
| process-pool-episode-parallel | cpu-parallel | 시나리오 목록을 multiprocessing Pool.imap 으로 작업자에 분배, 공칭 실행은 pool.apply 로, 끝나면 풀 자동 종료 |
| seeded-independent-run-pool | cpu-parallel | MPI 로 입력 케이스당 코어 하나 |
| shard-data-generation | cpu-parallel | 비행 데이터 생성을 --shard i --n-shards N 으로 배열 작업 분할 |
| single-writer-snapshot-threads | cpu-parallel | 데이터마다 소유 스레드 1개, 다른 스레드는 불변 스냅샷만 읽고 명령은 큐로 |
| spawn-only-process-pool | cpu-parallel | 플랫폼 무관하게 spawn 시작 방식 강제 + 풀 생성 중 SIGINT 무시 + 전역 공유 풀 |
| stateless-tile-ukernel-api | cpu-parallel | 상태 없는 마이크로커널이 출력의 일부 타일(m_idx, n_idx) 만 처리 — 스레드 분배·스케줄은 호출 런타임에 맡김 |
| static-rank-partition | cpu-parallel | rank 별 균등 분할 인덱스(load_balance_inds) |
| subprocess-eval-pool-timeout | cpu-parallel | 평가를 독립 프로세스로 동시 N개 실행, 머신파일 코어 분배, 시간 초과 시 kill하고 폴더 보존 |
| task-graph-executor | cpu-parallel | Taskflow 작업 그래프(for_each_index·조건 노드)로 CPU 병렬·GPU 커널 순서화 |
| task-parallel-offline-stage | cpu-parallel | PyCOMPSs @task 로 축소·보간 오프라인 단계를 작업 병렬 |
| thread-affinity-pinning | cpu-parallel | CPU 토폴로지(캐시 공유 그룹)를 읽어 작업자를 그룹에 배치하고 constructive_sharing_mask 로 캐시 공유 이웃끼리 일을 나눔 |
| thread-count-invariant-parallelism | cpu-parallel | 연산 순서를 고정해 스레드 수와 무관하게 비트 동일한 병렬 분해 |
| thread-count-sweep-for-packing | cpu-parallel | 작은 모델은 스레드 1–32 스윕으로 스텝 시간을 재 노드당 여러 런을 채우는 CPU 수 결정 |
| thread-safety-level-declaration | cpu-parallel | 문제·알고리즘이 스레드 안전 수준을 선언, 파이썬 객체는 none → 스레드 섬 대신 프로세스 섬 자동 선택 |
| threadpool-parallel-rollouts | cpu-parallel | 샘플 정책 롤아웃을 스레드 풀에 작업으로 던지고 WorkerId 별 mjData 재사용 |
| unified-par-layer | cpu-parallel | rayon 병렬과 순차 폴백(wasm 스레드 없음)을 헬퍼 두 개에 몰아 한 코드 경로로, 원소별 연산만 통과시켜 결과 동일 |
| work-stealing-coprime-walk | cpu-parallel | 작업자별 실행 큐 + 빈 큐 작업자는 서로소 보폭의 무작위 순회로 다른 큐에서 훔침(소유자 PopFront 는 단일 스레드 최적화) |
| worker-initializer-state-ship | cpu-parallel | 프로세스 풀 작업자 초기화(initializer)에서 무거운 린터 객체를 dill 로 한 번만 역직렬화해 전역에 두고, 작업 단위(파일)에는 경로만 보냄 |
| worker-pool-scatter | cpu-parallel | 워커 풀에 모델 push·훈련집합 scatter 후 병렬 평가 |
| async-retry-exponential-backoff | data-pipeline | 재시도 가능한 오류만 지수 백오프로 재시도 |
| batched-paged-ingestion | data-pipeline | 페이지 토큰 단위 배치 수집 + 배치 내 중복 제거 후 일괄 쓰기 |
| bfd-sequence-packing | data-pipeline | 멀티팩 — 여러 시퀀스를 한 행에 이어붙이고 cu_seqlens 로 FA 에 경계 전달(FA 없으면 4D 마스크) |
| binary-format-io | data-pipeline | 필드를 이진(tobytes)으로 쓰기, 압축 선택 |
| block-shuffle-cache-limit | data-pipeline | 샤드 표본을 block_size 범위 안에서만 흩뜨리는 블록 셔플로 동시에 필요한 샤드 수(캐시 하한)를 제한 |
| bounded-prefetch-pump | data-pipeline | 전용 디스패처 스레드가 세마포어(depth) 배압으로 최대 N개 샘플만 미리 적재, FIFO 로 전달, 예외는 큐로 전파 |
| changed-only-sync | data-pipeline | 물리 엔진이 보고한 변경 링크만 ECM 에 반영(없으면 전수 비교) |
| checkpoint-restart-optimizer | data-pipeline | 매 배치 평가 결과 pickle 저장 → 이전 결과로 재시작 |
| checkpointable-loader-state | data-pipeline | 반복자가 get_state/set_state 를 가지며 워커 프로세스에도 상태를 전달해 결정론적 재개 |
| chunk-and-slab-io | data-pipeline | 큰 텐서는 512MB 청크로 쪼개 병렬 I/O(랭크당 동시성 16), 작은 텐서는 128MB 슬랩으로 묶어 I/O 횟수 감소 |
| chunked-resumable-archive | data-pipeline | 대량 롤아웃 결과를 청크 단위로 압축 저장, 체크섬 매니페스트로 재개·복구 |
| content-hash-build-cache | data-pipeline | Turbo 작업 해시(16자리 hex)별 빌드 산출물(.tar.zst+meta) 캐시를 CI에서 이식·복원 |
| control-data-plane-split | data-pipeline | 마스터는 객체 위치(복제본 기술자)만 정하고 바이트는 클라이언트끼리 등록 버퍼 간 직접 전송 — 중앙 서버가 데이터 경로에 없음 |
| craq-read-any-replication | data-pipeline | 체인 복제(CRAQ) — 쓰기는 머리에서 꼬리로, 읽기는 체인의 모든 복제본에 분산해 읽기 대역을 복제 수만큼 쓴다 |
| dependency-versioned-result-cache | data-pipeline | 파라미터 그룹별 단조 버전(Watched)과 선언적 의존성(@mode) + 값 해시 디스크 캐시로 무관한 변경 시 재해석 생략 |
| deterministic-shuffle-permutation | data-pipeline | 의사난수 순열(_prp, Feistel류)로 인덱스→샘플을 계산해 셔플 버퍼 없이 결정적·즉시 재개 가능한 랜덤 접근 |
| direct-io-gds-chunking | data-pipeline | GDS(GPUDirect Storage) 읽기 조각 2MB, O_DIRECT 정렬 4KB 를 2의 거듭제곱으로 조정 |
| eager-npz-weight-preload | data-pipeline | 추론 지연 제거를 위해 모듈 임포트 시 모든 대리모델 가중치(.npz)와 분포 통계를 메모리에 사전 적재 |
| elastic-deterministic-shuffle | data-pipeline | 정준 노드(canonical nodes) 기준 결정론적 전역 순서 — 실제 노드·GPU 수가 바뀌어도 같은 표본 순서·재개 |
| expiring-token-cache | data-pipeline | 만료 시각 기반 토큰 캐시(필요 시간 여유 포함) |
| failed-run-artifact-cleanup | data-pipeline | 실패한 실행의 큰 필드 파일은 지우고 로그·수렴 기록만 보존 |
| fast-sandbox-crun-tmpfs | data-pipeline | 코드 보상 샌드박스를 crun·미리 만든 cgroup·tmpfs 오버레이로 기동 0.04s |
| fingerprint-metrics-cache | data-pipeline | 설정·경로를 정규화한 SHA-256 지문으로 벤치 지표 디스크 캐시·무효화 |
| freshest-state-first | data-pipeline | 링크가 밀리면 상태 메시지는 최신 사본만 먼저 보내고 오래된 것은 버림(+mavlinkX 압축, RADIO_STATUS 흐름제어) |
| gpu-entropy-coding-compression | data-pipeline | KV 를 양자화 기호로 바꾼 뒤 (층, 채널) 별 CDF 로 GPU 산술 부호화해 저장·전송량 축소(CacheGen) |
| gpu-segment-tree-per | data-pipeline | 우선순위 리플레이 합/최소 세그먼트 트리를 CUDA 로 — 질의·하한 탐색은 질의당 스레드, 갱신은 레벨별 커널 |
| hash-delta-sync | data-pipeline | 경로+해시 목록 비교로 추가·삭제·이동만 담은 델타 계산 |
| hostmem-ckpt-then-hdfs-broadcast-restore | data-pipeline | 체크포인트를 호스트 메모리로 수 초에 덤프 후 HDFS 로 비동기, 복구는 DP 그룹당 한 워커만 읽고 broadcast |
| in-memory-replica-recovery | data-pipeline | 새로 합류·복구하는 그룹이 디스크 체크포인트 대신 살아 있는 피어에게서 HTTP/ProcessGroup 으로 상태를 직접 받음(별도 recovery 스트림) |
| in-memory-restart-and-breakpoint-persist | data-pipeline | 학습 프로세스 장애 시 에이전트가 공유 메모리 체크포인트를 긴급 영속화, 재시작 프로세스는 디스크 대신 메모리에서 적재 |
| incremental-remote-cache | data-pipeline | RDB 저장소 래퍼가 '마지막 완료 id 이후 + 미완료 id 집합'만 증분 조회해 캐시 |
| lazy-columnar-query | data-pipeline | LazyFrame 로 필터·열 선택을 계획으로 쌓고 요청 시 한 번 collect |
| length-bucketed-batching | data-pipeline | 배치의 몇 배 크기 버킷 안에서만 길이 정렬해 패딩 줄이기 |
| load-time-resharding | data-pipeline | 병렬성과 무관한 텐서 조각 메타데이터로 저장, 로드 시 새 병렬 설정에 맞춰 자동 리샤딩 |
| logical-physical-batch-dispatch | data-pipeline | 호스트별 논리 입력 피드와 전역 물리 배치를 분리해(InputDispatcher) 일부 호스트만 데이터를 읽고 나머지는 패딩, 모양만 변환 |
| lookahead-batch-nonblocking-h2d | data-pipeline | DataLoaderShard 가 한 배치 앞서 next() 를 부르고 현재 배치는 non_blocking 으로 GPU 에 보내 H2D 와 다음 배치 읽기를 겹침 |
| low-discrepancy-collocation | data-pipeline | Hammersley·Sobol·Halton·LHS 저불일치 샘플로 콜로케이션 |
| lowrate-index-hires-cache | data-pipeline | 10 Hz 트랙을 기본 타임라인으로 저장하고 전체 해상도는 필요할 때 비행별 일회용 캐시 DB 로 재파싱 |
| manifest-sampling-without-replacement | data-pipeline | manifest 기반으로 샤드를 비복원 샘플링해 체크포인트 단위로 정확한 토큰 수 진행 |
| memoize-static-data-load | data-pipeline | 정적 패키지 데이터 파싱을 메모이즈 |
| minibatch-fitness-full-hof | data-pipeline | 개체군 비교는 미니배치로, 명예의 전당(HoF) 순위는 전체 데이터로 |
| multi-disk-mirror-read | data-pipeline | 두 번째 NVMe 사본에서 병렬 읽기 |
| neat-packing-segment-ids | data-pipeline | 패킹 행의 attention_mask 에 샘플 번호(1,2,3..)를 넣고 cu_seqlens 로 바꿔 샘플 간 주의 차단 |
| numpy-inference-no-framework | data-pipeline | 학습은 PyTorch, 추론은 npz 가중치 + 순수 NumPy(의존성 제거) |
| ocdbt-aggregated-checkpoint-files | data-pipeline | 배치 쓰기를 하나의 버전으로 묶어 작은 객체 수천 개 대신 큰 데이터 파일+B+트리 인덱스로 |
| offline-artifact-disk-cache | data-pipeline | 대리모델 학습 데이터를 pickle 로 디스크 캐시 |
| opportunistic-direct-io | data-pipeline | 파일 구간 중 페이지 정렬된 가운데만 O_DIRECT 로 읽고 앞뒤 비정렬 부분은 버퍼드 I/O, 버퍼 비정렬이면 정렬 바운스 버퍼 경유 |
| page-aware-quasi-random-order | data-pipeline | 데이터 파일 페이지 몇 개만 버퍼에 두고 그 안에서 무작위 추출하는 준무작위 순서(무작위 접근 I/O 제거) |
| persistent-disk-result-cache | data-pipeline | 튜닝 결과(작업 해시→최선 스케줄 trace)를 JSON DB 에 쌓아 재컴파일 시 재사용 |
| persistent-shared-eval-store | data-pipeline | SQLite(WAL) 영속 캐시로 프로세스 간 공유·재시작 이어하기, Manager DictProxy 공유 |
| pinned-host-staging | data-pipeline | DataLoader num_workers>0 + pin_memory=True로 입력 준비·전송을 학습과 겹치기 |
| pinned-ring-async-h2d | data-pipeline | 페이지 고정 호스트 슬롯 16개 링 + 슬롯별 이벤트로 배치 H2D를 진짜 비동기 DMA로 |
| preallocated-decimated-logging | data-pipeline | 시뮬레이션 전 로그 버퍼 사전 할당 및 간격 축소 기록 |
| rank0-dispatch-broadcast-batch | data-pipeline | DataLoaderDispatcher — rank0 만 데이터셋을 읽고 num_processes 배치를 이어붙여 구조를 broadcast_object_list… |
| rendezvous-zero-copy | data-pipeline | eager 임계값 위로는 RTS/RTR 핸드셰이크 후 원격 GET/PUT 제로카피, 같은 주소 공간이면 직접 포인터 복사 |
| replicated-tensor-dedup-save | data-pipeline | 모든 랭크에 복제된 텐서(DDP 파라미터 등)는 쓰기 부하가 가장 작은 랭크 하나에 배정해 분산 저장 |
| restart-from-population-folder | data-pipeline | 평가마다 폴더·CSV 기록, 재시작 파일에서 최적 개체로 재개 |
| resumable-append-log | data-pipeline | 몬테카를로 입출력을 행 단위 로그로 쓰고 완료 인덱스를 읽어 중단 지점부터 이어 실행 |
| sharded-interleaved-input-pipeline | data-pipeline | 파일 샤드를 프로세스별로 나누고(interleave·병렬 map·병렬 batch, AUTOTUNE) 배치 축을 [장치수, 장치당] 으로 |
| sharded-sequential-io | data-pipeline | 작은 파일 다수를 큰 tar 샤드로 묶어 순차 읽기만 하게 하고 샤드를 노드·워커에 islice 로 분배 |
| shared-memory-index-passing | data-pipeline | 궤적 텐서를 공유 메모리에 미리 할당하고 프로세스 간에는 버퍼 인덱스(slice)만 전달 |
| shared-weights-version-poll | data-pipeline | 공유 메모리 정책 버전 번호만 폴링해 바뀔 때만 가중치 복사 |
| shm-checkpoint-async-persist | data-pipeline | GPU 상태를 피클 없이 연속 공유 메모리 버퍼로 바이트 복사하고, 별도 런처(에이전트) 프로세스가 비동기 영속화 |
| size-balanced-write-buckets | data-pipeline | 텐서 쓰기 항목을 크기 내림차순 탐욕(LPT)으로 쓰기 스레드·파일에 균형 분배 |
| sliding-window-dataset | data-pipeline | 시계열을 (batch, seq, window, dim) 창으로 미리 펼치고 녹화 경계를 넘지 않게 |
| sqlite-wal-incremental-vacuum | data-pipeline | SQLite WAL + synchronous NORMAL + 작은 청크 incremental_vacuum 백그라운드 회수 |
| step-checkpoint-restart | data-pipeline | N 분마다 resume.pt(가중치·옵티마이저·단계 위치·RNG) 저장, 중단 후 같은 지점부터 |
| streaming-shuffle-buffer | data-pipeline | 샤드 순서 셔플 + 고정 크기 버퍼에서 무작위로 꺼내는 스트리밍 셔플(시작 시 initial 만 채우고 바로 출력) |
| streaming-trace-parse | data-pipeline | 대형 JSON 트레이스를 C 백엔드 스트리밍 파서(ijson yajl2_c)와 랭크별 다중 프로세스로 읽기 |
| usrbio-shared-ring-zero-copy-io | data-pipeline | FUSE 경로는 메타 연산만, 데이터는 사용자-데몬 공유 메모리 Iov |
| versioned-shared-job-cache | data-pipeline | 동일 요청 작업 공유 + 입력 메타데이터로 버전 매긴 제한 LRU 캐시 + 동시 실행 상한 |
| zero-copy-framework-interop | data-pipeline | 원시 버퍼를 Arrow 배열로 복사 없이 감싸기(Array.from_buffers), 정렬 엔진은 polars/arrow/duckdb 교체 |
| zmq-ipc-req-rep-bridge | data-pipeline | 컨테이너-파이썬 간 ZMQ REQ/REP 를 IPC 소켓으로, 지연 응답 상관 처리 |
| allocation-count-diagnostics | diagnose | 조립 루프를 @allocations 로 감싸 할당 수를 매번 측정·경고(희소 패턴 성장 중·병렬 고정비는 제외) |
| async-activity-buffer-tracing | diagnose | CUPTI 활동 레코드를 고정 크기 비동기 버퍼로 받아 계측 오버헤드 최소화 |
| cache-upper-bound-headspace | diagnose | 배치를 메모리에 캐시해 로딩 비용 0 일 때의 학습 속도(상한)를 먼저 재고 최적화 여지를 판단 |
| collective-flight-recorder | diagnose | NCCL flight recorder(집합 통신 링버퍼 기록) + 온라인 설정 변경 추적 + 느린 랭크 탐지로 멈춤 원인 빠르게 찾기 |
| comm-comp-overlap-ratio | diagnose | 통신 커널 시간 중 계산과 겹친 비율을 누적 상태 스윕으로 계산 |
| complexity-fit-bigo | diagnose | 여러 입력 크기 결과를 O(1)/O(N)/O(NlogN)/O(N^2)/O(N^3)에 최소제곱 맞춤하고 RMS 보고 |
| copy-volume-sampling | diagnose | memcpy 복사 바이트를 샘플링해 줄별 복사량(MB/s)으로 숨은 데이터 복사 노출 |
| cpu-gpu-correlation-linking | diagnose | CPU 런치와 GPU 실행을 correlation id·외부 correlation으로 이어 연산자별 GPU 시간 귀속 |
| cpu-headroom-noisy-neighbour | diagnose | 데이터 로딩 CPU 사용률을 40% 이하로 유지 — CPU 가 바쁘면 GPU 커널 실행이 늦어져 학습이 느려짐 |
| device-choice-benchmark | diagnose | CPU 8코어 대 GPU(A40/A5000) 스텝 시간을 재 전체 런 시간을 환산해 장치 선택 |
| dry-run-workload-dump | diagnose | dry_run 으로 작업량(점유 셀·광선 수)만 덤프해 알고리즘 A/B |
| ecm-performance-model | diagnose | ECM 모델: max(T_OL, Σ T_nOL)로 캐시라인당 사이클 예측, 메모리 버스 활용률로 포화 코어 수 계산 |
| folded-stack-aggregation | diagnose | 샘플 스택을 'a;b;c 횟수' 한 줄로 접어 도구 간 공통 형식으로 집계 |
| framework-overhead-pct | diagnose | 같은 env 수로 순수 물리 스텝 SPS(디시메이션 정규화)와 env.step SPS 를 각각 sync 로 감싸 재고 overhead% = 100(1 |
| gil-idle-aware-sampling | diagnose | OS 스레드 상태와 GIL 보유 스레드를 함께 읽어 유휴·GIL 대기 샘플을 분리 |
| gpu-clock-boost | diagnose | nvidia-smi boost-slider --vboost 1로 메모리 클럭을 낮추고 코어 클럭을 올림(계산 바운드 LLM용) |
| gpu-idle-time-taxonomy | diagnose | GPU 유휴 시간을 호스트 대기·커널 간 지연·기타로 분류 |
| hw-counter-derived-metrics | diagnose | 하드웨어 카운터 이벤트 묶음과 공식으로 FLOP/s·DRAM 대역폭·연산 강도·벡터화율을 계산 |
| inject-solver-runtime-stats | diagnose | 생성 코드를 정규식으로 패치해 솔버 실행 시간·상태 통계 구조체와 QP 실패 조기 반환 삽입 |
| isolated-pipeline-benchmark | diagnose | 합성 데이터로 목표 스텝 시간을 재고 standalone_dataloader로 데이터 적재만 따로 재서 데이터가 병목인지 판정 |
| kernel-sequence-mining | diagnose | 자주 반복되는 커널 열을 찾아 융합 후보로 표시 |
| kv-cache-memory-estimate | diagnose | GGUF 헤더·명령줄로 가중치/KV(토큰당 바이트×컨텍스트)/계산 버퍼 추정 |
| latency-split-queue-device | diagnose | 지연을 전체 latency·장치 실행 시간·큐 대기 시간으로 나눠 평균·표준편차·횟수 기록 |
| launch-delay-stats | diagnose | CPU 런치 API와 GPU 커널을 correlation id로 짝지어 런치 지연·짧은 커널 통계 |
| loop-carried-dependency-analysis | diagnose | 레지스터·메모리 의존 그래프(DAG)의 최장 경로와 반복 간 의존 사이클 지연으로 지연 바운드 판정 |
| marker-region-counters | diagnose | 코드 구간 마커(LIKWID_MARKER_START/STOP)로 관심 구간만 카운터 측정 |
| null-injection-zero-cost-annotation | diagnose | 계측 함수 포인터가 도구 미주입 시 NULL — 주석 호출 비용을 분기 하나로, 초기화는 원자적 1회 |
| on-demand-trace-trigger | diagnose | 실행 중 작업에 설정 파일·데몬으로 추적을 원격 촉발 |
| out-of-process-sampling | diagnose | 대상 프로세스 메모리를 외부에서 읽어 스택 샘플링(계측 코드 없이) |
| pairwise-regroup-straggler-precheck | diagnose | 학습 전 노드를 짝지어 DDP 과제 실행 → 느린 노드를 빠른 노드와 다시 짝지어 2회 모두 느린 노드를 straggler 로 판정 |
| per-chip-batch-comm-roofline | diagnose | 통신 한계 판정식: bf16 matmul 은 토큰 배치>240 이어야 계산 묶임 |
| per-process-vram-attribution | diagnose | 프로세스별 VRAM·GPU 활동 귀속(OS 카운터·NVML·DRM fd 스캔) |
| per-step-exec-time-logging | diagnose | 매 제어 주기 RK4+제어 알고리즘 실행 시간(µs)을 측정해 로그 |
| perf-event-counter-groups | diagnose | perf_event_open 카운터를 PMU·CPU별 그룹 리더로 묶어 한 번에 읽고 반복 수로 정규화 |
| portability-blockers | diagnose | 핫스팟마다 I/O·난수·전역 상태·엔트리 스크립트 소재 등 이식 차단 사유를 붙이고 헬퍼의 차단 사유를 호출자에 전파 |
| preflight-memory-budget | diagnose | 파라미터당 16바이트(bf16 2+기울기 2+fp32 마스터 4+Adam 8 |
| queue-stats-bottleneck-locate | diagnose | 단계 사이 큐의 점유·대기 시간 통계로 병목 단계를 찾음(큐가 차면 뒤 단계, 비면 앞 단계가 병목) |
| registered-string-handles | diagnose | 반복되는 범위 이름을 한 번 등록해 핸들로 재사용(매 호출 문자열 복사 제거), 도메인으로 라이브러리별 분리 |
| roofline-analysis | diagnose | 커널 시간 = 첫 읽기(DRAM)+재읽기(캐시 크기에 따라 L2 2.5배·L1 8배)+쓰기, 연산시간과 95% 겹침 가정 + 발사 1µs |
| signal-deferral-python-native-split | diagnose | 타이머 시그널이 네이티브 호출 동안 지연되는 성질로 줄별 파이썬/네이티브 시간 분리 |
| smallest-layer-first-porting | diagnose | GPU 이식은 가속 모드→네이티브 라이브러리→직접 커널 순으로 가장 덜 침습적인 층부터, GPU 네이티브 프레임워크 코드는 그 안에서 최적화 |
| static-port-pressure-throughput | diagnose | 명령어별 실행 포트 후보에 부하를 최적 분배해 루프 1회 최소 사이클(처리량 하한) 예측 |
| straggler-rank-detection | diagnose | CUDA 이벤트 타이머로 랭크별 구간 시간 히트맵, 느린 호스트(0.5%) 제거 · GC 같은 소프트웨어 straggler 제거 |
| threading-layer-check | diagnose | Numba 가 느린 workqueue 스레딩 레이어로 떨어지면 UserWarning (TBB/OpenMP 없음 감지), 설정을 디버그 로그로 |
| threshold-allocation-sampling | diagnose | 할당-해제 순변화가 임계(1MB)를 넘을 때만 샘플 기록하는 저비용 메모리 프로파일 |
| tight-feedback-loop-first | diagnose | 고치기 전에 빠르고 결정적이며 실패를 잡을 수 있는 명령 하나부터 만들기 |
| topdown-microarch-analysis | diagnose | 파이프라인 슬롯을 Frontend·Bad Speculation·Backend(Memory/Core)·Retiring으로 계층 분해해 병목 가지를 따라 내려감 |
| trace-critical-path-attribution | diagnose | 트레이스로 CPU 연산자·런치·커널 의존 그래프를 만들고 최장 경로로 병목 종류 판정 |
| ad-constraint-jacobians | differentiation | 다물체 구속조건 야코비안을 JAX jacfwd/jacrev 로 자동 생성 |
| ad-response-sensitivity | differentiation | 응답 전체를 JAX AD 로 미분, 유한차분과 대조 검증 |
| adjoint-gradient | differentiation | 이산 adjoint 로 형상·운용 변수 기울기, 복소 단계 결과와 대조 |
| analytic-jacobian-for-stiff-solver | differentiation | 모터·부하가 해석적 야코비안을 제공하면 자동으로 암시적(LSODA/Radau/BDF) 솔버에 전달 |
| analytical-rbd-derivatives | differentiation | 동역학 알고리즘의 해석적 미분(RNEA/ABA/접촉 동역학 미분, 2차 미분) |
| autodiff-objective-gradient | differentiation | 추정기 분산을 torch autograd 로 미분해 SLSQP 에 jac 제공 |
| bitvector-sparsity-propagation | differentiation | 64비트 정수 하나에 방향 64개를 실어 의존성(희소성) 전파, 큰 문제는 거친 블록부터 세분 |
| branch-free-ad-environment | differentiation | 스칼라 템플릿 기반 분기 없는(branch-free) 대기·중력·좌표 변환 모델로 AD·EKF 테이프 재녹화 최소화 |
| cached-sparse-total-jacobian | differentiation | 점 집합별 희소 Jacobian(JT)을 캐시하고 설계변수 바뀔 때만 무효화, 여러 목적의 역전파를 행렬곱 한 번에 |
| complex-step-derivative | differentiation | complex-step 으로 구성 텐서(재료 접선) 계산 |
| const-jacobian-entry-folding | differentiation | (t, y, ẏ, 입력)과 무관함이 증명된 야코비안 원소는 컴파일 때 상수로 접어 매 평가에서 제외 |
| constant-linear-jacobian-declare | differentiation | 출력이 입력에 선형인 컴포넌트는 야코비안 (XᵀX)⁻¹Xᵀ 를 setup 때 상수 val 로 한 번 선언, compute_partials 생략 |
| derivative-skip-interpolation | differentiation | 유한차분 동역학 미분을 skip 간격 시점에서만 계산(병렬)하고 사이는 선형 보간 |
| differentiable-energy-to-force | differentiation | 에너지 함수만 쓰고 힘은 jax.grad 로 자동 생성 |
| dual-backend-autograd | differentiation | NumPy/PyTorch 이중 백엔드(Backend 프로토콜)로 같은 코드에 autograd 보존 |
| dual-shadow-linearize | differentiation | ForwardDiff 이중수 원소 타입 그림자 객체를 캐시해 야코비안(선형화) |
| fd-linearization-state-space | differentiation | 트림점에서 전진 차분(epsilon 0.01) 야코비안으로 선형 A/B/C/D 행렬 생성 |
| forward-mode-dual-ad | differentiation | ForwardDiff 듀얼수 기울기(소수 파라미터) + 유한차분 대안 |
| forward-mode-jacobian-few-params | differentiation | 파라미터 수가 적고 출력이 많은 잔차는 jacfwd(순방향)로 정확한 Jacobian |
| forward-reverse-mode-selection | differentiation | 좁은 행은 순방향 접선, 넓은 야코비안 행은 역방향(adjoint, SSA 테이프)으로 조립 |
| fused-energy-gradient-single-pass | differentiation | 제곱거리로 에너지와 기울기를 한 번에(sqrt 제거) |
| gauss-newton-forward-exact-adjoint | differentiation | 전방 뉴턴은 Gauss-Newton 접선, 수반(adjoint)은 정확 접선 |
| gpu-kernel-ad-enzyme | differentiation | GPU 커널 자체를 Enzyme autodiff_deferred 로 역방향 미분(커널 단위 AD) |
| graph-adjoint-linear-solve | differentiation | 전역 K U = F를 그래프의 solve_linear 노드로 두고 역모드(adjoint)로 설계변수 기울기 |
| hvp-forward-cache | differentiation | make_hvp — 같은 점에서 여러 헤시안-벡터곱을 순방향 추적 1회로 재사용 |
| implicit-adjoint-component | differentiation | 선형계를 암시적 컴포넌트로 두고 adjoint 로 미분 |
| implicit-diff-reuse-factorization | differentiation | AutoDiff 입력은 double 로 풀고 음함수 정리로 기울기 — 헤시안 분해 재사용 |
| implicit-fixed-point-vjp | differentiation | 고정점 반복을 원시연산으로 등록, 역방향은 adjoint 고정점 반복(전개 저장 없음) |
| implicit-function-ad | differentiation | 근찾기 반복을 AD로 추적하지 않고 음함수 정리(ImplicitAD.implicit)로 해의 도함수 계산 |
| jacobian-coloring | differentiation | 그래프 컬러링(SparseMatrixColorings)과 DifferentiationInterface로 희소 야코비안을 색채 수(O(χ)) 패스로 계산 |
| jacobian-free-adjoint-vjp | differentiation | 역방향 AD 테이프로 [dR/dW]^T·v 를 행렬 없이 계산(MatShell) |
| jax-jvp-vjp-in-mdo-component | differentiation | OpenMDAO 컴포넌트의 행렬 없는 편미분을 JAX jvp/vjp로 제공(compute_jacvec_product) |
| lazy-cached-jacobian | differentiation | 필요한 J[i,j] 만 계산하고 (출력,입력) 쌍별로 재사용 |
| local-ad-sparse-assembly | differentiation | 노드·엣지 국소 물리 함수를 순방향 AD(작은 Dual)로 미분해 전역 희소 Jacobian에 덧셈 조립 |
| odeint-adjoint-augmented | differentiation | odeint 를 원시연산으로, 기울기는 [y, vjp_y, vjp_t, vjp_args] 확장 상태를 역방향 적분 |
| parallel-fd-gradient | differentiation | 유한차분·복소스텝 기울기를 설계변수 라운드로빈으로 MPI 분할 |
| parametric-ad-tape-reuse | differentiation | CppAD 동적 파라미터(new_dynamic)로 암시적 RK 스테이지 AD 테이프를 스텝 간 캐시하고 분기 변화 시 자동 재녹화 |
| relevance-pruning | differentiation | 현재 미분 시드(설계변수→응답)와 무관한 시스템·변수를 그래프 도달성으로 판정해 선형 풀이에서 생략, 결과 캐시 |
| shared-kernels-capture-and-ad | differentiation | 같은 Warp 커널을 CUDA Graph 경로와 역방향 AD(BPTT) 경로가 공용, 버퍼는 인자로 |
| single-sweep-vector-forward-jacobian | differentiation | CppAD 다중 방향 단일 스윕 Forward(1, n, I)로 n번 반복 대신 1회 테이프 순회로 밀집 야코비안 계산 |
| smooth-log-concentration-gating | differentiation | 미량 화학종 하드 절단을 오버플로 없는 시그모이드 게이트와 해석적 로그 극한 미분으로 대체해 미분 가능한 평형 해석 지원 |
| sobolev-jvp-loss | differentiation | 출력 민감도(도함수) 데이터를 무작위 방향 JVP 로 맞추는 Sobolev 손실 |
| solution-sensitivity-reuse | differentiation | 수렴한 Jacobian을 재사용해 dN/dT, dN/dp 해석 감도를 추가 비용 없이 계산 |
| sparse-ad-mode-selection | differentiation | 희소 자동미분 + 전진/역방향 자동 선택 |
| sweeping-gradient-adjoint | differentiation | 이벤트 있는 ODE 의 스위핑 기울기법(역방향 adjoint 를 순방향 해 보간으로) |
| tangent-sensitivity-defect-correction | differentiation | 수렴해의 파라미터 미분을 접선 모드로 — 파라미터당 선형 풀이 1회, 솔버 자신의 Newton 선형화를 근사역으로 쓰는 결함 보정 |
| type-generic-ad-friendly-rhs | differentiation | 적분기 스크래치와 모델 실행기를 스칼라 타입 T로 제네릭화해 ForwardDiff.Dual로 정확 야코비안·선형화 계산 |
| zero-coordinate-shift-ad | differentiation | ZCS — 좌표마다 미분하지 않고 스칼라 이동 z 하나에 대해 미분해 DeepONet 도함수 비용 절감 |
| act-halting-early-exit | divergence | ACT 누적 정지확률로 위치별 반복 중단, 전부 멈추면 루프 탈출 |
| active-list-compaction | divergence | 활성 플래그의 프리픽스 합으로 활성 입자만 연속 목록에 압축해 이후 커널은 활성 수만큼만 launch |
| batch-with-per-slice-fallback | divergence | 일괄 연산 먼저, 실패하면 조각별로 재시도해 불가능 조각만 표시 |
| carryless-prefix-xor | divergence | 따옴표 마스크에 clmul(전부 1 과 캐리리스 곱) = prefix-xor 로 '문자열 내부' 비트를 한 명령에, 블록 간 상태는 산술 시프트로 전달 |
| conditional-softmax-rescale | divergence | FA4 — 행 최대가 임계(log2 단위)보다 적게 오르면 O 재스케일 생략(rescale_threshold) |
| early-exit-unconverged | divergence | 최적화 중엔 운용점 하나라도 미수렴이면 나머지 해석 중단 |
| encoded-task-switch | divergence | 과제 규칙을 정수 인코딩 배열로 두고 lax.switch 디코딩을 scan — env 마다 다른 규칙도 같은 프로그램으로 vmap |
| event-aligned-step-clamp | divergence | 다음 이벤트 시각에 스텝 끝을 맞추기 |
| event-overshoot-dense-interp | divergence | 이벤트·센서 샘플 시점을 강제 시간 노드로 쪼개지 않고 적응 스텝이 넘어간 뒤 dense_output 보간으로 평가 |
| event-root-spline-localization | divergence | 이벤트 함수 영점을 최근 스텝 점들로 만든 스플라인 위에서 brentq 로 찾음 |
| fixed-iteration-scan-solver | divergence | 반복 솔버(Jacobi·다중격자 V-cycle·smoother)를 lax.scan 고정 횟수로, 수렴하면 cond로 건너뜀 |
| fixed-timestep-accumulator | divergence | 렌더 프레임과 분리된 고정 dt 누적기 루프 |
| host-precompute-stage-inputs | divergence | RK4 각 단계의 시각·제어 입력을 호스트에서 미리 보간해 배열로 전달(jit 안 데이터 의존 분기 제거) |
| inbounds-after-explicit-check | divergence | 루프 밖에서 한 번 축 검사 후 @inbounds 전파(전역 bounds-check 끄기 금지) |
| mask-only-boundary-tiles | divergence | 인과 마스크를 대각선 블록에만 적용(STAGE 분리) — 비대각 블록은 마스크 없는 빠른 경로 |
| multirate-model-scheduling | divergence | 모델·FCS 채널별 실행 주기(rate, execrate)로 N 프레임마다만 실행 |
| pad-dynamic-slice-view | divergence | 에이전트 방향별 시작 인덱스를 switch 로 고르고 dynamic_slice 로 시야 자르기, 가시성은 scan 마스크 |
| skip-eval-zero-prior | divergence | 사전확률 0 인 후보는 모델 평가 생략 |
| smooth-piecewise-blend | divergence | 구간식 모델(대기층) 경계를 3차 다항식으로 이어 매끄럽게, 마스크로 분기 제거 |
| static-entity-skip | divergence | 정적 모델·하위 링크 집합을 유지해 갱신 제외 |
| static-shape-action-mask | divergence | 가변 길이 조합 문제를 최대 크기 고정 배열 + 불리언 행동 마스크로 표현(.at[].set 갱신) |
| two-arity-zoh-walk | divergence | 연속 내부 스테이지(0-인자)와 이산 경계(tick 인자)용 컴파일 워크를 이원화해 핫패스 분기 제거 |
| uniform-fastpath-vector-check | divergence | 범위 축소를 Cody-Waite 3항으로 먼저 하고 |
| verlet-skin-lazy-rebuild | divergence | 컷오프에 스킨(dr_threshold)을 더해 이웃을 만들고, 최대 이동이 스킨/2 를 넘을 때만 lax.cond 로 재구성 |
| warp-coalesced-requests | divergence | 워프 전체가 같은 목적지면 __match_all_sync 로 확인 후 리더 하나가 대표로 요청 발행 |
| async-partial-batch-recv | env-vectorization | num_envs 중 먼저 끝난 batch_size 개만 모아 반환(비동기 배치) |
| async-subprocess-vecenv-shared-memory | env-vectorization | 하위 프로세스 벡터 환경, 관측은 공유 메모리에 직접 쓰고 파이프로는 스칼라(보상·비용·종료)만 |
| batched-agent-calls | env-vectorization | 병렬 환경 관측을 모아 에이전트 act/observe 를 한 번에 호출(타임스텝 동기) |
| env-native-vectorization | env-vectorization | 환경이 is_vectorizable 이면 원격 프로세스 대신 한 객체에서 num_parallel 배치 reset/step |
| mpmd-multi-sim-vecenv | env-vectorization | MPMD 동시 실행으로 외부 솔버 M개를 정책 하나에 연결(step_async/step_wait) |
| torch-batched-linear-env | env-vectorization | 이산화 선형 상태공간을 torch 배치 행렬곱으로 N 개 동시 스텝 |
| vecenv-choice-dummy-default | env-vectorization | SubprocVecEnv 는 대부분 이득 없고 메모리만 먹는다며 DummyVecEnv 기본, 선택 가능 |
| vmap-domain-randomization | env-vectorization | 물리 파라미터(System)를 env 축으로 배치해 in_axes 로 vmap — env 마다 다른 질량·마찰을 한 커널에 |
| array-api-backend-dispatch | gpu-residency | Array API(array_api_compat) 네임스페이스 디스패치로 같은 알고리즘 코드를 NumPy/PyTorch/CuPy(CUDA)에서 실행 |
| buffer-requirements-zero-copy | gpu-residency | 백엔드 버퍼 요구조건(크기·정렬·버퍼 종류)을 질의해 맞는 사용자 버퍼는 직접 등록, 안 맞으면만 CPU 복사 |
| copy-compute-stream-overlap | gpu-residency | 입력 복사·계산·출력 복사를 별도 스트림 3개 + 이벤트로 묶고 반복 깊이 2로 다음 반복 H2D 를 현재 계산과 겹침 |
| double-buffer-group-activation-offload | gpu-residency | 층 그룹 단위 활성 CPU 오프로드 — d2h·h2d 전용 스트림 두 개 |
| gpu-capability-type-gate | gpu-residency | 활성 AD 타입은 GPU 커널에 못 가게 컴파일 타입 특성으로 막고(su2_gpu_capable_v) 호스트 경로 유지 |
| gpu-residency-tracking | gpu-residency | GPU 텐서 핸들의 상주 여부를 추적해 불필요한 gather(장치→호스트 복사) 회피 |
| graph-capturable-optimizer | gpu-residency | step·lr·inv_scale 을 장치 텐서로 두고 커널이 포인터로 읽어 옵티마이저를 CUDA Graph 에 캡처 가능하게(호스트 스칼라 제거) |
| input-memory-import-zero-copy | gpu-residency | 입력 메모리 출처가 백엔드 import 플래그와 맞으면 Map 후 Import, 아니면만 복사 워크로드 생성 |
| reloadable-nccl-group | gpu-residency | 오프로드 시 NCCL 프로세스 그룹을 파괴하고 재적재 때 재생성(dist.new_group 래핑) |
| sim-step-graph-review-checklist | gpu-residency | 시뮬 스텝 루프 리뷰 체크리스트 — 충돌 포함 프레임 통째 그래프·캡처 전 워밍업 |
| switchable-array-backend | gpu-residency | config 로 numpy/torch 백엔드·장치·dtype 을 바꾸는 호환 함수 계층 |
| vmm-ldpreload-gpu-offload | gpu-residency | LD_PRELOAD 로 캐싱 할당자의 cudaMalloc/cudaFree 를 CUDA VMM API 로 바꿔 학습 프로세스 GPU 메모리를 통째로 해제·복원 |
| zero-copy-sim-tensor-views | gpu-residency | PhysX GPU 버퍼(cuda_rigid_body_data 등)를 torch 텐서 뷰로 노출해 복사 없이 읽기·쓰기 |
| adaptive-penalty-update | gradient-based | ADMM 벌점 rho를 스펙트럼(최대·최소 고유값)/OSQP/선형 규칙으로 적응 갱신 |
| analytic-gradient-for-scipy | gradient-based | SSE 목적함수의 해석 기울기를 scipy minimize 에 제공 |
| batched-lbfgs-free-constants | gradient-based | 후보 식의 자유 상수를 torch L-BFGS 소수 스텝·초저 허용오차로 맞춤 |
| constant-opt-probability | gradient-based | 상수 최적화(BFGS, 8회, 재시작 2)를 매 반복이 아니라 확률 0.14 로만 |
| gradient-guided-sampling | gradient-based | 확산 역과정 매 스텝 x0 예측에 제약 에너지 기울기를 적용(분류기 없는 재학습 불필요 조건화) |
| inplace-newton-fd-jacobian | gradient-based | 제자리 FD 야코비안 + LAPACK getrf!/getrs! + 백트래킹 뉴턴 |
| lm-unconstrained-first-qp-fallback | gradient-based | LM 스텝은 촐레스키 무제약 먼저, 경계 위반 때만 웜스타트 QP |
| multi-round-lbfgs-resample | gradient-based | L-BFGS 예산을 여러 라운드로 쪼개 라운드마다 배치 재표집·이력 초기화 |
| multistart-acq-optimization | gradient-based | 무작위 대량 표본 → 상위 시드에서 L-BFGS-B 다중 시작 |
| multistart-constant-fit | gradient-based | 상수 최적화를 원래 값 1회 + 무작위 재시작 여러 번, 최고 점수 채택 |
| nonmonotone-linesearch | gradient-based | 이동평균 기준 비단조 Armijo 선탐색 + 필터 선탐색 |
| nystrom-pcg-newton | gradient-based | NNCG — 랜덤 Nyström 근사 헤시안 전처리 CG 로 뉴턴 방향 + Armijo 선탐색 |
| panoc-lbfgs-forward-backward | gradient-based | 사영이 쉬운 제약 위에서 전진-후진 고정점 잔차에 L-BFGS 방향 + 선탐색(PANOC) |
| parallel-linesearch-rollouts | gradient-based | iLQG 라인서치 스텝(로그 간격) 후보를 병렬 피드백 롤아웃으로 동시에 평가해 최선 선택 |
| pem-kalman-residual-sysid | gradient-based | 칼만 예측오차(innovation) 기준 PEM + 불안정 벌점 + ML 재가중 |
| preconditioned-two-loop-center | gradient-based | Hessian 대각 전처리는 two-loop 의 중심(H0)에만 적용, 없으면 gamma 스케일 |
| reduced-newton-gibbs-minimization | gradient-based | Gibbs 최소화를 원소 라그랑주 승수로 축약한 Newton(로그 변수·이완·대칭 linsolve)으로 풀이 |
| relative-curvature-guard | gradient-based | L-BFGS 쌍 채택을 s·y > eps·/s/·/y/ 상대 기준으로(절대·과격한 cautious 기준 폐기) |
| scaled-bounded-newton-linesearch | gradient-based | 잔차 스케일링·조건수(rcond) 검사·경계 클램핑 백트래킹 선탐색을 결합한 트림 뉴턴 풀이기 |
| screen-then-polish-multistart | gradient-based | 넓게 표본→싼 목적값만으로 선별→상위 몇 개만 기울기 하강 |
| self-scaled-quasi-newton | gradient-based | 자가 스케일 BFGS/Broyden(SSBFGS·SSBroyden) 밀집 역헤시안 + strong-Wolfe |
| smooth-max-min-approximation | gradient-based | max/min을 매끄러운 근사로 바꿔 기울기 연속 |
| smooth-penalty-mellowmax | gradient-based | 부등식 제약을 mellowmax로 매끄럽게 활성화하는 선형·이차 벌칙 |
| split-residual-jacobian-newton | gradient-based | 잔차와 야코비안 평가를 분리(SplitResidualJacobian)해 선탐색 기각·수렴 완료 시 야코비안 계산 생략 |
| variable-projection-lm | gradient-based | 변수 투영(VarPro) + Levenberg–Marquardt 로 지수 피팅 |
| constant-liar-batch | gradient-free | 실행 중(RUNNING) 시행을 나쁜 값으로 간주해 병렬 워커가 같은 근처를 제안하지 않게(기본 켜짐) |
| fisher-information-experiment-design | gradient-free | Fisher 정보 log det(D-최적)·trace(A-최적)를 차분진화로 최대화해 다음 시험 기동 설계 |
| global-then-local-optimization | gradient-free | 전역(DIRECT-L) 탐색 후 국소(BOBYQA) 다듬기 |
| inertia-schedule-profiles | gradient-free | PSO 관성 계수 감소 일정(quick/exhaustive 프로파일) |
| interleaved-random-configs | gradient-free | 대리모델 제안 사이에 무작위 설정을 확률적으로 끼워 넣기 |
| mirrored-sampling | gradient-free | 거울 표본(±z)으로 분산 감소 |
| restart-increasing-population | gradient-free | IPOP/BIPOP 재시작(인구 2배씩) |
| speculative-parallel-eval-cancel | gradient-free | 후보점 투기적 병렬 평가 + 불필요분 취소 + 값 캐시 |
| spsa-single-perturbation-gradient | gradient-free | 차원과 무관하게 초구 위 무작위 방향 1개로 경사를 추정(평가 2회) |
| tempered-smc-annealing | gradient-free | 적응 템퍼링(phi 0→1) SMC 로 우도를 점진 투입 |
| amortize-model-selection | hyperparameter-optimization | 모델 선택(교차검증 격자)은 끄거나 k 세대마다만 |
| async-successive-halving-pruning | hyperparameter-optimization | 비동기 연속 반감(ASHA) — 단계(rung) 도달 시 그때까지 완료된 경쟁자 중 상위 1/η 이면 승격, 아니면 즉시 중단(동기 대기 없음) |
| batch-size-token-warmup | hyperparameter-optimization | 배치를 첫 500B 토큰 동안 16M→64M 토큰으로 증가 |
| bayesian-autotune-comm-params | hyperparameter-optimization | 퓨전 임계값(0~64MB)·주기(1~100ms)를 처리량(바이트/초) 중앙값 점수로 베이지안 최적화 |
| heartbeat-zombie-trial-recovery | hyperparameter-optimization | 시행별 heartbeat 스레드 — 끊긴 시행을 FAIL 로 바꿔 재시도·샘플링 왜곡 방지 |
| latency-gated-model-size-search | hyperparameter-optimization | MLP 깊이 먼저·너비 나중 제한 탐색, 1 CPU 스레드 p99<50 ms·max<100 ms 를 통과한 크기만 후보, 보류 시드로 평가 |
| learning-curve-percentile-early-stopping | hyperparameter-optimization | 학습곡선 백분위 조기 종료 — min_progression·min_curves 충족 후 같은 진행도에서 하위 p% 시행 중단, patience 창·상위 보호 |
| log-reparam-search-space | hyperparameter-optimization | γ·GAE λ 는 1-γ 를 로그 균등으로, n_steps·batch_size 는 2의 거듭제곱 지수로 탐색 |
| lora-lr-scaling-rule | hyperparameter-optimization | LoRA 최적 LR ≈ 전체 미세조정의 10배(적합값 9.8), 모델 간에는 보정표 비율로 이전(transfer_lr) |
| median-stopping-pruner | hyperparameter-optimization | 같은 스텝의 이전 시행 중간값보다 나쁘면 중단(Median/Percentile), 문제 인스턴스 평균 최적화엔 Wilcoxon 부호순위 검정 프루너 |
| multi-fidelity-successive-halving | hyperparameter-optimization | 연속 반감(SH)·Hyperband로 적은 예산에서 대부분 탈락 |
| multi-round-increasing-step-tuning | hyperparameter-optimization | 계산 제약일 때 라운드1은 실제 길이의 ~10% 짧은 시도로 넓게, 라운드2는 좋은 점 몇 개만 실제 길이로 |
| mup-width-hparam-transfer | hyperparameter-optimization | μP — 폭 배수(width_mult)로 행렬 lr 을 1/폭, 출력층 입력을 1/폭, 어텐션 1/d 로 보정해 작은 모델 HPO 결과를 큰 모델에 이식 |
| optuna-pruned-hpo | hyperparameter-optimization | Optuna TPE(multivariate) + Median/SuccessiveHalving 가지치기, 학습 중 주기 평가로 나쁜 시도 조기 중단 |
| population-based-training | hyperparameter-optimization | ray tune PBT 로 Dyna 학습 하이퍼파라미터를 학습 중 탐색 |
| quasi-random-exploration-search | hyperparameter-optimization | 탐색 단계에선 베이지안 최적화 대신 준무작위(저불일치) 탐색 — 적응성이 없어 병렬·사후 분석·탐색 공간 재정의에 유리 |
| racing-intensification | hyperparameter-optimization | 경주(racing) — 도전자를 N=1,2,4… 인스턴스/시드로 두 배씩 늘리며 incumbent와 비교 |
| space-filling-initial-design | hyperparameter-optimization | Sobol 초기 시행 수 규칙(2×파라미터 수, 총 예산의 1/5 이하, 최소 5) 후 GP BO 로 전환 |
| tpe-density-ratio-sampling | hyperparameter-optimization | TPE — 상위 γ 비율(10%, 최대 25개) 좋은/나쁜 시행으로 두 Parzen 밀도를 세우고 l(x)/g(x) 최대 후보(24개 중) 선택 |
| vmap-over-seeds-hparams | hyperparameter-optimization | 학습 함수 자체를 seed(또는 하이퍼파라미터) 축으로 vmap 해 한 GPU 에서 수백 학습 동시 실행 |
| adams-bashforth-order-rampup | integrator-solver | 고정 스텝 Adams–Bashforth 가 쌓인 이력 수에 따라 1차(Euler)부터 차수를 올림 — 스텝당 함수 평가 1 회 |
| adaptive-esdirk-error-control | integrator-solver | 내장 오차추정 ESDIRK/RK(DP54·BS32·ESDIRK43 등) 적응 스텝 + 거부 시 되돌리기 |
| auto-stiffness-switching | integrator-solver | 고유값 추정으로 강성 감지해 양해↔음해 솔버 자동 전환(연속 횟수 히스테리시스) |
| closed-form-vehicle-dynamics | integrator-solver | 동역학을 운동학 자전거 모델·델타 모델 같은 닫힌 형식 1스텝으로(충돌은 BVH 후보 + OBB) |
| dag-level-scheduling | integrator-solver | 블록 그래프를 비순환 레벨(깊이)과 대수 루프로 분해해 한 번의 순서 평가 |
| red-black-multigrid-sor | integrator-solver | 적흑 순서 SOR(색별 커널 2개, 제자리 갱신) + 거친 격자부터 다격자, 격자별 최적 이완계수 |
| rl-solver-settings-reduction | integrator-solver | RL 용 MJX 설정 축소 — 솔버 반복 최소(Newton 은 흔히 1회) |
| structure-exploiting-integrator | integrator-solver | GNSF·lifted IRK 적분기 + 1·2차 민감도 동시 계산 |
| velocity-verlet-quaternion-renorm | integrator-solver | 속도 Verlet(평균 가속) 적분 + 쿼터니언 재정규화 |
| adaptive-loop-scan-saveat | jit-compilation | 저장점 축은 scan, 각 구간은 while_loop 거절 루프 + 보간으로 저장점에 정확히 맞춤 |
| aot-export-structural-hash-cache | jit-compilation | 기호 AST 구조 해시를 키로 jax.export 직렬화 산출물을 디스크 캐시 |
| atomic-publish-cache | jit-compilation | 컴파일은 <root>/tmp/<uuid> 에서, fsync 후 디렉터리 rename 으로 원자적 게시 + .committed 표식 |
| auto-compile-reduce-overhead | jit-compilation | 수식 모드 전환 시 CUDA 가 있으면 forward 를 torch.compile(mode="reduce-overhead") 로 자동 감쌈 |
| cache-key-quantization | jit-compilation | 캐시 키(허용오차)를 10의 거듭제곱으로 내림해 콜드 셋업 방지 |
| cached-partial-graph-traversal | jit-compilation | nnx.cached_partial 로 모델·옵티마이저 그래프 순회를 캐시, 매 스텝 상태 평탄화만 |
| casadi-jit-helper-functions | jit-compilation | CasADi 도우미 함수 JIT(-O3, ccache gcc) |
| chunked-unrolled-tuple-walk | jit-compilation | 스케줄 엔트리를 참조 보유 청크 튜플 + @noinline 장벽 + @generated 전개로 순회 |
| compile-ocp-once-to-function | jit-compilation | OCP 를 to_function 으로 한 번 함수화해 매 주기 set_value+solve 재구성 비용 제거 |
| compile-step-not-loop | jit-compilation | 적분 한 스텝만 torch.compile(dynamic=False), 지평선 루프는 파이썬에 두어 커리큘럼에도 재컴파일 없음 |
| compile-time-constant-precompute | jit-compilation | jax.ensure_compile_time_eval로 연산자 상수(고유값·역행렬)를 추적 밖에서 한 번만 계산 |
| compiled-objective-reactant | jit-compilation | 목적함수·도함수를 Reactant(XLA)로 추적 컴파일하고 서명별 thunk 캐시 |
| custom-op-fake-for-compile | jit-compilation | 외부 CUDA 커널을 torch.library.custom_op + register_fake 로 감싸 torch.compile 그래프 끊김 없이 사용 |
| dependency-slimming-load-time | jit-compilation | 재수출 의존성 정리로 로드 시간 절반 |
| device-lto-link | jit-compilation | -dlto + nvJitLink로 장치 코드 전체 링크 타임 최적화 |
| device-tensor-hyperparams | jit-compilation | inject_hyperparams — lr·b2 등 실수 하이퍼파라미터를 옵티마이저 상태 배열로 옮겨 jit 재컴파일 없이 학습 중 변경 |
| escape-analysis-noinline-barrier | jit-compilation | 필드 저장 전용 소비자에 @noinline 입력 수집 장벽을 두어 컴파일러 탈출 분석 O(N^3) 폭발 차단 |
| fixed-shape-projection | jit-compilation | 물체가 움직여도 배열 모양이 고정되도록 전 격자에 커널 적용(위상 변화 없는 미분 가능 투영) |
| function-barrier-type-stability | jit-compilation | Julia 함수 장벽으로 타입 안정성 확보 |
| gpu-pipeline-binary-cache | jit-compilation | Vulkan SPIR-V·드라이버 파이프라인 캐시를 파일로 저장해 콜드 스타트 제거(엄격한 무효화) |
| jit-dummy-warmup | jit-compilation | 실시간 루프 진입 전 더미 입력으로 모든 Numba JIT 함수를 사전 컴파일(warm-up) |
| jit-extension-version-cache | jit-compilation | 장치별 C++/CUDA 확장을 첫 사용 시 torch.utils.cpp_extension.load 로 JIT 빌드하고 빌드 디렉터리에 torch 버전 파일을… |
| jit-kernel-compile-cache | jit-compilation | CodeCache — shared_lock 으로 조회 |
| numba-jit-enumeration | jit-compilation | 조합 열거·검증 루프를 numba njit(parallel)로 컴파일하고 사전 워밍업 |
| numba-njit-hot-helpers | jit-compilation | 작은 핫 수식(추력·토크, 회전행렬)만 numba njit 정적 함수로 분리 |
| optional-jit-backend | jit-compilation | numpy/numba/JAX 백엔드 런타임 선택 |
| per-layer-compile | jit-compilation | 모델 전체 대신 트랜스포머 층마다 torch.compile(동일 층 재사용으로 컴파일 시간 단축) |
| persistent-compilation-cache | jit-compilation | 디스크 영속 컴파일 캐시(+XLA 퓨전별 오토튠 캐시) |
| precompile-workload | jit-compilation | PrecompileTools 로 bode/step/feedback/minreal 등 대표 호출 사전 컴파일 |
| ptx-once-driver-jit-regcap | jit-compilation | PTX 는 한 번만 만들고 드라이버 JIT 옵션(CU_JIT_MAX_REGISTERS)만 바꿔 레지스터 상한별 모듈 로드 |
| runtime-jit-shape-specialized-kernel | jit-compilation | 설치 시 컴파일 없이 형상·블록 상수를 박아 런타임 JIT(NVCC/NVRTC) 컴파일 후 캐시 |
| scalar-expression-graph-sx | jit-compilation | 스칼라 기호(SX) 그래프로 스칼라 위주 연산 가속 |
| scan-fold-constant-graph | jit-compilation | 루프를 fold 노드 하나로 — 길이와 무관한 고정 크기 그래프 |
| scan-rollout-compile-time | jit-compilation | 파이썬 for 루프 언롤 대신 jax.lax.scan 으로 롤아웃·GAE·에폭·미니배치를 감싸 컴파일 시간 축소 |
| self-registering-type-dispatch | jit-compilation | defaultdict.__missing__ 로 처음 본 타입만 검사해 처리기를 등록, 이후 같은 타입은 dict 조회 한 번(정적 메서드로 바인딩 비용 제거) |
| serialized-executable-cache | jit-compilation | 입력 시그니처별 컴파일 실행 파일을 serialize_executable 로 저장, 다음 프로세스는 백그라운드 스레드에서 역직렬화해 바로 호출 |
| shape-bucket-padding | jit-compilation | 가변 크기 데이터를 2의 거듭제곱·10의 배수로 패딩하고 마스크로 무시해 jit 재컴파일 횟수를 로그 수준으로 |
| skip-backward-codegen | jit-compilation | 미분 안 쓰는 커널은 enable_backward=False 로 역방향 커널 생성·컴파일 생략 |
| static-then-dynamic-recompile | jit-compilation | 처음엔 모든 모양을 정적으로 컴파일, 가드 실패로 흔들린 차원만 동적으로 표시해 한 번 재컴파일 |
| torch-compile-fullgraph | jit-compilation | torch.compile(fullgraph=True, dynamic=False)로 그래프 끊김·동적 shape 재컴파일 금지 |
| trace-prune-wrapper-ops | jit-compilation | 함수 호출을 기록해 출력에서 역추적, 래퍼·미사용 연산을 뺀 DAG 로 재실행 |
| type-erasure-despecialize | jit-compilation | FunctionWrappers 기반 자동 비특수화(AutoSpecializeCallable)로 사용자 함수·파라미터 타입 변경 시 JIT 재컴파일 제거 |
| xla-custom-call-env | jit-compilation | envpool 의 xla() 핸들로 env.step 을 jax 함수로 받아 롤아웃 전체를 jit |
| xla-jit-default-on-gpu | jit-compilation | TF 백엔드에서 GPU 있으면 XLA jit_compile 자동 켬, JAX 는 학습 스텝 jax.jit |
| batched-candidate-grid-search-kernel | kernel-fusion | 양자화 클리핑 축소율 후보 전부를 Triton 커널 하나에서 평가 |
| cost-model-priority-fusion | kernel-fusion | 생산자를 모든 소비자에 융합했을 때 절약되는 예상 실행시간(unfused-fused)을 우선순위로 탐욕 융합, 이웃 우선순위 동적 갱신 |
| custom-kernel-dsl | kernel-fusion | Pallas 로 블록 단위 사용자 커널(+비용 추정) |
| device-side-channel-primitives | kernel-fusion | 통신 연결을 장치 핸들로 커널에 넘겨 put/signal/wait 을 커널 안에서 호출(계산·통신 한 커널) |
| elementwise-chain-fusion | kernel-fusion | RMSNorm+RoPE+[B,S,HD]→[B,H,S,D] 전치를 한 Pallas 커널로(HBM 3패스→1~2패스), exact 모드는 0 ULP |
| epilogue-fusion | kernel-fusion | post-ops 속성으로 eltwise·sum·binary·스케일을 누산기 저장 직전에 적용(store_accumulators_apply_post_ops) |
| epilogue-quantize-dual-layout | kernel-fusion | 다음 GEMM이 필요로 하는 FP8 피연산자(행 우선 + 전치)를 레지스터에 타일이 있을 때 에필로그에서 바로 써서 별도 양자화·전치 패스 제거 |
| epilogue-quantize-next-layer | kernel-fusion | GEMM 에필로그에서 출력을 (스무딩 계수 곱 후) 워프 단위 최대값 축소·스케일 계산으로 바로 4비트 양자화해 다음 층 입력 형식으로 기록 |
| expression-template-lazy-eval | kernel-fusion | 식 템플릿(CwiseBinaryOp 등) + evaluator 로 a+b*c 같은 원소별 식을 한 루프·한 패킷 연산으로 융합 |
| fold-affine-into-weights | kernel-fusion | conv/linear 뒤의 BatchNorm·scale·bias·add, 앞의 pad를 가중치·바이어스·패딩 인자에 상수 접기 |
| fused-allreduce-norm-quant | kernel-fusion | all-reduce + 잔차 더하기 + RMSNorm + FP8/FP4 양자화를 한 커널로 |
| fused-cross-entropy | kernel-fusion | lm_head를 FP8로 계산해 e4m3 로짓을 쓰고, NVRTC CUDA 커널 1개가 softcap·MTP 손실과 e5m2 로짓 기울기를 한 패스로 |
| fused-gptq-block-kernel | kernel-fusion | GPTQ 블록 안 열 루프를 CUDA 커널 하나로 |
| fused-integrator-vector-ops | kernel-fusion | 적분기 내부의 연속 벡터 연산(abs·scale·addconst·inv 등)을 커널 하나로 융합(cv_usefused) |
| fused-linear-cross-entropy | kernel-fusion | LM 헤드 matmul + CE 를 토큰 청크 단위로 — 청크 로짓만 만들고 즉시 손실·기울기 계산, 로짓 버퍼 재사용 |
| fused-lora-autograd | kernel-fusion | LoRA QKV/O/MLP 융합 autograd 를 어텐션 코드 문자열 패치로 주입(다중 GPU 지원) |
| fused-moe-grouped-gemm-permute | kernel-fusion | ScatterMoE(Triton)·SonicMoE |
| fused-norm-and-activation | kernel-fusion | RMSNorm/LayerNorm/SwiGLU/GeGLU/RoPE 를 행 단위 Triton 커널로 융합, rstd 만 저장해 역전파 재계산 |
| fused-optimizer-kernel | kernel-fusion | Adam 의 m·v·p 갱신·편향 보정·가중치 감쇠·기울기 역스케일을 원소당 한 번 로드/스토어로 융합(ILP 4) |
| fused-parallel-projection | kernel-fusion | 같은 입력을 읽는 q/k/v·gate/up 투영을 출력 축으로 이어 붙인 넓은 Linear 하나로 |
| fused-preprocess-kernel | kernel-fusion | 자르기·뒤집기·정규화·채널 전치·패딩을 한 번 읽고 한 번 쓰는 단일 커널로 융합 |
| fused-quantize-transpose-kernel | kernel-fusion | 고정밀 입력을 한 번만 읽어 amax·행방향·열방향(전치) 양자화본과 스케일을 커널 하나에서 — TMA 대량 복사 + mbarrier 다중 버퍼 |
| fused-residual-layernorm-single-pass | kernel-fusion | 잔차 더하기+편향+LayerNorm 을 한 커널로 |
| fused-smoother-pass | kernel-fusion | 체비쇼프 한 스텝(잔차 차·Dinv 곱·방향·해 갱신)을 한 패스로 융합, 첫 스텝은 4연산을 1패스로 |
| fused-swiglu-per-token-quant | kernel-fusion | MoE 전문가 SwiGLU 를 계산하면서 바로 per-token(1x32) FP8 양자화·topk 가중치 곱·클램프 계수까지 한 커널에서(역전파도 융합) |
| fusion-by-saved-bytes | kernel-fusion | 생산자-소비자·형제 노드 융합을 절약되는 메모리 접근 바이트 점수 순으로 탐욕 결합 |
| generated-term-fusion | kernel-fusion | 방정식 항 튜플(시간+대류+확산…)을 생성 함수로 컴파일 타임에 펼쳐 셀당 커널 하나로 조립 |
| jagged-group-scale-kernel | kernel-fusion | MoE 그룹 GEMM 용 — 오프셋으로 나뉜 가변 길이 그룹마다 행별 FP8 스케일을 (행 블록 x 그룹) 2D 그리드 Triton 커널 하나로 |
| kernel-fusion | kernel-fusion | linesearch 의 jv=J@search·이차 계수·qacc/Ma/Jaref 갱신을 한 커널로, alpha 3개 동시 평가, 필요한 분기 안에서만 늦게 로드 |
| low-rank-outlier-branch-fused | kernel-fusion | SVDQuant — 이상치를 16비트 저랭크 가지 L1·L2 로 흡수하고 잔차만 4비트 |
| mingru-fused-scan | kernel-fusion | minGRU 게이트·하이웨이·리셋을 융합한 순방향/역방향 스캔 커널(타일 공유메모리 변형 포함) |
| multi-tensor-fused-optimizer-step | kernel-fusion | 스칼라 파라미터 업데이트를 multi-tensor-apply 융합 커널(_fused_adamw_) 하나로 |
| parallel-transformer-block | kernel-fusion | 어텐션과 MLP 를 직렬 대신 병렬로 계산(같은 입력)해 커널·통신 융합 여지 확대 |
| pattern-match-subgraph-fusion | kernel-fusion | 연산 그래프에서 LayerNorm·GELU·Attention·MatMul+Add·Conv+활성화 부분 그래프를 패턴 매칭해 융합 커널 하나로 치환 |
| register-resident-sinkhorn | kernel-fusion | mHC 혼합 행렬 Sinkhorn 정규화를 토큰 블록의 fragment(레지스터)에 올려 행/열 합 반복을 전부 레지스터에서 |
| triton-gae-kernel | kernel-fusion | (env, value) 쌍마다 Triton 프로그램 하나가 지평선을 커널 안에서 역방향 스캔 |
| wgrad-accumulate-into-main-grad | kernel-fusion | 기울기 누적 융합 — wgrad GEMM이 FP32 main_grad 버퍼에 바로 누적(beta=1), 별도 grad 텐서·덧셈 커널 없음 |
| batch-reduce-gemm | kernel-structure | BRGeMM — 주소 배열로 주어진 여러 작은 A_i·B_i 곱을 한 커널 안에서 같은 C 누산기에 합산(C += Σ A_i B_i) |
| batched-small-system-team-per-cluster | kernel-structure | 지역 소형 선형계 수천 개를 팀(블록) 하나당 하나로 배치 풀이 |
| chunk-carry-prefix | kernel-structure | 긴 시퀀스를 청크(kNThreads*kNItems) 로 나눠 블록 스캔하고 청크 끝 접두값을 smem 에 이월(prefix callback) |
| cyclic-half-sweep-gpu | kernel-structure | GPU 에서 대칭 절반 쌍을 순환 오프셋으로 스레드 균등 분배 + 공유메모리 교환 |
| demote-loop-unique-atomics | kernel-structure | 루프 인덱스로 유일하게 접근되는 주소의 원자 연산을 load-add-store로 강등 |
| embed-solver-in-graph | kernel-structure | ODE·근 찾기·보간을 계산 그래프 노드로 내장 |
| entropy-guided-blending | kernel-structure | 엔트로피 잔차가 양일 때만 안정화 볼륨적분으로 국소 전환 |
| flat-instruction-tape-eval | kernel-structure | 식 트리를 위상정렬된 평탄 명령 배열(op,i0,i1,i2)로 바꿔 switch 루프 하나로 수치 평가 |
| flattened-multidim-thread-index | kernel-structure | 1차원 스레드 id 를 차원별 stride 로 나눠 다차원 인덱스로 복원(요소×qp×성분 등) |
| gae-thread-per-row-vector-io | kernel-structure | GAE/V-trace 를 행(env)당 스레드 1개 역방향 루프로, 16바이트 벡터 로드·저장 + 언롤 |
| hoist-invariant-precompute | kernel-structure | 고정된 광학 상태에만 의존하는 값(파장별 굴절률 등)을 평가 epoch 동안 메모, 상수 파장 배열은 한 원소만 평가 후 브로드캐스트 |
| host-type-erasure-device-static-dispatch | kernel-structure | 디스패처 기반 클래스는 호스트 가상 함수로 타입 소거하고, 장치 커널 안에서는 구체 타입으로 정적 호출해 GPU 가상 호출 제거 |
| interaction-list-freeze | kernel-structure | 상호작용 목록을 매 반복 다시 만들지 않고 지정 반복 이후 고정 |
| moe-token-align-sort | kernel-structure | MoE 토큰을 전문가별로 히스토그램·워프 스캔으로 정렬하고 블록 크기로 패딩(단일 CTA, 랭크는 레지스터 보관) |
| multirate-sensor-update | kernel-structure | 물리 적분 주기와 추정 필터 갱신 주기를 누산기로 분리 |
| persistent-megakernel-taskgraph | kernel-structure | SM 당 지속 블록 1개(__launch_bounds__(WORKER_NUM_THREADS,1)) |
| persistent-reduction | kernel-structure | 짧은 축소는 한 블록이 축소 축 전체를 레지스터에 올려 루프 없이 한 번에(다중 변형 런타임 선택) |
| persistent-tile-scheduler | kernel-structure | SM 수만큼만 프로그램을 띄우고 타일을 NUM_SMS 간격으로 도는 영속 matmul + GROUP_M 스위즐 |
| reuse-diagnostic-as-rk-stage | kernel-structure | 스텝 진단 출력 계산 시 반환된 미분값을 RK4 첫 스테이지(k1)로 재사용해 RHS 중복 평가 제거 |
| scan-unroll | kernel-structure | lax.scan unroll 인자로 루프 본문 펼치기 |
| split-k-stream-k | kernel-structure | K 축 분할(split-K/sliced-K)과 Stream-K(타일 경계 무시하고 K 반복을 SM 에 균등 배분 후 fixup 리덕션) |
| split-reduction-two-stage | kernel-structure | 기울기 열 합을 GROUP_SIZE_M 개 부분 버퍼에 잠금(atomic_cas)으로 누적 후 2단계 커널로 최종 합 |
| static-array-gpu-kernel-solve | kernel-structure | StaticArrays·ImmutableNonlinearProblem 기반 SimpleNonlinearSolve를 KernelAbstractions.@kern… |
| thread-block-cluster-launch | kernel-structure | 배치가 작아 SM 이 놀면 한 행을 클러스터(16 CTA)로 나눠 각자 top-k 후 CTA0 이 DSMEM 으로 모아 최종 선택 |
| thread-coarsening | kernel-structure | 스레드 하나가 여러 원소를 먼저 누적한 뒤 트리 축약(스레드 거칠게 하기) |
| thread-local-reduction | kernel-structure | 오프로드 안의 전역 원자 리덕션(add/max/min)을 스레드 로컬 버퍼 누적 후 스레드당 원자 1번으로 자동 변환 |
| tree-level-parallel-sweep | kernel-structure | 운동학 트리를 레벨별로 훑어 env당 레인 8개가 한 레벨의 링크를 병렬 처리 |
| warp-role-specialization | kernel-structure | 블록 안 워프를 알림(notify)·전송(dispatch) 역할로 나눠 메타데이터 교환과 본 데이터 전송을 동시에 |
| warp-shuffle-reduce-then-atomic | kernel-structure | 워프가 꽉 찼으면 shfl_down 5단계 리덕션 후 레인 0만 원자 연산, 아니면 그냥 원자 |
| weight-only-gemv-interleaved | kernel-structure | W4A16 GEMV — 출력 4행을 인터리브 저장해 스레드가 float4(int4 32개)로 읽고 레지스터에서 역양자화 |
| hierarchical-kv-offload | kv-cache | GPU KV 를 호스트 메모리·외부 저장소로 계층 확장(HiCache), 다시 쓰일 때 비동기 적재 |
| kv-cache-architecture-reduction | kv-cache | MQA(GQA 대비 KV 8배↓) + 지역/전역 어텐션 교차 + 이웃 2-3층 KV 공유 → KV 캐시 20배 이상↓ |
| kv-cache-lowbit-quant | kv-cache | KV4 — SmoothAttention(키의 채널 이상치를 쿼리 쪽으로 옮기는 스케일)으로 4비트 KV 오차 완화 |
| lowrank-key-offload-value-sparse-kv | kv-cache | 키 캐시 저랭크 압축 + 값 캐시 CPU offload + 스텝별 희소 KV 선택·즉석 복원 |
| mla-latent-kv-compression | kv-cache | K/V 를 저랭크 잠재 벡터로 압축해 캐시하고 RoPE 는 분리된 작은 차원으로(Multi-head Latent Attention) |
| mla-weight-absorption | kv-cache | MLA 추론에서 wkv_b 를 쿼리 쪽(q_nope)과 출력 쪽에 흡수해 KV 캐시는 압축 잠재 |
| paged-kv-cache | kv-cache | 페이지 테이블(indptr·indices·last_page_len)로 비연속 KV 페이지를 직접 읽는 어텐션 |
| prefix-cache-block-hash | kv-cache | 블록 내용+부모 블록 해시 체인으로 접두사 KV 재사용, 참조 수 0 블록은 LRU 퇴출 후보 |
| prefix-cache-reset-on-weight-sync | kv-cache | 가중치 동기화 때 생성 엔진 접두사 캐시를 비우고 전송과 겹쳐 대기 |
| radix-tree-prefix-cache | kv-cache | 토큰 열을 기수 트리 키로 KV 페이지를 공유, 노드 분할·lock_ref·정책별 퇴출(LRU/LFU/FIFO) |
| selective-recompute-kv-blend | kv-cache | 접두사가 아닌 위치에서 가져온 KV 를 이어 붙이고 교차 어텐션 오차가 큰 일부 토큰만 재계산(CacheBlend) |
| shared-prefix-kv-store | kv-cache | 롤아웃 접두사 KV 블록을 외부 공유 저장소로 내려 요청·복제본 간 중복 제거, 가중치 갱신마다 초기화 |
| static-kv-cache-inplace-update | kv-cache | 최대 길이로 미리 잡은 KV 캐시를 dynamic_update_slice로 위치만 덮어써 형상 고정(재할당·concat 없음), K 시퀀스 축 위치 선택 |
| swa-bounded-replay | kv-cache | SWA KV 캐시가 없을 때 마지막 128 토큰만 재계산하고 창을 재생 구간 안으로 자른 근사 SWA 캐시 — 재계산 비용을 문맥 길이와 무관한 상수로 |
| async-dispatch-no-sync | launch-sync | 배치를 num_substeps 로 나눠 다음 forward_backward 를 앞 결과 기다리기 전에 큐에 넣어 원격 GPU 파이프라인을 꽉 채움 |
| async-stream-partitioning | launch-sync | 그래프를 장치 실행 구간(partition)으로 묶고 서로 독립인 구간을 동시 실행(타임라인 펜스로만 동기화)하도록 스트림 스케줄 |
| auto-stream-assignment | launch-sync | 연산자 그래프를 위상 정렬해 GPU 기여 노드에만 스트림을 배정하고 생산자 스트림을 재사용(동기화 최소화) |
| batched-apply-fetch-once | launch-sync | 모든 물체·관절 상태를 스텝당 한 번 gpu_apply_* 묶음, 한 번 gpu_fetch_* 묶음으로 동기화하고 순서 위반은 assert |
| batched-host-scalar-reads | launch-sync | CUDA 텐서의 bool()·isinf 검사값들을 추적 시작 시 한 번의 D2H 복사로 모아 두고 검사는 사본을 읽음 |
| cuda-graph-node-param-patch | launch-sync | 녹화한 그래프의 커널 노드 인자 중 바뀐 포인터만 비교해 노드 파라미터를 갱신하고 재생(재캡처 없음) |
| cuda-graph-scope-selection | launch-sync | 전체 반복(fwd+bwd) 그래프와 층별(TE attn·mlp·moe_router) 범위 그래프 중 선택 |
| device-loop-krylov | launch-sync | 오른쪽 전처리 GMRES 의 Arnoldi 를 lax.fori_loop, 재시작을 lax.while_loop 로 — 호스트 왕복 없음 |
| epoch-flag-double-buffer | launch-sync | 호출마다 깃발 값을 1 씩 올리고(세대) 스크래치를 flag%N 으로 번갈아 써 버퍼 초기화·정리 단계 제거 |
| fast-collective-init-redis | launch-sync | NCCL 통신 그룹 초기화를 TCPStore→Redis, 그룹 생성 순서 변경으로 장벽 O(n²)→O(n) |
| flag-in-data-protocol | launch-sync | 데이터와 깃발을 같은 원자 저장 단위에 넣어 펜스 없이 수신 확인(LL·LL128) |
| generated-arg-marshalling | launch-sync | 커널 인자 설정·enqueue 파이썬 코드를 시그니처별로 생성해 영속 캐시(인자당 해석 오버헤드 제거) |
| group-aggregated-collectives | launch-sync | 여러 집합 통신을 ncclGroupStart/End 로 묶어 한 번에 실행(호출 오버헤드 상각) |
| hybrid-sleep-spin-timer | launch-sync | 주기 실행기에서 큰 대기는 sleep, 마지막 1 ms는 yield 스핀으로 정밀 주기 유지 |
| lazy-graph-eval-batching | launch-sync | 지연 평가로 그래프를 모은 뒤 eval — 너무 잦은 eval(고정 오버헤드)과 너무 큰 그래프 사이 균형 |
| multi-tensor-apply | launch-sync | 여러 텐서 주소·크기를 커널 인자 구조체에 담아(깊이별 최대 110/64/48/36/30개) 하나의 런치로 옵티마이저를 모든 텐서에 적용 |
| padded-shape-bucket-cudagraph | launch-sync | 배치 크기 간격별로 CUDA Graph 를 캡처(패딩 시퀀스로 채움), 샘플링·검증도 그래프 안에 넣고 고정 핀 호스트 버퍼로 입출력 |
| programmatic-dependent-launch | launch-sync | PDL(griddepcontrol / cudaGridDependencySynchronize)로 앞 커널 꼬리와 다음 커널 프롤로그를 겹침 |
| response-cache-bitvector | launch-sync | 매 스텝 반복되는 텐서 협상 결과를 캐시하고 랭크 간에는 캐시 비트만 비트 AND 로 합의 |
| sitl-lockstep | launch-sync | PX4 SITL 과 lockstep(액추에이터 메시지 올 때까지 물리 대기) |
| synthetic-warmup-zero-lr | launch-sync | 측정 전 가짜 배치·lr 0·beta 1로 학습 스텝을 돌려 커널 선택·그래프 캡처·할당을 끝내고 상태 복원 |
| throttled-host-logging | launch-sync | 이력·로그·체크포인트·결과 파일 쓰기를 log_every/output_every/serialise_every 로 띄엄띄엄 |
| whole-sampling-loop-graph | launch-sync | 추론 시 모든 역확산 스텝(난수·문맥 임베딩 포함)을 그래프 하나로 캡처 |
| approximate-jacobian-preconditioner | linear-algebra | 근사(저차) 야코비안 dRdWTPC 로 ASM+ILU(k) 전처리, GMRES |
| approximate-minimum-degree-ordering | linear-algebra | 블록 그래프에 블록 크기 가중 근사 최소 차수(AMD) 소거 순서, 몫 그래프로 fill 을 명시적으로 만들지 않음 |
| batched-block-diagonal-solve | linear-algebra | 독립 소형 계 다수를 블록대각 CSR 로 모아 cuSOLVER 배치 QR(기호 분석 1회 재사용) |
| batched-input-gemm-recurrence | linear-algebra | 선형 재귀 x[k+1]=A x[k]+B u[k] 에서 B·u 전체를 GEMM 한 번으로 먼저 계산 |
| block-tridiag-iterative-refinement | linear-algebra | condensed 블록 삼중대각 해에 잔차 기반 반복 정제 |
| colored-iterative-ilu-level-trsv | linear-algebra | ILU 분해는 의존 그래프 색칠 + 여러 번 스윕(반복 수렴), 삼각 풀이는 레벨 스케줄(1회 정확)로 GPU 병렬화 |
| dense-lu-cusolver | linear-algebra | 조밀 영향행렬 LU 를 cuSOLVER getrf/getrs 로(작업버퍼 1회 할당) |
| fill-reducing-reordering | linear-algebra | 분해 전 AMD/ND/RCM 재번호로 fill-in·대역폭 축소 |
| geometric-multigrid-preconditioner | linear-algebra | 옥트리 기하 멀티그리드(Chebyshev-블록 Jacobi 평활) PCG |
| gp-predictive-precompute | linear-algebra | GP 예측에 필요한 분해(Cholesky 등)를 학습 직후 한 번 precompute 하고 jit 으로 고정, 획득함수 평가 수만 번에 재사용 |
| hessenberg-shifted-solve | linear-algebra | A 를 Hessenberg 로 한 번 분해, 주파수마다 (A-wI)\B 를 Givens 로 O(n²) 풀이 |
| incremental-cholesky-update | linear-algebra | 피벗 하나씩 추가하며 L 과 L^-1 을 블록 rank-1 갱신(실패 시 전체 재계산) |
| jacobi-preconditioner | linear-algebra | 대각 역수(0 은 1 로) Jacobi 전처리 — 조립 경로는 diags, 행렬 없는 경로는 원소곱 |
| jacobian-reuse-heuristic | linear-algebra | 수정 뉴턴(JacobianReuse)으로 잔차 감소율·수명·크기 임계값에 따라 야코비안과 LU 분해를 적응 재사용 |
| lazy-eigendecomposition | linear-algebra | O(n^3) 고유분해를 몇 세대에 한 번만 |
| lu-symbolic-reuse | linear-algebra | 희소 LU의 기호 분석을 재사용(lu! reuse_symbolic=true), 구조가 바뀌면 처음부터 재분해 |
| matrix-free-amg-transfer | linear-algebra | AMG V-cycle 에서 전이 연산자 P/R 을 만들지 않고 응집별 축소/방송(1/sqrt(w)), 거친 A 만 Int32 CSR 로 |
| matrix-free-preconditioned-gmres | linear-algebra | 영향행렬을 만들지 않고 상호작용 목록으로 곱 계산 + 블록(MATCON)/Jacobi 전처리 GMRES, 느슨한 잔차 감소(0.1) |
| multi-rhs-single-factorization | linear-algebra | 호장법의 두 우변을 한 번의 백슬래시로 같이 풀기 |
| nested-order-qr-reuse | linear-algebra | 관측행렬을 QR 한 번 분해, 모든 차수 n 은 R[:n,:n] 앞블록으로 풀기 |
| offline-operator-precompute | linear-algebra | 분해(QR/LU)와 평가 행렬을 초기화 때 미리 계산, 매 스텝은 적용만 |
| partial-eigensolve-subset | linear-algebra | 필요한 모드만 부분 고유해(subset_by_index/value) |
| prior-regularized-reconstruction | linear-algebra | 특이값 사전분포 + 잡음으로 정칙화한 복원 |
| r-only-qr-compression | linear-algebra | 긴 데이터 Hankel 을 R 인자만 계산(mode="r")해 압축 |
| randomized-svd-auto-switch | linear-algebra | 복잡도 추정으로 무작위 SVD 를 자동 선택 |
| randomized-svd-subspace-iteration | linear-algebra | 오버샘플링 + 거듭제곱 반복 q회의 병렬 무작위 SVD로 r개 모드만 계산 |
| register-tiled-cholesky | linear-algebra | 레인 16/32개 레지스터 타일로 블록 left-looking Cholesky, 공유메모리에 하삼각만 압축 저장 |
| schur-complement-parallel-solve | linear-algebra | 프로세서 내부 자유도를 지우고 경계 Schur 보수만 전역으로 푸는 병렬 직접 풀이·다중격자 |
| single-block-lp-solver-in-smem | linear-algebra | 작은 LP(제약 NC, 변수 NV가 컴파일 상수)를 스레드블록 하나의 공유메모리에 올려 아핀 스케일링 내부점법 고정 5회 + cuSolverDx posv·cu… |
| sparsity-pattern-from-mesh | linear-algebra | 메시 이웃 관계로 Jacobian 희소 패턴을 직접 만들어 jac_prototype 으로 전달 |
| symbolic-numeric-split | linear-algebra | 희소 곱·분해의 기호 단계(패턴) 1회, 수치 단계만 반복 |
| triplet-then-sparse | linear-algebra | 요소 루프에서 COO 삼중항 배열을 최대 크기로 사전할당 후 sparse() 한 번 |
| warm-started-eigenbasis-power-iteration | linear-algebra | 매 스텝 eigh 대신 이전 고유기저에서 거듭제곱 1회+QR 로 갱신(SOAP) |
| bf16-autocast-inference | low-precision-training | CUDA 에서만 bf16 autocast 추론, CPU 는 명시적 무효 |
| bf16-autocast-no-scaler | low-precision-training | bf16 지원 GPU면 autocast(bf16) — GradScaler 불필요, fp16일 때만 GradScaler. TF32 matmul/cudnn 허용 |
| bf16-matmul | low-precision-training | A100 이후 GPU 에서 Dense 층 bfloat16 |
| fp32-lora-grad-bf16-gemm | low-precision-training | LoRA 파라미터·기울기만 FP32, GEMM 입력은 BF16 이고 출력만 FP32(전체 FP32 활성 복사 없음) |
| fp32-master-weights | low-precision-training | FP32GradientAccumulator — FP32 가중치 사본과 FP32 기울기를 하나의 큰 평탄 버퍼 view로 두고 |
| fp8-activation-cache-bf16-moments | low-precision-training | FP8 학습에서 역전파용 활성은 FP8(어텐션 뒤 Linear 입력은 E5M6 |
| fp8-delayed-scaling | low-precision-training | 텐서별 amax 이력(기본 1024)을 굴려 max/most_recent 로 다음 스텝 스케일 결정 |
| fp8-dynamic-scaling-granularity | low-precision-training | FP8 학습 동적 스케일 입도 레시피 — 텐서별(cuBLAS) |
| fp8-fine-grained-block-scaling | low-precision-training | MoE grouped GEMM 을 FP8 로 — 가중치는 128×128 블록 스케일 |
| fp8-promote-accumulate-fp32 | low-precision-training | FP8 PV MMA 의 부정확 누산기(Ada/Hopper)를 짧게 쓰고 FP32 레지스터로 옮기는 2단 누산 |
| fp8-rollout-bf16-train | low-precision-training | 학습은 BF16, 롤아웃은 매 정책 갱신 때 블록 FP8 양자화한 가중치로 |
| grad-scaler-skip-detect-no-sync | low-precision-training | GradScaler 스케일 감소로 건너뛴 스텝 감지(첫 스텝 전 get_scale 은 동기화 없음) |
| int8-matmul-training-aqt | low-precision-training | 양자화 einsum: 피연산자 int8 로 lax.dot_general(preferred_element_type=int32) |
| intranode-ep-fp8-finegrained-recompute | low-precision-training | 노드 내 전문가 병렬 + 메모리 효율 PP 스케줄 + FP8 혼합정밀 + 세밀한 재계산 조합 |
| low-precision-then-heal | low-precision-training | NVFP4로 대부분 학습하고 막판(HEALING_ITER) FP8/MXFP8로 바꿔 품질 회복 |
| low-precision-training | low-precision-training | StaticCapture 가 autocast(fp16/bf16)+GradScaler 를 그래프 안에 포함, 모델 meta 로 AMP 지원 여부 판정 |
| mxfp8-block-scaled-training | low-precision-training | 블록 스케일 양자화 — MXFP8 은 32개마다 E8M0 스케일, NVFP4 는 16개마다 E4M3 스케일 + FP32 전역 스케일 |
| nvfp4-pretraining-recipe | low-precision-training | NVFP4 사전학습 — 16원소 블록 E4M3 스케일+FP32 텐서 스케일 |
| nvfp4-two-level-block-scaling | low-precision-training | NVFP4 — 16원소 블록 E4M3 스케일 + 텐서 FP32 전역 스케일 2단, 가중치는 16x16 2D 블록 스케일(전치해도 같은 스케일) |
| same-autocast-rollout-update | low-precision-training | 롤아웃 추론과 업데이트에 같은 autocast 를 써 PPO 비율 잡음 방지, 기본은 TF32 |
| stochastic-rounding | low-precision-training | FP32 로 계산한 갱신 결과를 BF16 가중치에 쓸 때 하위 16비트를 균등 난수와 비교해 확률적 반올림(FP32 마스터 가중치 생략) |
| value-hash-stochastic-rounding | low-precision-training | 확률적 반올림 난수를 상태 RNG 대신 값 4개의 비트+위치를 곱·xorshift 해시해 생성 — 결정적이고 상태 없음 |
| z-loss-logit-regularization | low-precision-training | logsumexp² 항(z-loss, 1e-4)으로 출력 로짓 크기 억제 |
| achievable-peak-measurement | measurement | 이론 피크 대신 실측 달성 가능 행렬곱 TFLOPS(MAMF)·지속 TFLOPS(MSMF)를 MFU의 분모로 |
| adaptive-iteration-count | measurement | 직전 실행 시간으로 min_time×1.4를 채울 반복 수를 예측, 짧으면 10배씩 키움 |
| allocated-device-seconds-incl-idle | measurement | 장치-초는 측정 구간 안 실제 할당 장치 시간을 합산(유휴 할당 포함), 피크×시간 아님, 동시성·유휴 구간·재시도 설명 |
| background-telemetry-sampler | measurement | 측정 루프와 별도 스레드에서 전력·클록을 20ms마다 샘플해 각 반복을 클록에 귀속(반복별 동기화 없이) |
| blocking-kernel-launch-queue | measurement | 매핑된 호스트 플래그를 도는 1스레드 블로킹 커널로 스트림을 막고 측정 대상 런치를 쌓은 뒤 해제 |
| bootstrap-change-detection | measurement | 이전 기준과의 차이를 부트스트랩 t-검정(p<0.05)과 상대 변화 신뢰구간이 잡음 문턱(±1%) 밖인지로 판정 |
| bus-bandwidth-metric | measurement | 집합 통신 시간을 연산별 계수 2(n-1)/n 등으로 보정한 버스 대역폭으로 보고해 하드웨어 상한과 직접 비교 |
| commit-pinned-bench-options | measurement | 커밋 타임스탬프별로 옵션을 바꿔 과거 릴리스와 같은 장면을 재현하는 벤치 |
| complete-case-throughput-protocol | measurement | 헤드라인 = 완전 케이스 수 / 캠페인 벽시계, 타이머는 전처리·H2D 전에 시작해 정규화·특징·모든 청크·역변환·결과 호스트 반환·동기화까지 포함 |
| counter-multiplex-vs-rerun | measurement | 카운터가 모자라면 그룹을 쪼개 다중화(오차 감수)하거나, 재현 가능한 작업이면 다중화 없이 여러 번 재실행 |
| crossing-cost-split | measurement | bench 가 함수별로 원본 ns, 이식본 단독(port_ns) |
| differential-flamegraph | measurement | 전후 두 접힌 스택을 합쳐 증감을 색으로 보이는 차분 플레임 그래프(총 샘플 정규화) |
| dof-normalized-perf-index | measurement | 자유도·RHS 호출 수로 정규화한 성능 지표(time/DOF/RHS, PID) |
| exact-count-budget-guard | measurement | 잡음 많은 시간 대신 결정적 카운트(할당 수 등) 예산을 회귀 판정 기준으로 |
| frozen-holdout-sizes | measurement | 튜닝 전에 보류 문제 크기 6개를 고정하고, 튜닝이 끝난 뒤에만 측정해 과적합 여부를 확인 |
| goodput-badput-accounting | measurement | 총 시간 중 생산적 학습 비율(goodput)과 초기화·데이터·체크포인트·중단 손실(badput) 분해, 이상 스텝 시간 편차 기록 |
| gpu-context-warmup | measurement | 랭크별 GPU 선택(rank % gpu_per_node) + 작은 matmul·QR·SVD로 CUDA 컨텍스트 예열 |
| gpu-cpu-clock-regression | measurement | GPU 타임스탬프를 CPU 시계로 바꿀 때 증분 선형 회귀(Deming) 보정 |
| gpu-partition-mode-sweep | measurement | GPU 파티션 모드(SPX/CPX, NPS)별 처리량 실측 후 단일/다중 GPU 다르게 선택 |
| harness-overhead-calibration | measurement | 빈 명령을 50회 실행해 셸 생성 시간을 재고 모든 측정에서 뺌 |
| hot-batch-size-prediction | measurement | 핫 측정은 목표 시간에 맞게 배치 반복 수를 예측·증가시켜 타이머 해상도 문제 제거 |
| instruction-count-ci-benchmark | measurement | CI 벤치를 시간 대신 CPU 명령어 수(CodSpeed 시뮬레이션 |
| interleaved-ab-measurement | measurement | 기준선 저장 없이 두 git ref 를 같은 기계에서 교대 실행(새 인터프리터 |
| jittered-sampling-interval | measurement | 샘플 간격을 지수 분포로 흔들어 주기적 작업과의 에일리어싱 방지, 목표 시각 누적으로 드리프트 보정 |
| l2-flush-before-timing | measurement | 후보 커널 측정 전 장치 캐시를 무효화(invalidate_caches)해 L2 에 데이터가 남아 생기는 낙관적 측정 방지 |
| linear-sampling-slope-estimate | measurement | 샘플마다 반복 수를 d,2d,..,nd로 늘려 시간-반복수 직선 기울기로 1회 비용 추정(상수 오버헤드 제거) |
| live-scoped-perf-graph | measurement | 범위 타이머 그래프 + 오래 걸리는 구간(5 s 넘음)을 실행 중 바로 출력 |
| machine-noise-control | measurement | 터보 끄기·SMT 끄기·isolcpus·C-state·GPU 응용 클록 고정을 점검/설정하고 스로틀 사유를 기록 |
| malloc-counting-benchmark | measurement | google-benchmark MemoryManager 를 glibc mallinfo2 로 구현해 벤치마다 할당 횟수·바이트 보고 |
| measured-tuning-constants | measurement | 작업 분할 상수를 실측으로 정하고 근거(기계·모델·차이%)를 문서에 남김 |
| memory-access-count-scoring | measurement | 시뮬레이터로 스레드당 전역·공유 메모리 읽기/쓰기 횟수를 세어 상한과 비교 |
| mesh-independence-sweep | measurement | coarse→medium→fine 자동 재실행, 인접 Cd 차이 2% 이내면 더 거친 격자를 신뢰 |
| mfu-accounting | measurement | estimate_mfu — PaLM 식 6N + 12LHQT FLOPs/토큰, A100 bf16 312 TFLOPS 대비 |
| microbench-calibrated-machine-model | measurement | ibench/asmbench 마이크로벤치 실측으로 명령어 처리량·지연 DB를 채우고 PMEvo 결과 가져오기 |
| model-size-ladder | measurement | 크기 8단계 모델로 정확도-속도 절충 선택 |
| n-trial-mean-accuracy-benchmark | measurement | 목표 정확도는 n=200 실행 평균으로 주장, 코드 전체를 로그와 함께 저장 |
| negative-result-ledger | measurement | 실패 원장(기각 이유 + 재개 조건) 유지 |
| noise-convergence-stopping | measurement | 상대 표준편차 0.5% 또는 잡음 안정화(창 64)·엔트로피 기울기 수렴 시 샘플링 종료 |
| noise-source-warnings | measurement | CPU 주파수 거버너·ASLR·SMT 상태를 검사해 잡음 경고, ASLR 끄고 재실행 보조 |
| opt-merge-requires-benchmark | measurement | 최적화 커널은 측정 가능한 벤치 개선을 문서로 보여야 병합, 참조 커널은 일부러 단순 유지 |
| optimization-barrier-asm | measurement | 빈 인라인 asm에 값을 입력/입출력 피연산자로 걸어 컴파일러의 결과 제거·상수 전파를 막음 |
| pacing-lag-report | measurement | 실시간 페이싱 루프가 매 스텝 목표 대비 지연을 기록하고 지켰는지(honoured) 보고·사이드카에 기록 |
| per-call-speed-enable-guard | measurement | verify 가 호출당 시간을 재고 Rust 가 느리면 enable 거부(--force 만 우회) |
| performance-profile-aggregate | measurement | 워크로드별 목표 도달 시간을 최고 제출 대비 비율 τ 로 정규화해 누적분포 ρ(τ) 면적으로 순위 |
| pin-gain-with-test | measurement | 성능 개선은 전후 수치로 증명하고 고정 가능한 수치(상한·인코딩 횟수·캡)는 코드 옆 테스트로 박기 |
| pin-threads-same-core-type | measurement | 병렬 벤치는 같은 코어 종류(P/E)에, 코어당 스레드 1개로 고정 |
| profiler-warmup-active-window | measurement | 워밍업 구간(시간·이터) 뒤 짧은 활성 창만 기록, 시작 이터 반올림으로 랭크 정렬 |
| randomized-env-offset | measurement | 실행마다 0~4096바이트 무작위 환경변수를 넣어 스택 정렬·메모리 배치 편향을 평균화 |
| record-replay-telemetry | measurement | 텔레메트리 기록·재생·비교(diff/compare/report) |
| repetition-aggregate-stats | measurement | 반복 실행(repetitions)의 평균·중앙값·표준편차·변동계수를 집계하고 집계값만 보고 옵션 |
| robust-outlier-warning | measurement | 수정 Z점수(1.4826·MAD 기준 10배) 이상치와 첫 실행이 유난히 느린 경우를 감지해 워밍업·캐시 준비를 권고 |
| scheduling-only-autotune | measurement | 품질 무관 스케줄링 손잡이만 결정론적 재생으로 자동 튜닝 |
| scoped-timing-profile-first | measurement | 시간 범위를 시작(임포트·빌드·컴파일)·워밍 스텝·그래프 리플레이·렌더·전송·메모리로 나누고 |
| setup-warmup-outside-timer | measurement | 체크포인트 로드·런타임 초기화·컴파일·워밍업은 측정 밖 |
| significance-tested-perf-compare | measurement | 성능 비교에서 두 표본 평균 차를 z 검정(95%, 1.645)으로 유의성 판정, 실행 전 gc.collect 2회, git sha·diff·플랫폼 기록 |
| soak-memory-cap-test | measurement | 장시간 소크 실행에서 10초마다 RSS·스레드·FD를 CSV 기록, 상한 초과 시 종료코드 2 |
| speedup-benchmark-script | measurement | 시뮬시간/벽시계 배속·스텝시간·처리량을 반복 평균±표준편차로 출력 |
| staticcheck-model-vs-measurement | measurement | 같은 커널을 모델 예측과 실측 벤치(likwid perfctr)로 함께 돌려 모델 오차 확인 |
| structured-run-event-log | measurement | INIT_START·RUN_START·EVAL_ACCURACY·RUN_STOP을 samples_count와 함께 표준 키로 기록 |
| sustained-bandwidth-ceiling | measurement | 캐시 4배 이상 배열·첫 반복 제외·최선 시간으로 지속 메모리 대역폭 천장을 정의(바이트는 커널별 2·2·3·3 배열) |
| sync-wallclock-latency | measurement | 매 반복 앞뒤 cuda.synchronize + time_ns로 지연 측정, 워밍업 라운드 제외 |
| system-state-pinning-for-bench | measurement | 실행마다 페이지 캐시 비우기·GPU 클록 고정·토폴로지 기록 후 NEXP회 반복 |
| tail-latency-budget-report | measurement | 제어 주기 예산 대비 평균·중앙·p95·최대 풀이 시간과 비정상 상태 수를 함께 보고 |
| thread-count-scaling-sweep | measurement | 성능 테스트가 스레드 1..가상 코어 수 전부를 자동으로 돌려 steps/s 를 CSV 로 — 확장성 곡선 |
| throttle-aware-sample-discard | measurement | SM 클록이 기본 클록 대비 임계 아래면 샘플 버리고 회복 대기(지수 증가) |
| time-to-target-untimed-eval | measurement | 목표 도달 시간 측정 — 스텝마다 cuda.synchronize 후 시각(DDP 는 랭크 간 시각 동기) |
| tsc-timestamp-calibrated | measurement | 불변 TSC(rdtsc/cntvct)를 직접 읽고 시작 시 벽시계로 배율·최소 해상도 보정 |
| tukey-outlier-classification | measurement | 사분위 울타리(1.5·3 IQR)로 이상치를 경미/심각으로 분류해 보고 |
| zero-cost-opt-in-timing-wrapper | measurement | 함수 계측 래퍼가 환경변수(QUARTO_REPORT_PERFORMANCE_METRICS) 없으면 원래 함수를 그대로 반환 |
| aa-inplace-streaming | memory-layout | 격자 볼츠만 AA 패턴 — 버퍼 하나로 충돌과 스트리밍을 제자리에서 |
| ad-preparation-reuse | memory-layout | DifferentiationInterface prepare_* 로 AD 준비물·작업 버퍼 1회 생성 후 재사용 |
| aosoa-batch32 | memory-layout | 제약 32개를 한 배치 구조체에 [32] 배열로 넣고 128/256바이트 정렬 — 레인 i가 원소 i |
| arena-allocator-no-malloc-hotpath | memory-layout | 단일 arena를 head(비영구)·temporary(범위)·tail(영구) 세 구역으로 — 런타임 malloc 없음 |
| atomic-ring-slot-reservation | memory-layout | 공유 링 버퍼 슬롯을 atomicAdd 한 번으로 연속 예약, 마지막 슬롯 가용만 확인 |
| batch-state-rows-memory-by-threads | memory-layout | mjBatch — 시뮬 상태는 nsim×nstate 행 표, mjData 는 스레드당(메모리∝스레드), 결과는 스레드 수와 무관하게 직렬 루프와 비트 동일 |
| batched-preallocated-search-tree | memory-layout | 노드 수 = num_simulations+1 로 트리 배열 사전 할당, UNVISITED 인덱스 마스크, batch_update 로 배치별 노드 쓰기 |
| binned-memory-pool | memory-layout | 크기를 지수+상위 비트(가수) 빈으로 나눠 해제 블록을 재사용하는 장치 메모리 풀 |
| blocked-to-striped-exchange | memory-layout | BlockLoad/BlockExchange — 전역은 스트라이프(coalesced)로 읽고 smem 전치로 스레드당 연속 항목(blocked) 배치 변환 |
| buffer-cache-page-aligned | memory-layout | 페이지 단위 정렬 + 크기별 버퍼 캐시 재사용, 메모리 압박 시 캐시 회수, 작은 버퍼는 힙에서 |
| cache-hint-loads | memory-layout | Stream(__builtin_nontemporal_store) + FlushStream(sfence) 로 다시 읽지 않을 출력의 캐시 오염 방지 |
| cache-rho-at-insertion | memory-layout | rho=1/s·y 를 쌍 삽입 시 한 번 계산해 순환 버퍼에 저장 |
| channels-last-cudnn-benchmark | memory-layout | channels_last 메모리 형식 + cudnn.benchmark (환경변수로 켜는 실험 토글) |
| chunked-assembly | memory-layout | 메모리 상한을 두고 셀을 묶음 단위로 조립 |
| chunked-broadcast-geometry-queries | memory-layout | 점×면 브로드캐스트 계산을 메모리 상한(약 5e5 원소) 크기 덩어리로 나눠 처리 |
| coalesced-thread-mapping | memory-layout | 스레드→원소 매핑을 바꿔 워프 연속 주소 접근(병합) 만들기 |
| coarse-re-grid-polar-interp | memory-layout | 고정된 거친 Re 격자(10k~3.2M)의 사전 계산/디스크 캐시된 T1 폴라 사이를 보간해 임의 Re 폴라를 고속 생성 |
| compact-solver-body-array | memory-layout | 깨어 있는 동적·키네마틱 물체만 연속 SolverBody 배열로(정적·수면은 더미) |
| compile-time-fixed-eigen-newton | memory-layout | 컴파일 타임 차원 N을 템플릿으로 고정한 스택 상주 Eigen 고정 크기 뉴턴 루프(제로 힙 할당) |
| coop-lanes-obs-write | memory-layout | 시뮬은 lane 0 이 하고 관측 쓰기는 env 당 8 lane 이 나눠 coalesced 기록 |
| copy-elision-call-inputs | memory-layout | CALL 입력을 조립만 하는 복사 노드를 생략하고 원래 인자 포인터+오프셋을 바로 넘김(코드 생성) |
| count-scan-write-two-pass | memory-layout | 이웃 수 세기 커널 → exclusive_scan 으로 오프셋 → 같은 탐색을 다시 돌며 ID 기록(원자 연산 없는 가변 길이 출력) |
| csr-row-kernels | memory-layout | 희소행렬 CSC→CSR 전환 + 행(셀) 기준 커널 |
| data-tiling-packed-layout | memory-layout | matmul 피연산자를 M0×K0 / N0×K0 타일 연속 배치(pack)로 바꿔(mmt4d) 마이크로커널이 순차 vld1q 만 하도록 |
| device-resident-static-geometry | memory-layout | 정적 장애물 기하를 한 번 텐서화해 장치에 상주, 매 스텝 충돌 검사를 장치에서 |
| dict-api-over-array | memory-layout | dict 처럼 키로 접근하지만 numpy 배열이 원본인 상태 컨테이너 — 잡음·갱신은 .matrix 로 벡터 연산 |
| direct-collate-into-output | memory-layout | collate 결과를 공유메모리 아레나에 미리 잡은 버퍼로 torch.stack/cat(out=) 직접 기록(중간 배치 복사 제거) |
| enum-execution-cursor | memory-layout | 실행 커서 필드를 참조형 Symbol 대신 값형 Enum/Int로 두어 원자 저장 장벽을 없애고 LLVM 저장 병합 유도 |
| event-gated-workspace-pool | memory-layout | 장치·dtype 별 작업공간 버퍼 풀 — 반납 시 CUDA 이벤트 기록 |
| expand-field-domain-randomization | memory-layout | mjb_expand 로 필요한 모델 필드만 시뮬별 배열로 확장(나머지 공유), mjb_setConst 로 파생 상수 갱신 |
| fixed-capacity-ring-buffer-nearest | memory-layout | 고정 용량 링버퍼 + 단조 타임스탬프 이분 탐색(할당 없음), toArray 는 dirty 플래그 캐시 |
| flat-comm-buffer-views | memory-layout | 랭크별 블록을 64B 정렬된 단일 평탄 버퍼의 view 로 잡아 all_gather_into_tensor 한 번 |
| flat-state-eigen-map | memory-layout | 제어기 내부 상태(필터·적응 이득 행렬)를 하나의 평탄 벡터로 두고 Eigen::Map 으로 행렬처럼 참조해 odeint 에 한 번에 넘김 |
| flatten-params-single-vector | memory-layout | flatten — 모든 파라미터를 한 벡터로 이어 내부 변환을 큰 단일 배열에 적용(작은 텐서 다수의 커널 호출 감소) |
| float4-pack-spare-lane | memory-layout | vec3 를 float4 로 저장하고 남는 w 칸에 스칼라(최소 충격량·응답 등)를 넣어 16바이트 벡터 로드 1번으로 |
| frequent-directions-sketch | memory-layout | 기울기를 스트리밍으로 받아 frequent directions 스케치(메모리 dim 열) |
| geometric-result-buffer-growth | memory-layout | 결과 버퍼를 남은 시간 비율로 추정해 덩어리로 늘림 |
| gpu-memory-presizing | memory-layout | PhysX GPU 메모리 설정(접촉·쌍 버퍼 용량)을 과제별 sim_config 로 미리 지정 |
| grow-only-buffer-reuse | memory-layout | 핀·GPU 버퍼는 모자랄 때만 키우고 줄이지 않음(재할당·장치 동기화 제거), 호스트 버퍼만 축소 임계값 |
| heat-based-tiered-residency | memory-layout | 측정한 사용 빈도로 가중치를 VRAM/RAM/디스크 계층에 배치(LRU+고정 핫셋) |
| hierarchical-state-views | memory-layout | 하위 모델이 부모 평탄 상태 벡터의 뷰를 공유 |
| immediate-mesh-batching | memory-layout | 문자열 전체 글리프를 한 메시로 모아 1회 그리기 |
| indirection-buffer-conv | memory-layout | 합성곱을 im2col 복사 없이 '입력 픽셀 포인터 배열' 로 GEMM(igemm) 에 공급, 패딩 위치는 zero 버퍼 포인터 |
| inplace-addmm-no-temp | memory-layout | 블록 오차 전파 W -= E·H 를 torch.addmm(out=W, alpha=-1) 로 — 곱 결과 임시 버퍼(쓰기+읽기) 제거, 행 타일링도 불필요 |
| inplace-rhs-remake | memory-layout | 제자리(in-place) f(du,u,p) 형식 + remake 로 문제 재생성 시 할당 최소화 |
| isbits-immutable-outputs | memory-layout | 출력은 스택 할당 isbits 불변 구조체로 |
| iterative-butterfly-twiddle-rom | memory-layout | 단일 나비 반복 FFT + 1/4파 트위들 ROM + 2의 거듭제곱 보폭을 시프트로 |
| jax-ring-replay-buffer | memory-layout | 고정 크기 pytree 링 버퍼(.at[idx % size].set) + 장치 내 균등 샘플링 |
| kv-cache-16b-interleaved-layout | memory-layout | K 캐시를 [B,H,Dh/x,L,x](x=16바이트 원소 수)로 두어 스레드마다 16B 벡터 적재 |
| l1-no-allocate-epilogue | memory-layout | 에필로그 출력 저장에 .L1::no_allocate 캐시 힌트(재사용 없는 쓰기로 L1 오염 방지) |
| l1-no-allocate-streaming-load | memory-layout | 한 번만 읽는 원격·스트리밍 데이터는 ld.global.nc.L1::no_allocate 로 L1 오염 없이 적재 |
| l2-evict-first-streaming-loads | memory-layout | 한 번만 읽는 가중치는 L2 evict_first 캐시 힌트로 읽어 재사용 데이터(활성·출력) 자리를 지킴 |
| layout-transpose-elimination | memory-layout | 서로 역인 permute/transpose 쌍 우회 제거, permute를 원소별 층 입력 쪽으로 이동해 상쇄 기회 확대 |
| lazy-chunked-field-cache | memory-layout | 3D 장을 청크 단위로 처음 조회될 때만 계산·캐시(비트셋) |
| lazy-representation-cache | memory-layout | 여러 표현(쿼터니언·오일러·회전행렬, int/float)을 상태 비트로 관리해 요청 시에만 변환 |
| licm-global-loads | memory-layout | 루프 불변 전역 변수 로드를 루프 밖 지역 변수로 끌어올리고 끝에 한 번 저장 |
| linear-in-features-model-matrix | memory-layout | 모터 ODE 를 파라미터 변경 시 한 번 만든 상수 행렬과 특징 벡터(ω, i, u, ω·i)의 곱 하나로 평가 |
| list-append-then-stack-rollout | memory-layout | 롤아웃 출력 누적을 텐서 cat(O(T^2) 복사) 대신 스텝별 리스트 append 후 마지막에 stack 한 번 |
| locality-renumbering | memory-layout | 요소를 Morton 순서 등으로 재번호해 메모리 지역성 확보, 기존보다 margin 이상 좋을 때만 채택 |
| lru-cache-evict-callback | memory-layout | 용량 고정 LRU 캐시, 축출 시 콜백으로 GPU 자원 해제 |
| masked-fixed-shape-state | memory-layout | 가변 개수 객체·도로점을 최대 크기 배열 + valid 마스크로 표현(MaskedArray), 연산은 where 로 |
| matrix-free-operator-reused-scratch | memory-layout | 희소행렬 대신 Cython matvec 을 LinearOperator 로 감싸 메모리 절약, 면 스크래치는 재사용하되 출력은 매번 새로 할당 |
| memory-budgeted-tiling | memory-layout | 장치 메모리 예산에 맞춘 광선 타일 크기 |
| modid-cache-invalidation | memory-layout | 수정 카운터로 캐시 무효화 |
| nccl-aligned-bucket-padding | memory-layout | 파라미터 시작은 64원소 정렬, 버킷 끝은 lcm(DP, 128[, 2^16])로 패딩해 DP 균등 분할과 NCCL 대역폭 확보 |
| neighbor-format-dense-sparse | memory-layout | 이웃 리스트 형식을 Dense([N,max]) / Sparse(쌍 목록) / OrderedSparse(i<j 절반)로 선택 |
| no-copy-result-containers | memory-layout | 결과 컨테이너에 _copy=False 로 복사 없이 extend |
| nogc-hot-path | memory-layout | 핫 경로를 @nogc pure 로 표시해 GC 할당 금지 강제 |
| npu-friendly-tensor-layout | memory-layout | 가속기 선호 배치로 변환 — (B,S,C)를 (B,C,1,S)로, Linear를 1x1 Conv2d로 |
| numba-jitclass-scalar-unpack | memory-layout | Numba @jitclass 상태·파라미터 구조체와 스칼라 공력 미계수 전개 및 역관성 텐서 사전 계산 |
| object-memory-pool | memory-layout | 고정 크기 요소 메모리 풀 |
| objective-memo-cache | memory-layout | 결정변수가 바뀔 때만 목적·제약의 값+기울기(+헤시안)를 한 번에 계산 |
| offline-memory-plan | memory-layout | 컴파일 시 정적 블록 메모리 계획(StaticPlanBlockMemory)·전역 버퍼 할당 끌어올리기·마지막 사용 후 해제 |
| offline-weight-repack | memory-layout | RHS(가중치) 를 nr×kr 블록 + 열 합(sum)·스케일·바이어스를 붙인 형식으로 한 번 패킹(rhs 패킹 커널) |
| owned-alias-inplace-lu-refactor | memory-layout | 초기 1회 복사한 소유 버퍼에 alias_A=true를 넘겨 이후 밀집 LU 재분해를 인플레이스(lu!)로 수행하고 O(n^2) 매 반복 할당 제거 |
| pad-strides-to-alignment | memory-layout | M/N/K 가 텐서코어 크기 배수가 아니면 축을 패딩해 텐서코어 적용(TC_OPT=2), BEAM 에 PADTO 32 동작 |
| pad-to-multiple-bound-shapes | memory-layout | 시퀀스 길이를 128 배수로 패딩해 커널·캐시 형상 수 제한 |
| particle-budget-cap | memory-layout | 최대 입자 수 사전 할당 + 정적 입자 매 스텝 제거 |
| per-eltype-cell-store | memory-layout | 이종 신호 포트를 리프 원소 타입별 연속 배열(CellStore)로 평탄화하고 오프셋을 필드에 저장 |
| per-op-buffer-presizing | memory-layout | 메모리 통계(enable_memory_stats)로 연산자별 최대 출력 크기를 재고 bytes_per_sample_hint 로 사전 크기 지정 |
| per-thread-scratch-buffers | memory-layout | 스레드별 작업 버퍼 사전 할당(maxthreadid 개) |
| pinned-reduction-buffer-reuse | memory-layout | 축소 결과용 장치/핀 호스트 버퍼를 크기 늘 때만 재할당, 핀 할당 실패 시 일반 메모리 |
| preallocated-batch-slots | memory-layout | 파이프라인 출력 메모리를 (batches_ahead+2) 슬롯으로 미리 잡고 슬롯마다 CUDA 스트림·이벤트를 돌려 씀 |
| preallocated-derivative-buffer | memory-layout | 미분 벡터 버퍼를 첫 호출에 만들고 이후 슬라이스에 제자리 기록 |
| preallocated-out-reductions | memory-layout | 보상 항을 사전 할당 [N, terms] 버퍼에 out= 로 쓰고 sum(out=)·add_(alpha=dt) 로 할당 없는 합산, 가중치 0 항은 건너뜀 |
| precomputed-airfoil-maps | memory-layout | 2D 익형 공력을 사전 계산 맵에서 보간(점성 결합) |
| rank-grouped-scatter-add | memory-layout | 반복 인덱스 금지 DSL에서 같은 위치 항목을 순위별로 묶어 몇 번의 set으로 조립 |
| registration-cache-lru | memory-layout | RDMA 메모리 등록(핀·키 발급)을 구간 트리 + LRU 등록 캐시로 재사용 |
| replicated-smem-table-bank-conflict | memory-layout | 작은 코드북(256x8)을 공유메모리에 레인별로 회전 배치해 8벌 복제 — 무작위 인덱스 조회의 뱅크 충돌 제거, 입력 타일은 +1 패딩 |
| reusable-workspace-inplace | memory-layout | lsim!/bodemag! 용 작업공간 객체를 미리 만들어 재사용(스레드당 하나) |
| scratch-object-reuse | memory-layout | GIL 해제 후 동시 호출마다 스크래치 버퍼를 풀에서 빌려 쓰고 반납(정상 상태 무할당) |
| shared-model-params-unbatched | memory-layout | env마다 같은 모델 상수(링크·DOF 정보)는 env 축 없이 한 벌만 저장, 도메인 랜덤화 때만 배치 |
| simd-element-packing | memory-layout | 블록 메모리 형식 nChw16c(AVX-512)·nChw8c(AVX2) — 채널을 벡터 폭으로 묶어 연속 배치 |
| size-adaptive-shift-strategy | memory-layout | 링 버퍼 이동을 프레임 크기로 분기 — 작으면 cat 2커널(지연 지배), 크면 슬롯별 복사(대역폭 지배) |
| smem-row-padding | memory-layout | 공유메모리 타일 행 끝에 벡터 길이만큼 패딩(storage_align factor=8, offset=vec_len)해 뱅크 충돌 회피 |
| smem-swizzle-bank-conflict | memory-layout | 공유메모리 인덱스 하위 비트를 행 인덱스 비트로 XOR(128B 라인·128bit 벡터 기준)해 뱅크 충돌 제거, 행이 128B 보다 짧으면 N행마다 바꿈 |
| software-prefetch-distance | memory-layout | Prefetch(_mm_prefetch T0 / __builtin_prefetch) 와 FlushCacheline·Pause 를 이식 가능 함수로 제공 |
| sort-by-world-for-locality | memory-layout | 셀 정렬 순서대로 위치·속도·밀도 등 SoA 배열을 재배치(reorderDataD)해 이웃 루프의 읽기를 연속으로 |
| space-filling-curve-ordering | memory-layout | 공간채움곡선 선형 id 로 요소 정렬·저장·분할 |
| sparse-hierarchical-snode | memory-layout | dense/bitmasked/pointer/dynamic 노드를 쌓은 계층 희소 자료구조와 활성 블록 목록 생성(listgen) |
| sparse-key-search-over-dense-table | memory-layout | 조밀 (2^D+1)^3 룩업 대신 정렬 키 탐색 |
| static-size-preallocated-buffers | memory-layout | 패널 수를 타입 파라미터로 한 MVector + LazyBufferCache 사전 할당 |
| static-small-matrices | memory-layout | 소형 상태·야코비안을 StaticArrays(SVector/SMatrix)로 스택 할당 |
| stmatrix-tma-epilogue | memory-layout | 누산기를 stmatrix로 패딩된 공유메모리에 쓰고 TMA 대량 저장 |
| stream-aware-memory-pool | memory-layout | cudaMallocAsync/cudaFreeAsync 와 메모리 풀 |
| streaming-no-allocate-access | memory-layout | 한 번만 지나가는 데이터는 ld.global.L1::no_allocate(비시간적) 적재로 캐시 오염 방지 |
| symmetric-heap-pgas | memory-layout | 모든 GPU 가 같은 오프셋에 버퍼를 잡는 대칭 힙으로 원격 주소 계산을 오프셋 덧셈으로 |
| transpose-hoisting-data-format | memory-layout | 연속 conv 블록 앞뒤에만 NCHW↔NHWC 전치를 두는 AST 최적화 |
| typed-parameter-buffers | memory-layout | 파라미터를 타입별 버퍼(tunable·constant·discrete·caches)로 나눠 저장 |
| vectorized-128bit-loads | memory-layout | 마지막 축 바이트가 16의 배수·주소 16B 정렬·stride 정렬일 때만 float4 로 전역↔타일 복사(런타임 검사, aligned=True면 컴파일 검사) |
| vectorized-reduce-copy-unroll | memory-layout | 128비트 팩 단위 휘발성 적재 + 워프 "hunk" 언롤로 다중 소스 감산·다중 목적지 복사를 한 루프에 |
| virtual-memory-reserve-grow | memory-layout | 큰 가상주소를 예약해 두고 필요한 만큼만 물리 메모리 매핑해 키우기 |
| write-into-batch-slot | memory-layout | 워커가 최종 배치 배열의 자기 슬롯에 직접 기록(모으기 복사 없음) |
| zero-alloc-array-wrap | memory-layout | 1차원 상태 벡터를 정적 크기 PtrArray 로 무할당 재해석 |
| activation-checkpoint-cpu-offload | memory-saving | 체크포인트 층 입력을 non_blocking 으로 CPU 에 저장, 역전파 때 올려 재계산(unsloth 식) |
| activation-checkpoint-primitive | memory-saving | checkpoint — 순방향 중간값을 버리고 역방향에서 재계산(메모리↔시간 교환) |
| activation-compression | memory-saving | 저장 활성 압축(Gist), 동기화 전 기울기 압축(DALL·E) |
| activation-offload-saved-tensor-hooks | memory-saving | saved_tensors_hooks 로 활성을 CPU 로 내리고 별도 스트림으로 전송 겹치기 |
| buffer-donation | memory-saving | donate_argnums 로 학습 상태·env 상태 버퍼를 출력에 재사용(복사·이중 메모리 제거) |
| chunk-based-heterogeneous-placement | memory-saving | 파라미터를 고정 크기 청크로 묶어 통신·이동 단위로 쓰고 |
| chunked-entropy-recompute | memory-saving | 로짓 엔트로피를 [chunk, vocab] 단위로 계산하고 학습 중엔 엔트로피만 재계산 체크포인트 |
| cpu-offload-optimizer | memory-saving | 역전파 hook 에서 파라미터별 기울기를 측면 스트림으로 핀 메모리에 non_blocking D2H 복사 + 이벤트 기록 |
| dequant-scratch-buffer-reuse | memory-saving | 4비트 가중치 역양자화를 장치별 전역 버퍼 하나에 덮어쓰기 |
| deterministic-address-host-offload | memory-saving | 입력 토큰만으로 주소가 정해지는 Engram 표를 호스트 메모리(RDMA 등록)에 두고 forward 시작에 단방향 RDMA 읽기로 백그라운드 전송 |
| dora-detached-norm-cache | memory-saving | DoRA 가중치 열 노름을 기울기 그래프에서 떼고 캐시 |
| ema-on-cpu-async | memory-saving | 파라미터 EMA 를 CPU 메모리에 두고 스텝 뒤 비동기 갱신 — GPU 메모리·시간 0 |
| expandable-segments-allocator | memory-saving | PYTORCH_CUDA_ALLOC_CONF=expandable_segments 로 장기 학습 단편화 억제 |
| expert-specialized-finetuning | memory-saving | 과제 샘플로 전문가 선택 통계(gate/token 점수)를 모아 누적 top_p 전문가만 학습 파라미터로 |
| fixed-buffer-chunked-ep | memory-saving | 고정 용량 대칭 버퍼 위에서 EP dispatch/combine 을 청크로 나눠 실행(최악 라우팅 불균형에 메모리 비례 안 함) |
| fp8-activation-storage-only | memory-saving | 계산은 BF16, 역전파용 저장 활성만 FP8-E4M3(1x128 타일, FP32 스케일)로 + 나머지 활성 CPU offload(복사 엔진) |
| fx-subgraph-sequential-calibration | memory-saving | torch.fx 로 모델을 추적해 '순차 대상' 모듈 경계로 부분그래프 분할 |
| ghost-norm-per-example-clipping | memory-saving | custom_vjp 로 역전파 중 per-example 기울기 노름만 계산(per-example 기울기 미생성), 2패스 DP-SGD |
| grad-in-forward-inplace | memory-saving | 손실 순방향 커널에서 로짓 버퍼 자리에 기울기를 제자리로 써 두고, 역전파는 grad_output 스칼라 곱만(1.0 이면 생략) |
| inplace-broadcast-update | memory-saving | 출력 구조체 필드를 제자리 융합 브로드캐스트(.=)로 갱신해 스텝당 할당 없음 |
| inplace-depthwise-channel-buffer | memory-saving | depthwise 합성곱을 채널 하나씩 임시 버퍼로 복사 후 출력을 입력 자리에 덮어쓰기 |
| interpolate-instead-of-store | memory-saving | 세 번째 수열(x)을 저장하지 않고 y·z 의 lerp 로 왕복 복원해 메모리를 기본 옵티마이저와 같게 |
| layerwise-weight-offload-hook | memory-saving | AlignDevicesHook — 모듈 forward 직전 weights_map(CPU/디스크)에서 실행 장치로 가중치를 올리고 직후 meta 로 되돌려 |
| lisa-random-layer-activation | memory-saving | LISA — 일정 스텝마다 무작위 n 개 층만 requires_grad 로 켜 전체 파라미터 학습의 옵티마이저 상태·기울기 메모리를 일부 층으로 제한 |
| liveness-buffer-reuse | memory-saving | 텐서 사용 구간 기록을 크기 내림차순으로 정렬해 겹치지 않는 가장 낮은 오프셋에 배정(greedy-by-size |
| lora-low-rank-adapter | memory-saving | 기반 가중치를 얼리고 W + (alpha/r)·B·A 저랭크 어댑터만 학습 |
| lowbit-int32-bitpack | memory-saving | n비트 정수 가중치를 int8/16/32/64 컨테이너에 마스크·시프트·OR 로 묶고 |
| merge-adapter-for-inference | memory-saving | 추론 전 어댑터를 기반 가중치에 병합해 추가 지연 0 |
| min-cut-fusion-boundary-remat | memory-saving | 생산자 융합→소비자 융합 사이에 넘길 텐서 집합을 최소 컷(igraph)으로 골라 나머지는 소비자 쪽에서 재계산, 행렬곱·축소·난수 출력은 반드시 저장 |
| mmap-weights-low-memory | memory-saving | 가중치·KV 캐시를 mmap으로 두어 메모리 부족 시 디스크로 넘김 |
| next-obs-dedup-replay | memory-saving | optimize_memory_usage - next_obs 를 별도 저장하지 않고 obs[(i+1)%N] 로 재사용 |
| oom-adaptive-microbatch | memory-saving | device_train_microbatch_size='auto' |
| optimizer-step-in-backward | memory-saving | register_post_accumulate_grad_hook 으로 층별 즉시 갱신(기울기 버퍼 제거) |
| paged-optimizer-unified-memory | memory-saving | 옵티마이저 상태를 cudaMallocManaged 통합 메모리에 두고 필요 시 prefetch |
| patch-based-inference | memory-saving | 메모리 많이 쓰는 앞 단계를 공간 패치 단위로 실행(수용 영역만큼 겹쳐 재계산) |
| per-head-attention-chunking | memory-saving | 헤드별 + 쿼리 시퀀스 512 단위 청크 어텐션(SPLIT_EINSUM_V2), 짧으면 v1로 폴백 |
| persistent-transient-allocation | memory-saving | 범위 밖에서 크기가 인자로 정해지는 임시 배열을 호출마다 할당하지 않고 SDFG 수명 동안 한 번만 할당(영구화), 작은 배열은 스택으로 |
| pipeline-output-pseudo-free | memory-saving | 다음 단계로 보낸 출력 텐서의 .data를 1원소로 바꿔 메모리 해제하고, C++ autograd 엔진을 직접 호출해 shape 검사 우회 |
| quantized-optimizer-state | memory-saving | Adam 1·2차 모멘트를 블록별 스케일 + 동적 코드표(qmap) 8비트/4비트 또는 FP8 로 저장 |
| readonly-model-view-for-offload | memory-saving | GPU/NPU로 가중치를 옮기는 모델은 모델 파일 뷰를 읽기 전용으로 두어 copy-on-write 커밋 메모리 낭비 방지 |
| recompute-in-backward | memory-saving | 역전파에서 P=softmax(QK^T) 를 저장하지 않고 LSE 로 재계산, dQ 는 FP32 누산 버퍼에 atomic 후 후처리 |
| remat-policy | memory-saving | jax.checkpoint 정책으로 저장/재계산/CPU 오프로드 선택 |
| remat-policy-autosearch | memory-saving | 텐서별 remat/offload/device 설정을 바꿔 가며 컴파일 메모리 추정으로 '맞는 최대 배치 + 최소 재계산' 정책을 이분 탐색 |
| rematerialize-to-peak-memory | memory-saving | 파이프라인 단계의 순전파 조각을 역전파 사용자 직전에 복제해 활성값 저장 대신 재계산(선택적으로 소비 조각에 병합) |
| rollout-sleep-offload | memory-saving | 공존 모드에서 학습 시 롤아웃 엔진을 재우고 생성 시 깨움, 모델 갱신 그룹으로 학습→추론 가중치 전송 |
| row-batched-dense-assembly | memory-saving | N×N 영향계수를 행 블록(batch_size) 단위 batch_function 으로 계산해 중간 텐서 메모리 상한을 둠 |
| save-rstd-recompute-norm | memory-saving | RMSNorm 은 행당 역표준편차 스칼라만 저장하고 역전파에서 정규화 값 재계산 |
| scan-microbatch-accumulation | memory-saving | 배치를 (AccumStep, Microbatch)로 reshape하고 jax.lax.scan(fold)으로 누적 |
| selective-activation-recompute | memory-saving | 어텐션 코어 등 메모리 크고 FLOP 적은 부분만 재계산(recompute-granularity selective), RNG 상태 추적기로 dropout 재현 |
| selective-log-softmax-loop | memory-saving | log_softmax→gather 를 행 루프·logsumexp 로 바꿔 피크 메모리 축소 |
| sequential-layer-calibration-offload | memory-saving | 층 단위 보정 + 층 입력/출력 캐시를 디스크 기반 시퀀스로(DiskBackedLayerOutputSequence), 끝난 층은 디스크로 오프로드 |
| stateless-philox-rng-recompute | memory-saving | uniform 난수를 (seed, offset) 받는 상태 없는 Philox 로 바꿔 dropout 마스크를 저장하지 않고 역전파에서 재생성 |
| static-memory-arena-planning | memory-saving | 버퍼 수명 구간 + 크기 내림차순 greedy first-fit 간격 배치로 arena 크기 최소화 |
| storage-folding-ring-buffer | memory-saving | 생산자 버퍼를 소비자가 필요로 하는 창 크기로 접어(모듈로 인덱스 링 버퍼) 캐시에 상주, 레지스터 할당이면 벡터폭 배수로 올림 |
| weight-size-bisect-chunking | memory-saving | 누적 가중치 크기로 그래프를 반 나눠 두 모델로 분할, 경계에 fp32 캐스트·출력 대조 |
| active-subspace-reduction | model-reduction | 기울기 공분산 고유분해로 능동 부분공간을 찾아 입력 차원 축소 |
| analytical-first-denoise-step | model-reduction | 가장 시끄러운 첫 스텝은 망 평가 없이 스케줄러 공식으로(eps≈x_T) |
| differentiable-predictive-control | model-reduction | 제약 MPC 를 정책망 + 미분가능 모델 롤아웃 + 벌점 손실로 오프라인 학습(DPC) |
| dmd-linear-surrogate | model-reduction | 시뮬 데이터에서 DMD 행렬(x' ≈ A[x;u]) 을 의사역행렬로 적합해 선형 대리모델로 대체 |
| dyna-sparse-surrogate-env | model-reduction | 실제 환경 데이터로 SINDy 동역학·보상 모델을 주기적으로 재적합하고 정책은 대리 환경에서 학습(Dyna) |
| empirical-interpolation-restricted-op | model-reduction | EI-Greedy/DEIM 보간점에서만 비선형 연산자를 제한 평가 |
| encode-once-decode-many | model-reduction | 템플릿 이미지를 한 번 인코딩해 물체 모델을 만들고 이후 질의마다 디코더만 실행 |
| energy-truncation-rank | model-reduction | 특이값 잔차 비율(r<1)이나 고정 개수(r≥1)로 절단 랭크 자동 결정 |
| fine-grained-shared-experts | model-reduction | 전문가를 잘게 쪼개 활성 조합 수를 늘리고, 공통 지식은 항상 켜지는 공유 전문가로 분리 |
| finite-state-inflow-rom | model-reduction | 유한상태 동적 유입(Huang–Peters)으로 후류 계산을 소수 상태 ODE 로 대체 |
| first-block-residual-cache | model-reduction | 반복 스텝 사이 첫 블록 출력 잔차의 상대 변화가 임계값 미만이면 나머지 블록 계산을 건너뛰고 캐시한 잔차를 더함 |
| first-order-actuator-filter | model-reduction | 액추에이터를 0.9·이전 + 0.1·명령 1차 필터로 단순화 |
| hashed-ngram-embedding-lookup | model-reduction | n-gram 토큰을 층별 곱수와 XOR 로 섞어 헤드마다 다른 소수로 mod 한 해시 주소로 임베딩 조회 — 계산 대신 O(1) 메모리 룩업 |
| hierarchical-approximate-pod | model-reduction | HAPOD - 트리 구조로 스냅샷을 나눠 POD 를 병렬·점진 압축 |
| hypersolver-residual-correction | model-reduction | 큰 스텝 수치 적분기의 국소 오차를 h^(p+1)로 정규화해 작은 신경망이 학습·보정(hypersolver) |
| inference-step-count-reduction | model-reduction | 학습 100 스텝, 추론은 num_inference_steps/timesteps 로 줄이거나 다른 스케줄러(DPM-Solver 등)로 교체 |
| intrinsic-modal-nonlinear-rom | model-reduction | 선형 FE(K,M) 모드로 투영한 고유(속도·변형률) 좌표 비선형 ODE — 2차 결합 텐서 사전계산 |
| kpls-reduced-kriging | model-reduction | KPLS(부분최소제곱)로 크리깅 하이퍼파라미터 차원 축소 |
| krylov-moment-matching-rom | model-reduction | Arnoldi(일방·쌍대·유리·MIMO)로 보간점 모멘트 매칭 ROM, 불안정 시 r-1 재시작 |
| latent-space-generative-design | model-reduction | 형상을 저차원 잠재(오토디코더)로 압축한 뒤 그 공간에서 확산 샘플링 — 설계공간 탐색 비용 축소 |
| learned-pressure-operator | model-reduction | 압력 포아송 풀이를 신경 연산자로 대체(실행 중 솔버 교체 가능) |
| learned-table-surrogate-mlp | model-reduction | 공력 계수 룩업 테이블(약 44개)을 작은 ReLU MLP 로 근사해 배치 GEMM 으로 평가 |
| low-rank-squared-smith-balancing | model-reduction | 저랭크 제곱 Smith 반복 + SVD 절단으로 그라미안 계산, 균형 절단 ROM |
| modal-substructure-reduction | model-reduction | Guyan·Craig-Bampton·모드 절단으로 자유도 축소 |
| neural-surrogate-batch-eval | model-reduction | NeuralFoil 대리모델에 (alpha, Re |
| neural-surrogate-solver-replacement | model-reduction | 고비용 점성 패널 풀이기(XFOIL)를 순수 NumPy MLP 대리모델(NeuralFoil) + 마할라노비스 신뢰도 게이트로 대체 |
| offline-grid-surrogate | model-reduction | 비싼 해석을 격자에서 미리 돌려 보간 대리모델로 대체 |
| offline-online-projection | model-reduction | 파라미터 아핀 분해 연산자를 기저에 미리 투영(오프라인)해 온라인은 작은 밀집 계산만 |
| pls-projected-kriging | model-reduction | KPLS — PLS 주성분 몇 개로 상관 길이 하이퍼파라미터 수를 d→n_comp 로 축소 |
| pod-interpolation-rom | model-reduction | 스냅숏 POD + 계수 보간(RBF/GPR/ANN)으로 비침투 대리모델 |
| pod-observation-compression | model-reduction | 고차원 센서 관측을 POD(SVD) 몇 모드(설정 2개)로 투영해 대리 동역학·정책 입력으로 |
| pod-projected-assembly | model-reduction | POD 기저로 φᵀA 를 행 블록 배치로 직접 누적하고(전체 A 저장 없음) φᵀAφ 축소계를 푼 뒤 μ=φμ_r 로 복원 |
| polynomial-chaos-surrogate | model-reduction | 고비용 해석 대신 PCE 대리모델 - 샘플 응답에 직교 다항식 기저를 최소제곱으로 맞춰 평균(0차 계수)·분산·Sobol 지수를 계수에서 바로 계산 |
| precomputed-aic-linear-correction | model-reduction | VLM 영향계수 행렬(AIC)을 초기화 때 한 번 계산하고 옆미끄럼은 ±1° 차분 보정량을 선형 가산 |
| pseudo-lidar-analytic | model-reduction | 레이캐스트 대신 물체 위치로 각도 빈에 '가까움' 값을 해석적으로 채우는 의사 라이다(기본), 자연 라이다(mj_ray)는 선택 |
| quasi-steady-lowpass-rom | model-reduction | 비정상 동역학을 정상 해 + 1차 저역통과(지수 가중)로 대체 |
| reasoning-trace-distillation | model-reduction | 큰 RL 모델이 만든 추론 데이터로 소형 모델을 SFT — 소형 모델에 RL 을 직접 하는 것보다 낫다 |
| region-atlas-lowrank-table | model-reduction | 정의역을 해석적 경계로 영역 분할 후 영역별 표를 저랭크 SVD(r=20) + 모드별 3차 Hermite로 압축, 특이 패치만 원 모델로 |
| residual-riesz-error-estimate | model-reduction | 잔차를 축소 공간에 투영한 오프라인 오차추정(ResidualReductor) |
| sparse-gp-inducing-points | model-reduction | 유도점(FITC/VFE) 희소 GP 로 O(n^3)→O(n m^2) |
| sparse-policy-distillation | model-reduction | 학습된 신경망 정책을 희소 다항식 정책으로 증류(해석 가능·저비용 추론) |
| stepwise-term-selection | model-reduction | 단계적 회귀·후진 제거(alpha_out 0.15)·최적 부분집합으로 PCE 항 수를 줄여 과적합·샘플 수 감소 |
| stochastic-reduced-order-model | model-reduction | 소수 가중 표본(SROM)으로 확률분포 근사, 모멘트·CDF·상관 오차 최소화 |
| surrogate-fidelity-ladder | model-reduction | 바람장 모델을 W0~W3 충실도 사다리로 두고 단계별로 검증 |
| swappable-physics-fidelity | model-reduction | 같은 장면에서 물리 백엔드(fast_physics·JSBSim·MATLAB·nonphysics·Unreal)를 설정으로 교체 |
| symbolic-distillation-layer-replacement | model-reduction | 학습된 블록의 입출력을 forward hook 으로 잡아 PySR 로 출력 차원별 수식을 찾고 |
| symmetry-averaged-inference | model-reduction | 거울 대칭 입력을 함께 추론해 평균 — 불변량을 구조적으로 강제 |
| system-id-from-flight-logs | model-reduction | 비행 로그 최소제곱으로 단순화 동역학 계수 식별 |
| variable-fidelity-switch | model-reduction | 같은 모델을 준정상(저충실도)~비정상 rVPM(고충실도)로 전환 |
| viterna-post-stall-extrapolation | model-reduction | Viterna 방법으로 실속 이후 큰 받음각 계수 외삽 |
| accelerator-core-binding | multi-device | 장치 목록과 NPU 코어 묶음(NPU_ALL, NPU_0, NPU_01 …)을 모델(엔진)별로 지정해 여러 모델을 코어에 나눠 배치 |
| annotation-driven-spmd-partitioning | multi-device | GSPMD: 소수 텐서 샤딩 주석으로 컴파일러가 모든 연산 분할 추론 |
| cpu-gpu-hybrid-moe-offload | multi-device | MoE 에서 자주 쓰는 전문가·어텐션은 GPU, 드문 전문가는 CPU 메모리·CPU 계산으로 — 가중치를 PCIe 로 옮기지 않고 활성만 오감 |
| custom-allreduce-p2p | multi-device | NVLink P2P IPC 버퍼로 작은 메시지는 1단(one-shot), 큰 메시지는 2단(reduce-scatter+all-gather) all-reduce |
| device-auto-fallback | multi-device | CUDA 모듈 하나로 GPU 있으면 GPU, 없거나 구형이면 OpenMP CPU |
| hierarchical-allreduce | multi-device | 노드 내 감산(NVLink/공유메모리) → 노드 간 all-reduce → 노드 내 브로드캐스트의 계층 all-reduce |
| horovod-weak-scaling | multi-device | Horovod 데이터 병렬, 약한 스케일링(랭크마다 콜로케이션 점 분할) |
| lamport-flag-free-allreduce | multi-device | 수신 버퍼를 -0.0 으로 채워 두고 값이 -0 이 아니게 될 때까지 데이터 자체를 폴링 |
| logical-axis-sharding-rules | multi-device | 텐서 축에 논리 이름(batch, embed, mlp...)을 달고 우선순위 규칙으로 data/model 메시 축에 매핑 |
| lpt-greedy-block-assignment | multi-device | 블록을 비용 내림차순 정렬 후 힙으로 가장 덜 찬 랭크에 배정(LPT), 비용은 64B 정렬 메모리 또는 차원 다항식 |
| multi-nic-slice-striping | multi-device | 큰 전송을 slice_size 조각으로 잘라 토폴로지 선호 HCA 여러 개에 분산, 장치별 버킷에 모아 QP 워터마크(max_wr*num_qp)마다 일괄 post |
| multi-plane-fat-tree | multi-device | GPU-NIC 쌍마다 독립 네트워크 평면을 둔 2층 팻트리(MPFT)로 3층 대비 저비용 확장 |
| multipath-packet-spraying | multi-device | 한 흐름을 여러 QP(경로)로 쪼개 흩뿌려 단일 경로 혼잡을 피함 |
| per-step-fault-tolerant-quorum | multi-device | 매 스텝 쿼럼(라이트하우스 하트비트)으로 복제 그룹 구성을 바꾸고, 쿼럼 계산은 정방향과 겹쳐 비동기로 |
| running-stats-delta-merge | multi-device | 관측 정규화 통계를 랭크 간 '지난 병합 이후 모멘트 델타' 만 all_reduce 로 합산(FP64 버퍼) |
| sequence-sharded-linear-scan-correction | multi-device | 시퀀스를 장치에 나눠 각자 h0=0 으로 스캔, 이전 샤드 마지막 h 와 누적곱 prod(a) 로 y 를 사후 보정 |
| shared-memory-offset-array | multi-device | 노드 내 공유메모리 오프셋 배열 |
| single-controller-async-dataflow | multi-device | Pathways: 단일 파이썬 클라이언트가 샤딩된 비동기 dataflow(퓨처) 로 수천 가속기를 gang-schedule |
| slice-granularity-elastic-training | multi-device | 슬라이스 하나가 죽으면 잡 재시작 없이 남은 슬라이스로 계속(재구성 수십 초), 복구 중 약 97% 처리량 |
| topology-aware-channel-search | multi-device | PCIe·NVLink·NIC 토폴로지 그래프를 탐색해 링·트리 경로와 채널 수를 정함 |
| topology-aware-device-mesh | multi-device | 모델 병렬 타일(x,y,z,core)을 물리 토폴로지 인수로 잡고 같은 노드 코어부터 채움, 호스트 연속성 유지 |
| topology-aware-rank-order | multi-device | GCP 클러스터에서 물리 토폴로지(같은 블록·랙) 순서로 랭크 재배치해 이웃 랭크 통신을 가깝게 |
| weighted-prefix-partition | multi-device | 요소 가중치 누적합(Exscan)으로 균등 부하 분할 |
| ensemble-acq-pareto-batch | multi-objective | 여러 획득함수를 다목적으로 두고 파레토에서 배치 제안 |
| nsga2-dedup-front-cap | multi-objective | NSGA-II 에서 설계벡터 중복 제거 후 정렬 + 1전선 점유 상한(기본 0.5 N_pop)으로 다양성 붕괴 방지 |
| nsga2-pareto | multi-objective | 혼합 이산 아키텍처 설계공간을 NSGA-II로 2목적(질량·고장률) 파레토 탐색 |
| tolerance-dominance-filter | multi-objective | atol 기반 지배 판정·정렬로 사실상 같은 해 제거 |
| amortized-preconditioner-refresh | optimizer-design | 비싼 전처리(행렬 역근·고유분해)를 N 스텝마다만 갱신, 시작 전엔 grafting 방법으로 |
| aux-loss-free-bias-balancing | optimizer-design | 게이트 점수에 전문가별 편향을 더해 선택(top-k)에만 쓰고 가중치는 원래 점수로 — 편향은 과부하면 -γ, 저부하면 +γ 갱신 |
| blocked-preconditioner-max-dim | optimizer-design | 큰 파라미터를 max_preconditioner_dim 블록으로 쪼개고 작은 차원은 병합(merge_small_dims) |
| cautious-update-mask | optimizer-design | 업데이트와 기울기 부호가 다른 성분은 축소(Cautious), weight decay 도 같은 부호일 때만 |
| cispo-clip-is-weight | optimizer-design | 토큰 업데이트 대신 중요도 가중치를 클립(stop-grad)해 모든 토큰이 기울기에 기여 |
| decoupled-weight-decay-matrix-optimizer | optimizer-design | 직교화 옵티마이저에도 decoupled weight decay(대규모 학습 안정성) |
| factored-second-moment-adafactor | optimizer-design | 2차 모멘트를 행·열 벡터로 인수분해(min_dim_size_to_factor 이상), decay 0.8, 파라미터 스케일 곱 |
| global-batch-load-balance-loss | optimizer-design | MoE 부하 균형 손실을 마이크로배치가 아닌 전역 배치 통계로 |
| gradient-lowrank-projection | optimizer-design | 기울기를 SVD 상위 r 특이벡터로 투영해 옵티마이저 상태를 저랭크 공간에서 유지, update_proj_gap 마다 부분공간 갱신 |
| gram-prescale-skip-iteration | optimizer-design | Gram 행렬 행 노름(AOL)으로 사전 스케일하고 그 Gram 을 첫 반복에 재사용해 5회→4회 |
| grpo-group-baseline | optimizer-design | 질문마다 G 개(64) 답을 샘플해 보상을 (r-mean)/std 로 정규화한 상대 이점을 쓰고 가치망(critic)을 없앰 |
| gspo-sequence-level-ratio | optimizer-design | 중요도 비율을 길이 정규화 시퀀스 확률비로, 클립도 시퀀스 단위(범위 3e-4/4e-4) |
| hybrid-optimizer-param-groups | optimizer-design | multi_transform/masked — 파라미터 라벨별로 다른 변환(행렬=Muon, 나머지=Adam) |
| lamb-large-batch-fewer-bubbles | optimizer-design | LAMB 로 배치 4배 키워 같은 PP 에서 파이프라인 거품 87.5% 감소 |
| learning-rate-grafting | optimizer-design | 방향은 Shampoo, 크기(노름)는 Adam/SGD 업데이트에서 이식(grafting) |
| loraplus-separate-lr | optimizer-design | LoRA+ — B 행렬(와 1차원 파라미터)에 A 보다 lr_ratio 배 큰 학습률 |
| multi-token-prediction | optimizer-design | 주 모델 뒤에 순차 MTP 모듈(깊이 D=1, 임베딩·출력 헤드 공유)로 다음다음 토큰도 예측해 학습 신호 밀도를 높이고, 추론에서는 추측 디코딩 초안으로 재사용 |
| newton-schulz-orthogonalized-update | optimizer-design | 2D 가중치의 모멘텀을 Newton-Schulz/Polar Express 다항식 반복으로 직교화해 갱신(Muon→ANVIL) |
| online-weight-averaging | optimizer-design | 학습 중 poly(1/t 계열)·EMA 가중치 평균을 별도 state_dict 로 유지 |
| qk-clip-per-head | optimizer-design | MuonClip — 헤드별 최대 어텐션 logit 이 τ=100 을 넘으면 그 헤드의 Wq·Wk 를 γ=min(1,τ/Smax) 로 사후 축소 |
| risk-seeking-elite-policy-gradient | optimizer-design | 배치 상위 risk_factor 분위 엘리트만으로 정책경사(위험추구 PG) |
| rl-keep-routing-and-sampling-mask | optimizer-design | MoE RL 에서 샘플링 때의 전문가 경로와 top-p/top-k 마스크를 학습 forward 에 그대로 재사용 |
| rslora-rank-stable-scaling | optimizer-design | 랭크 안정 스케일링 alpha/sqrt(r) |
| schedule-free-averaging | optimizer-design | 학습률 스케줄 대신 보간·가중 평균 반복(Schedule-Free) — 끝나는 스텝을 몰라도 됨 |
| sign-momentum-update | optimizer-design | 업데이트를 부호(sign)로 — 모든 성분 같은 크기, 옵티마이저 상태는 모멘텀 1개 |
| submatrix-selection-error-feedback | optimizer-design | 노름 상위 α 비율 행만 골라 직교화·통신하고 나머지는 오차 피드백으로 누적(Dion2) |
| symmetric-ppo-clip | optimizer-design | PPO 클립 하한을 1-ε 대신 1/(1+ε)로 대칭(로그 공간) 설정 |
| unit-norm-weight-projection | optimizer-design | FlashSAC — 옵티마이저 스텝 뒤 선형층 행을 단위 노름으로, 정규화층 가중치를 √d 로 재투영 |
| update-rms-shape-scaling | optimizer-design | scale_by_shape — 폭 전이(sqrt(out/in)) 또는 RMS 일치(0.2·sqrt(max)) 스케일 |
| zero-init-readout | optimizer-design | 출력(readout)층과 query 를 0 으로 초기화 |
| case-sharded-eval | parallelism-data | 평가 케이스를 (rank, world_size) 로 나눠 실행 후 결과 dict 병합 |
| cpu-side-allreduce-hfreduce | parallelism-data | PCIe A100 클러스터에서 기울기를 D2H(GDRCopy) 후 CPU SIMD 로 노드 내 리덕션, IB 로 노드 간 allreduce |
| diloco-outer-nesterov-sync | parallelism-data | DiLoCo: 복제본별 내부 스텝 여러 번 후 바깥 Nesterov SGD 로 동기화(DCN 통신 빈도 감소) |
| ensemble-vmap-training | parallelism-data | 모델 앙상블 N 개의 손실·기울기를 filter_vmap 한 번으로 동시 계산 |
| pmap-pmean-data-parallel | parallelism-data | 장치마다 env·배치를 나누고 기울기·KL 은 lax.pmean 으로 평균 |
| ragged-block-sharding | parallelism-data | RaggedShard — 연속 메모리 기준으로 장치별 비율(local_units)과 접두 차원(dims)을 지정해 원소·행·블록 단위 비대칭 샤딩 |
| ring-allreduce-bandwidth-optimal | parallelism-data | 링 all-reduce(reduce-scatter + all-gather)로 랭크 수와 무관하게 2(n-1)/n 바이트만 전송 |
| round-robin-param-compute-allgather | parallelism-data | 층 단위(layer-wise) 분산 옵티마이저 — 층을 DP 랭크에 나눠 전체 행렬로 업데이트 후 all_gatherv |
| tsqr-tree-reduction | parallelism-data | 행 분산 키 큰 행렬의 TSQR(로컬 QR → R 블록 log2(P) 단계 트리 병합) 후 n×n 작은 SVD로 POD |
| zero-redundancy-optimizer | parallelism-data | FSDP2(fully_shard, DTensor 샤드) 블록 단위 래핑 + MixedPrecisionPolicy(param bf16 |
| zeropp-quantized-hierarchical | parallelism-data | ZeRO++ — 블록 양자화 all-gather, 노드 안에 가중치 사본 두는 재매핑(hpZ), all-to-all 기반 양자화 기울기 평균 |
| adaptive-moe-parallelism-switch | parallelism-model | 매 반복 adaptive_r 로 DP/EP/MP 조합을 바꿔도 가중치 재배치 비용이 없게 배치 |
| attention-dp-moe-ep | parallelism-model | 어텐션·공유 전문가는 DP, 라우팅 전문가는 교차 노드 EP(프리필 EP32, 디코드 EP144)로 나눠 전문가당 배치를 키움 |
| attention-ffn-disaggregation | parallelism-model | 어텐션과 FFN(MoE)을 다른 GPU 무리로 분리하고 3단계 마이크로배치 파이프라인으로 RDMA 왕복을 숨김 |
| bidirectional-pipeline-overlap | parallelism-model | 양 끝에서 마이크로배치를 흘려 보내 한 랭크가 정방향 청크와 역방향 청크를 동시에 실행(overlapped_forward_backward)해 계산·통신 겹침 |
| comm-roofline-parallelism-choice | parallelism-model | 집합 통신 비용식(AllGather/ReduceScatter ≈ B/W, AllReduce 2배)으로 DP·FSDP·TP·EP 범위를 정량 결정 |
| context-parallelism | parallelism-model | 시퀀스 축을 GPU에 나누고 링 어텐션식으로 KV를 교환하는 문맥 병렬(CP) |
| cp-allgather-kv | parallelism-model | 문맥 병렬은 링 대신 K/V all-gather, 시퀀스를 2×CP 조각으로 나눠 인과 마스크 부하 균형(GQA라 K/V 작음) |
| cp-causal-load-balance-pad | parallelism-model | 컨텍스트 병렬 시 시퀀스를 cp·2·tp 배수로 패딩하고 앞뒤 조각을 짝지어 인과 어텐션 작업량 균등화 |
| expert-parallel-all-to-all | parallelism-model | MoE 토큰을 전문가별로 permute 후 all-to-all(또는 DeepEP/HybridEP)로 디스패치·결합, 퓨즈드 permute와 공유 전문가 겹침 |
| expert-tensor-parallel-decoupled | parallelism-model | MoE 전문가에 별도 TP 차수(ETP)를 둬 어텐션 TP 와 전문가 병렬을 분리 |
| factor-based-sharding-rule | parallelism-model | 연산마다 차원을 공유 인자(factor, reshape 는 복합 인자)로 표현해 '같은 인자는 같은 축으로 분할' 규칙 하나로 모든 연산 전파 |
| interleaved-1f1b-pipeline | parallelism-model | PipelineEngine의 AllForwardAllBackward / OneForwardOneBackward 엔진 |
| lasp-plus-allgather-kv-state | parallelism-model | 선형 어텐션 시퀀스 병렬의 직렬 send-recv 사슬을 로컬 KV 상태 계산 + AllGather 로 교체 |
| moe-parallel-folding | parallelism-model | Parallel Folding — 어텐션과 MoE 층에 서로 다른 병렬 설정(예 어텐션 TP4, MoE ETP1·큰 EP) |
| node-limited-group-routing | parallelism-model | 전문가를 그룹(노드)으로 묶어 그룹 점수(상위2 합)로 상위 topk_groups 그룹만 남기고 그 안에서 top-k |
| parallelism-dim-ordering-bandwidth | parallelism-model | 4D 병렬 순서 [TP, CP, PP, DP(FSDP)] — 대역폭이 가장 필요한 축을 가장 안쪽(서버 안 NVLink)에 |
| pipeline-schedule-control-deps | parallelism-model | 파이프라인 병렬 조각(fragment)에 '먼저 실행해야 함' 비교자로 제어 의존을 넣고 위상 정렬로 1F1B 등 스케줄을 구현, 이후 제어 의존 제거 |
| pp-stage-layer-balancing | parallelism-model | PP 첫·마지막 스테이지에서 트랜스포머 층 하나씩 빼서 임베딩·출력층 메모리·계산 균형, 마이크로배치 수 N 을 스테이지 수와 무관하게 |
| redundant-expert-replication | parallelism-model | 부하 통계로 가장 무거운 논리 전문가를 반복 복제(최대 부하/복제수 최소화)해 물리 전문가 슬롯을 채운다 |
| ring-attention-sequence-parallel | parallelism-model | zigzag 링 어텐션 — 각 rank 가 앞·뒤 반쪽 블록을 가져 인과 부하를 맞추고 |
| rollout-dp-over-tp | parallelism-model | 롤아웃은 TP 를 줄이고 복제본(DP)을 늘려 처리량 우선, gpu_memory_utilization 0.5~0.7 |
| sequence-parallelism | parallelism-model | TP의 all-reduce를 reduce-scatter + all-gather로 쪼개 LayerNorm·dropout 구간 활성을 시퀀스 축으로 분할 |
| sharding-propagation-priority | parallelism-model | 분할 전파를 중첩 루프 계층(사용자 우선순위 반복 → 연산 우선순위(원소별·reshape 먼저 |
| shift-buffer-spmd-pipeline | parallelism-model | 파이프라인 단계 차원을 메시 축에 샤딩한 상태 버퍼를 매 반복 오른쪽 1칸 시프트(jnp.pad)+where 로 입력 주입 → 하나의 SPMD 루프로 PP |
| tensor-parallel-newton-schulz | parallelism-model | 텐서 병렬로 쪼갠 행렬의 직교화 — 분산 Frobenius 노름 all_reduce, duplicated/distributed 모드 |
| tensor-parallelism | parallelism-model | Linear 가중치를 열/행으로 나눠(Column/RowParallelLinear) GPU 간 all-reduce 한 번으로 MLP·어텐션 블록 분할 |
| ulysses-a2a-sequence-parallel | parallelism-model | Ulysses 시퀀스 병렬 — q/k/v 를 all-to-all 로 '시퀀스 분할→헤드 분할' 전환 후 로컬 어텐션 |
| vocab-parallel-cross-entropy | parallelism-model | 어휘 차원을 TP 랭크로 나눈 로짓에서 최대·합·정답 로짓만 all-reduce해 전체 로짓 gather 없이 CE 계산 |
| async-checkpoint-writer | postprocessing-reduction | 스레드풀 비동기 체크포인트 기록 + max_concurrent_gb로 동시 기록 샤드 용량 제한(호스트 메모리 폭주 방지) |
| async-metrics-bookkeeping | postprocessing-reduction | 지표를 GPU 텐서로 쌓아 두고 metrics_collect_interval |
| atomic-checkpoint-write | postprocessing-reduction | 체크포인트를 임시 파일에 쓰고 os.replace 로 교체, 최근 N 개만 유지 |
| background-lz4-stream-compression | postprocessing-reduction | 수집 스레드가 고정 프레임 단위로 LZ4 스트림 압축해 전송(호출 스레드와 분리) |
| c-extension-io-parser | postprocessing-reduction | 큰 CSV·삼각망(.tri) 파일 읽기를 C 확장으로 - 행 수를 먼저 세어 NumPy 배열을 한 번에 할당하고 열별로 채움 |
| case-property-cache | postprocessing-reduction | 실행 행렬 케이스별 상태(반복 수·완료 여부 등)를 CaseCache 에 메모해 수천 케이스 상태 조회 시 파일 재파싱 방지 |
| chunked-vocab-logsumexp | postprocessing-reduction | 큰 어휘 softmax 를 청크별 (sum, max) 후 재축약하는 2단 softmax_with_temperature |
| compute-io-overlap-async | postprocessing-reduction | GPU 계산은 비동기로 걸어 두고 그동안 호스트가 직전 결과를 디스크에 쓰기(출력 후처리를 계산 뒤로 숨김) |
| decimated-output-io | postprocessing-reduction | VTK 저장은 nsteps_save 마다, 재시작 파일은 nsteps_restart 마다 |
| device-callback-logging | postprocessing-reduction | jit 루프 안에서 jax.debug.callback 으로 지표만 호스트에 비동기 전달 |
| eval-generation-length-cap | postprocessing-reduction | 평가 생성 길이를 max_length·max_new_tokens 중 작은 값으로 제한 |
| fuse-small-pre-post-ops | postprocessing-reduction | Q-norm·Q-RoPE·어텐션·O-RoPE(켤레)·FP8 캐스트를 한 커널로 융합해 작은 전·후처리 커널 제거 |
| gpu-batched-rendering | postprocessing-reduction | 모든 env 의 카메라를 GPU 배치 렌더(SAPIEN 래스터)로 한 번에, 포즈는 GPU 인덱스로 연결 |
| gumbel-max-fused-sampling | postprocessing-reduction | temperature·min-P·범주 표본을 softmax 없이 로짓 한 번 훑기로 |
| headless-training-mode | postprocessing-reduction | headless=True 면 그림·창·입력 처리와 렌더·저장 헬퍼를 전부 no-op |
| incremental-kmp-stream-parse | postprocessing-reduction | 스트리밍 출력에서 구분자를 증분 KMP 로 청크 경계 넘어 매칭, 불완전 UTF-8 은 버퍼 — 앞 텍스트 재스캔 없음 |
| lazy-postprocessing-results | postprocessing-reduction | 출력·이벤트 상태를 시뮬 중 계산하지 않고 상태만 저장, 접근할 때 계산·캐시(LazySimResult) |
| masked-episode-stats | postprocessing-reduction | 에피소드 리턴·길이를 done 곱셈 마스크로 장치에서 누적(파이썬 콜백 없는 통계) |
| multi-tier-emergency-checkpoint | postprocessing-reduction | 자주 저장하는 로컬(호스트 RAM·로컬 디스크) 체크포인트와 드문 영구 저장 체크포인트를 분리, 장애 시 다른 슬라이스 복제본에서 복구 |
| output-variable-subset | postprocessing-reduction | track 옵션('all'/'default'/'none'/필드 튜플)으로 이력에 기록할 상태만 선택해 이력 배열 크기 축소 |
| packed-bitmask-logit-mask-kernel | postprocessing-reduction | 32비트 팩 비트마스크를 로짓에 제자리 적용 — 스레드당 128비트 묶음, 묶음이 전부 허용이면 건너뛰고 전부 금지면 -inf 묶음 하나로 써서 읽기도 생략 |
| persisted-per-stage-state-cache | postprocessing-reduction | 설계 파일에 기능별 결과·상태를 저장해 열 때 타임라인 재평가를 건너뜀, 공유 바디는 한 번만 저장, 크면 상태를 솎음 |
| persistent-output-buffers | postprocessing-reduction | 측정값을 지속적인 연속 출력 버퍼에 커밋해 반환 텐서 주소를 스텝·리셋 간 고정, 부분 리셋 때는 리셋된 env 측정만 갱신 |
| pipeline-process-split-tokenize-detokenize | postprocessing-reduction | 토큰화(HTTP 서버)·스케줄(라우터)·추론·디토큰화를 서로 다른 프로세스로 분리해 GIL 경합 없이 전·후처리를 추론과 겹침 |
| postprocess-in-graph | postprocessing-reduction | 박스 xywh→xyxy 변환·클래스 최대값(argmax)·점수 곱을 모델 그래프 안에 넣어 가속기에서 실행, 출력 텐서를 작게 |
| replica-parallel-save | postprocessing-reduction | 여러 장치에 복제된 샤드를 나눌 수 있는 축으로 복제본 수만큼 잘라 각 복제본이 조각 하나만 호스트로 옮겨 저장 |
| sampled-periodic-eval-set | postprocessing-reduction | 주기 평가는 시간 간격 아닌 스텝 간격, 전체 평가셋 대신 편향 없는 표본 — 평가 배치는 학습 배치 이상(활성값 저장 불필요) |
| separate-eval-job-from-checkpoints | postprocessing-reduction | 평가를 학습 잡 안(EveryNSteps) 또는 별도 잡(StandaloneEveryCheckpoint: 새 체크포인트마다 |
| sequential-loop-cpu-fallback | postprocessing-reduction | 재귀(y[t]가 y[t-1]에 의존) 예측은 작은 벡터 연산이라 GPU 런치 오버헤드가 지배 → 입력을 한 번에 CPU 로 옮겨 NumPy 로 돌리고 결과만… |
| single-consumer-history-queue | postprocessing-reduction | 실행 이력 항목을 무한 큐에 넣고 소비자 스레드 하나가 플러그인·파일 기록을 처리 |
| single-step-history-storage | postprocessing-reduction | SMC 중간 세대 기록을 버리고 마지막 세대만 메모리에 유지 |
| sorting-free-sampling | postprocessing-reduction | Top-K/Top-P 샘플링을 정렬 없이 — 균등 난수 역CDF 샘플 후 두 피벗 이분으로 거부·재시도(블록 스캔·리덕션) |
| step-continuation-skip-stage | postprocessing-reduction | persistent batch 에서 관측용 mjSTAGE_VEL 계산을 다음 스텝 전반부로 재사용(mj_step2 로 이어하기) — 결과가 전체 스텝과 같을 때만 |
| throttled-solver-callback-strict-fail | postprocessing-reduction | 반복 콜백은 반복 수만 세고 표시는 제한, 끝나면 비유한·미수렴·breakdown 을 예외로 올림 |
| tiered-result-archiving | postprocessing-reduction | 결과 정리를 clean(재시작 파일 등 일부) / archive(그룹·폴더 tar 후 원본 삭제) / skeleton(최소만 남김) 단계로 나눈 보관 정책 |
| time-and-step-checkpoint-policy | postprocessing-reduction | 최소 시간 간격(save_interval) 임시 체크포인트 + 스텝 정책 영구 체크포인트를 함께, 오래된 임시본 삭제 |
| version-stamped-derived-cache | postprocessing-reduction | 파생 속성 값을 (소유자, 데이터, 버전) 캐시로 객체에 붙여두고, 하위 속성이 바뀔 때 속성 전역 버전만 올려 다음 조회 때 버전 불일치면 재계산 |
| worker-columnar-transfer | postprocessing-reduction | 로그 파싱을 워커 스레드로, 결과를 필드별 Float64Array 열로 만들어 transfer(무복사) 반환 |
| zero-copy-serialization | postprocessing-reduction | 대부분 텐서를 pickle 없이 원시 바이트(memoryview)로 직렬화 |
| amp-dtype-per-device | precision | 저정밀 LayerNorm — autocast 끄고 입력을 bf16/fp16 로 내려 LayerNorm 실행(융합 커널과 같은 처리량) |
| amp-gradscaler-optional | precision | 선택적 AMP(autocast+GradScaler), 스케일러 상태로 클리핑 전 unscale |
| bf16-obs-storage | precision | 관측을 bf16 으로 저장(상위 16비트 절단), AVX2 로 8개씩 변환 |
| compensated-state-accumulation | precision | madder — Kahan 보상 곱셈-덧셈(오차 항 e 를 따로 누적), NEON badder 변형 |
| deviation-storage-fp32 | precision | 값을 기준값과의 편차로 저장해 FP32 유효숫자 보존(f_q − w_q, T − T0) |
| eigenvalue-shift-regularization | precision | 랭크 결손 행렬은 최소 고유값만큼 이동 후 epsilon 더해 역근(큰 고유값에 epsilon 흡수 방지) |
| eigh-fp64-fallback | precision | eigh 실패 시에만 fp64 로 재시도 |
| estrin-polynomial | precision | 고차 다항식을 Horner 대신 Estrin 방식(2의 거듭제곱 부분 트리) 으로 평가해 FMA 의존 사슬 단축 |
| exp2-polynomial-emulation | precision | FA4 — exp2 일부를 MUFU 대신 FMA 다항식으로 계산해 SFU 병목 분산(ex2_emu_freq) |
| exp2-softmax-decomposition | precision | softmax를 max 감산 → x/ln2 → exp2 → 합 역수 곱으로 분해(가속기 기본 연산에 맞춤) |
| fast-math-module-option | precision | 모듈 단위 fast_math·max_unroll·mode(release/debug) 옵션 |
| fixed-point-bfp-math | precision | 물리량별 소수 비트(FRAC) 정한 int32 고정소수점(BFP) 연산 |
| fp32-grad-reduce | precision | 마이크로배치 간 기울기 누적과 FSDP reduce-scatter 를 FP32 로 |
| fp32-lm-head-rl-precision | precision | RL 에서 학습·추론 토큰 확률 불일치를 LM 출력층 FP32 로 해결 |
| fp64-accumulator-fp32-terms | precision | 항 계산은 float32, 원자 누적기만 float64 — 실행 간 기울기 퍼짐 5.1e-6 → 1.5e-14 로 IPOPT 선탐색 정체 제거 |
| fused-broadcast-muladd | precision | @muladd + @.. 융합 브로드캐스트로 단계 갱신 한 루프·FMA |
| halving-add-fast-aggregation | precision | fast-aggregation — int8 부분합을 vrhaddq_s8(반올림 반값 덧셈) 로 트리 합산해 넓히기(widen) 없이 누적 |
| log-sum-exp-weights | precision | 로그 영역 가중치와 log-sum-exp |
| matmul-precision-scoped | precision | 연산별 fp32 matmul 정밀도 범위 지정 — 고유값 민감 연산은 highest, 누적은 high(TF32), NS 는 bf16 |
| ozaki-int8-fp64-emulation | precision | Ozaki-I — FP64 행렬을 행/열 지수 정렬 후 INT8 조각으로 나눠 INT8 텐서코어 곱 + 오차 없는 변환으로 FP64 복원 |
| pairwise-chunked-accumulation | precision | k 축을 CHUNK 단위로 누산한 부분합을 스택에 쌓고 룰러 함수(bsr(step & -step)) 횟수만큼 병합 — 이진 트리 합산으로 오차가 O(log k) |
| polyfit-approx-function | precision | 비싼 함수를 구간 다항식 근사로 코드 생성 |
| power-of-two-scale-bit-trick | precision | FP8 스케일을 2의 거듭제곱(UE8M0)으로 — log2 올림을 지수 비트 추출+가수 비영 검사, 2^n 을 (n+127)<<23 재해석으로 계산 |
| quaternion-norm-control | precision | 비단위 쿼터니언 적분용 정규화 제어 항 c_q |
| reciprocal-newton-raphson | precision | vrcp14pd 근사 역수 + FMA Newton-Raphson 1회로 필요한 정밀도만큼만 나눗셈 |
| scaled-eps-jitter | precision | (10+n)·eps 대각 지터를 항상 더해 Cholesky 안정화 |
| square-root-qr-covariance | precision | 공분산을 직접 더하지 않고 제곱근 인자 QR 로 합·조건부 역전(수치 안정) |
| switchable-matrix-precision | precision | 조밀 행렬 정밀도 FP64/FP32 전역 전환(sgetrf 로 메모리·시간 절감) |
| ulp-accuracy-tiers | precision | 같은 함수를 xsinf_u1(1.0 ULP, double-float 연산) / xsinf |
| adaptive-token-mask-cache | preprocessing-reduction | 문법 컴파일 시 파서 상태별로 문맥 무관하게 정해지는 수락·거부 토큰을 미리 계산(작은 쪽만 저장 또는 비트셋), 디코드 때는 문맥 의존 '불확실' 토큰만 검사 |
| aligned-binary-tensor-format | preprocessing-reduction | 64B 배수로 정렬된 이진 텐서 청크(tenbin)로 저장해 디코딩 없이 mmap·RDMA 로 바로 사용 |
| alternating-flip-augmentation | preprocessing-reduction | 무작위 뒤집기 대신 첫 에폭 무작위 후 홀수 에폭마다 전체 반전(교대 뒤집기) |
| cache-deterministic-prefix-offline | preprocessing-reduction | 전처리 파이프라인에 placeholder 를 두고 그 앞(결정적) 단계 결과를 오프라인 캐시, 뒤(확률적 증강)는 학습 중 |
| cheap-feasibility-precheck | preprocessing-reduction | 외부 공력 해석(XFOIL/MSES) 전에 자기교차·최소 곡률반경·최대 두께·특정 지점 두께·최소 면적·포함 점 검사로 무효 형상을 걸러 비싼 평가 생략 |
| compiled-index-builder | preprocessing-reduction | 문서→샘플 인덱스(build_sample_idx)와 데이터셋 혼합 인덱스를 pybind C++로 생성, 결과를 .npy로 캐시 |
| content-hash-solve-cache | preprocessing-reduction | 비싼 계산(코드 셀 실행·Sass 컴파일·노트북 필터) 결과를 입력 내용 해시와 함께 저장하고, 해시가 같으면 재계산 없이 저장본 사용 |
| convert-once-columnar-cache | preprocessing-reduction | 원본(CSV·엑셀 등)을 한 번 Parquet 로 변환, 있으면 건너뜀, 압축은 lz4(속도)/zstd(크기) 선택 |
| dataloader-init-fast-path | preprocessing-reduction | 인덱스 캐시를 공유 경로에 미리 만들고 fast_cache_load로 파일 존재 검사·랭크 간 배리어 생략 |
| disable-gc-during-import | preprocessing-reduction | 최상위 import 동안 gc 끄기(SeqIO 등 import 부작용 많을 때 기동 수 분 절약) |
| distill-io-cache | preprocessing-reduction | 같은 입력·파라미터로 distill 을 다시 부르면 저장해 둔 입출력 numpy 를 재사용해 블록 재실행을 생략 |
| fixed-k-heap-observation | preprocessing-reduction | 도로 요소 중 최근접 K개만 크기 K 최대 힙으로 골라(정렬 없음) 고정 크기 관측, 모자라면 0 패딩 |
| fp8-weight-cast-cache-microbatch | preprocessing-reduction | 기울기 누적 마이크로배치 중 첫 마이크로배치에서만 가중치를 FP8 로 양자화하고 나머지는 캐시 재사용(is_first_microbatch) |
| full-batch-no-dataloader | preprocessing-reduction | 미니배치 없을 때 데이터 전체를 한 배치로 미리 만들어 매 에폭 재사용(분산 시 랭크별 분할) |
| gpu-offload-preprocessing | preprocessing-reduction | 이미지 디코딩·리사이즈·자르기·정규화·증강을 CPU 에서 GPU 연산자로 옮김(혼합 백엔드 디코더) |
| gpu-resident-dataset-augmentation | preprocessing-reduction | 데이터셋 전체를 GPU 에 uint8 로 올리고 뒤집기·이동·컷아웃을 배치 텐서 마스크 연산으로(DataLoader·CPU 워커 없음) |
| gpudirect-storage-read | preprocessing-reduction | cuFile(GPUDirect Storage)로 파일을 CPU 바운스 없이 GPU 메모리로 직접 DMA, 미지원 시 핀 바운스 버퍼 호환 모드 |
| greedy-knapsack-packing-bisect | preprocessing-reduction | 전처리에서 길이 정렬 후 이분 탐색으로 남은 용량에 맞는 가장 긴 샘플을 골라 채우는 그리디 냅색 패킹 |
| input-pipeline-profile-checklist | preprocessing-reduction | 입력 병목 점검표 — 데이터 비동거 IO, 비싼 온라인 전처리(오프라인 1회로), 메트릭 동기화가 prefetch 를 막는 숨은 장벽, 쓰지 않는 특성 조기 제거 |
| jit-compiled-data-pipeline | preprocessing-reduction | 전처리 연산들을 Numba njit(nogil=True, fastmath, parallel prange)로 컴파일해 GIL 없는 스레드에서 배치 단위 실행 |
| lookup-table-normalize | preprocessing-reduction | uint8 픽셀 정규화·dtype 변환을 256x채널 조회표 한 번 접근으로(CPU njit / GPU ElementwiseKernel) |
| narrow-dtype-h2d-widen-on-gpu | preprocessing-reduction | input_ids 를 좁은 정수형으로 보내고 GPU 에서 int64 로 변환 — PCIe 전송량 축소 |
| offline-pretokenize-shuffle-shards | preprocessing-reduction | 토큰화·셔플·고정 길이 패킹을 학습 전에 Ray 로 끝내 tar 샤드로 저장, 학습 루프는 읽기만 |
| offline-sequence-packing | preprocessing-reduction | 1000 개 묶음마다 binpacking.to_constant_volume 로 고정 길이 상자에 채우고, 패킹을 여러 프로세스 워커로 병렬 실행 |
| on-gpu-data-generation | preprocessing-reduction | 학습 샘플(PDE 해)을 Warp 커널로 GPU에서 즉석 생성 — 디스크 I/O·CPU 전처리 없음 |
| operator-fusion-map-chain | preprocessing-reduction | 연속된 호환 map 연산자를 한 작업으로 융합해 중간 블록 직렬화·객체 저장소 왕복을 없앰 |
| per-stage-concurrency-pipeline | preprocessing-reduction | 워커 프로세스마다 전체 파이프라인을 도는 대신 단계별로 동시성을 따로 주는 스레드 비동기 파이프라인, 배치는 맨 끝에서 |
| precompiled-binary-thermo-db | preprocessing-reduction | 2000종 이상의 ASCII 열역학·수송 물성 입력(thermo.inp |
| precompute-once-augment-cache | preprocessing-reduction | 정규화·뒤집기·반사 패딩을 첫 에폭에 한 번만 계산해 캐시, 이후 에폭은 잘라내기만 |
| precomputed-teacher-cache | preprocessing-reduction | 초안(학생) 학습에 필요한 타깃(교사) 은닉상태·출력을 오프라인으로 한 번 계산해 샤드+인덱스(mmap) 로 저장 — 학습 스텝에서 교사 forward 제거 |
| prefix-bit-bucket-shuffle | preprocessing-reduction | 정렬을 키 접두 비트로 버킷 셔플 → 파티션 안 정렬 2단계로 나눔(전역 비교 없음) |
| pregenerated-task-bank | preprocessing-reduction | 수백만 과제를 미리 생성해 압축 저장, 학습 때는 장치 배열 인덱싱으로 샘플 |
| preprocess-normalize-in-model | preprocessing-reduction | 보정·추론 전처리 체인(resize, div 255, BGR2RGB, transpose, expandDim)을 컴파일 설정에 선언 |
| preprocess-two-stage-index | preprocessing-reduction | 1단계(SIMD) 에서 구조 문자 위치 색인만 만들고 2단계에서 색인을 따라 해석, ondemand 는 필요한 필드만 지연 파싱 |
| preprocessing-result-cache | preprocessing-reduction | @tensor_cache 로 같은 cu_seqlens 에 대한 청크 인덱스·오프셋 전처리 결과를 재사용(레이어마다 재계산 안 함) |
| pretokenized-memmap-dataset | preprocessing-reduction | MMapIndexedDataset — .bin 토큰 + .idx 오프셋을 np.memmap |
| proxy-model-hard-example-selection | preprocessing-reduction | 작은 대리모델로 배치 손실 상위 절반만 골라 큰 모델 학습(대리모델은 4스텝에 1번만 역전파) |
| regex-validated-bulk-numeric-parse | preprocessing-reduction | 정규식으로 숫자 블록만 검증한 뒤 np.fromstring/np.frombuffer 로 일괄 변환 |
| scan-over-classes-mask-composite | preprocessing-reduction | 픽셀 렌더를 블록 종류마다 (index == k) 마스크 × 텍스처를 lax.scan 으로 누적 합성 |
| segment-parallel-tokenization | preprocessing-reduction | 특수 토큰 바이트 구간을 기록해 두고 그 사이 평문 구간을 added vocab 없는 토크나이저로 encode_batch_fast 병렬 인코딩 |
| sequence-packing-fixed-shape | preprocessing-reduction | 문서를 이어 붙여 고정 길이 청크로 잘라 매 스텝 같은 형상(패딩 마스크 불필요) |
| shard-to-learner-in-actor | preprocessing-reduction | 액터 스레드가 궤적을 학습 장치 수로 split 해 device_put_sharded 까지 끝낸 뒤 넘김(학습자 전처리 0) |
| shared-prep-once-broadcast | preprocessing-reduction | 모든 면이 공유하는 전처리(모서리 샘플링·크기장·시딩 |
| shm-ipc-zero-copy | preprocessing-reduction | 다중 프로세스 워커 결과 배열을 공유 메모리에 써서 이름만 큐로 넘김(pickle 복사 제거) |
| streaming-cache-quick-start | preprocessing-reduction | 토큰화 결과를 TensorStore(Zarr) 열 저장 캐시(data+offsets JaggedArray)로 쓰면서 동시에 읽어 캐시 구축 중에도 학습 시작 |
| topk-filter-observation | preprocessing-reduction | 거리 계산 후 lax.top_k 로 최근접 도로점 K개만 남김(무효점은 inf) |
| versioned-table-cache | preprocessing-reduction | 생성한 표를 msgpack+zlib로 디스크 캐시, 해상도 바뀌면 자동 재생성 |
| vocab-as-hot-cache | preprocessing-reduction | BPE 결과 LRU 캐시(RwLock) 대신 어휘 테이블 조회 자체를 캐시로 — 조각이 통째 토큰이면 즉시 반환 |
| active-set-species-pruning | problem-structure | 몰분율이 임계(-log tolMoles) 아래인 미량종을 반복 중 계에서 제거해 행렬 축소 |
| acv-multifidelity-allocation | problem-structure | 근사 제어변량(ACV)·MLMC·MFMC — 모델 비용·공분산으로 고/저충실도 표본 수를 예산 하 분산 최소화로 배분 |
| agglomerated-multipole-interaction | problem-structure | 격자 응집 계층을 내려가며 충분히 먼 루프는 거친 레벨 하나로 영향 계산(AGMP) |
| algebraic-invariant-instead-of-search | problem-structure | 바둑 활로(단수) 판정을 BFS 대신 '의사 활로 수·인덱스 합·인덱스 제곱합' 불변량 등식으로 |
| analytic-sparse-partials | problem-structure | 희소 편미분 패턴(rows/cols) 사전 선언 + 중복 인덱스 제거 |
| biobjective-sorted-sweep | problem-structure | 2목적은 사전식 정렬 후 두 번째 목적 최소값 스윕으로 전선 배정 |
| block-triangular-decomposition | problem-structure | Dulmage-Mendelsohn·블록 삼각화로 방정식계를 강연결 성분으로 나눠 작은 블록부터 순차 풀이 |
| cholesky-gls-likelihood | problem-structure | 상관행렬 촐레스키 한 번 + 삼각 풀이·경제형 QR 로 축약 우도 계산, 조건수 검사 |
| compact-basis-design-space | problem-structure | 전방 탐색으로 고른 소수 기준형상 가중합으로 설계공간 차원 축소 |
| compliance-regularization | problem-structure | 강체 구속(질량 없는 막대)을 강성 있는 컴플라이언스로 바꿔 DAE 특이성 회피 |
| compute-where-active | problem-structure | 와도가 있는 곳에만 계산 요소(라그랑주 입자) 배치 |
| constant-kkt-prefactor | problem-structure | KKT 행렬이 설계변수와 무관하면 설정 시 한 번 역행렬, 이후 matvec 한 번으로 내부 문제 풀이(뉴턴 0회) |
| decoupled-two-stage-trim | problem-structure | 종축 힘·모멘트 2x2 CppAD 뉴턴(1단계)과 추력 1D 이분 탐색(2단계)으로 트림 문제를 차원 분해 |
| dependency-tracked-cache | problem-structure | 계산 결과마다 out_of_date 플래그·serial 번호, 상류 변경 시 하류만 무효화(지연 재계산) |
| discrete-kernel-transform | problem-structure | 정수·범주 변수를 커널 안에서 반올림·원핫 변환 |
| equation-oriented-simultaneous-solve | problem-structure | 중첩 반복 대신 방정식 전체 동시 풀이 |
| error-indicator-adaptive-refinement | problem-structure | 유동 지표 × 셀 길이(V^(1/3))로 세분화 대상 선택 — 계산 자원을 필요한 곳에만 |
| exact-hessian-injection-qp | problem-structure | 이차 목적·선형 제약이면 라그랑주 헤시안=2W를 직접 넣어 AD 스윕 없이 뉴턴 1회 수렴 |
| explicit-equality-flags | problem-structure | 제약마다 등식 여부 리스트를 솔버에 넘겨 구조 감지 돕기 |
| goal-oriented-adjoint-adaptation | problem-structure | 수반(adjoint) 기반 목표 지향 메시 적응(관심 출력 오차에 기여하는 곳만 세분화) |
| grammar-prior-action-masking | problem-structure | 물리 단위·길이·중첩·관계 사전을 행동 확률 마스크로 적용해 무효 후보 생성 차단 |
| greedy-balanced-bin-packing | problem-structure | 무게 내림차순 정렬 후 '아직 자리가 남은 가장 가벼운 팩'에 넣는 개수 고정 탐욕 포장(LPT)으로 그룹→노드, 복제본→GPU 배치 |
| hard-constraint-reparam | problem-structure | 초기·경계조건을 출력 재매개화(u0 + (1-e^{-(t-t0)})·N)로 정확히 만족시켜 조건 손실 제거 |
| hierarchical-x-correction-imputation | problem-structure | 계층 설계벡터를 유효값으로 보정하고 비활성 변수 대체해 중복 평가 제거 |
| hoist-geometry-invariant-aic | problem-structure | 형상이 고정이면 영향계수 행렬(AIC)을 조건 축에서 한 번만 계산하고, 우변만 조건마다 matvec |
| imputation-ratio-encoding-metric | problem-structure | 설계벡터 낭비율(imputation ratio)·거리 상관으로 인코딩 품질 채점 |
| incremental-distance-update | problem-structure | 지역 탐색에서 바뀐 좌표만으로 거리 행렬 증분 갱신 |
| integer-epsilon-strict-bound | problem-structure | 정수 목적의 강부등식을 ε=1 로 바꾸고 nadir+1 로 상한 |
| kinematic-tree-sparsity | problem-structure | 운동학 트리 희소성(부모 배열·서브트리 크기)으로 관성행렬 분해·곱 비용 축소 |
| kronecker-ssm-factorisation | problem-structure | 상태공간 공분산을 isotropic(스칼라×공유 행렬)·blockdiag(차원별 블록 vmap)·matfree 로 분해 |
| ks-constraint-aggregation | problem-structure | 다수 제약을 오버플로 안전 Kreisselmeier-Steinhauser 매끄러운 최대로 집계 |
| large-island-split-batching | problem-structure | 큰 섬의 제약을 물체를 공유하지 않는 split(색)들로 나누고 |
| linear-constraint-separation | problem-structure | 선형 제약을 사용자 함수에서 빼고 상수 야코비안으로 |
| linear-problem-matrix-operator | problem-structure | 선형 PDE 는 du/dt=Au+b 를 미리 조립해 MatrixOperator 로(우변 함수 호출 제거) |
| mass-splitting-reference-count | problem-structure | 물체가 활성 슬랩 몇 개에 참여하는지 비트맵 popc 로 세어 질량을 나눠(Jacobi식 평균) 병렬 갱신 |
| min-discrete-dt-as-max-step | problem-structure | 이산 하위시스템 최소 dt 를 연속 적분기의 max_step 으로 |
| minimum-snap-linear-solve | problem-structure | 구간 다항식(8계수) 경계조건을 선형계 A c = b 하나로 모아 최소 제곱으로 풀이 |
| minvo-hull-spline-constraints | problem-structure | B-spline 제어점을 MINVO 기저로 바꿔 속도·가속도 제약을 볼록 껍질 꼭짓점 몇 개로 표현 |
| mirror-symmetry-panel-halving | problem-structure | X-Z 평면 대칭 경상(symmetric=True)으로 종축 해석 시 패널 수를 절반으로 줄여 AIC 조립 4배·LU 분해 8배 절감 |
| multifidelity-sample-allocation | problem-structure | 모델 비용·상관으로 충실도별 표본 수를 최적 배분(MFMC 닫힌 꼴) |
| num-nodes-diagonal-partials | problem-structure | ODE 컴포넌트를 num_nodes 축으로 벡터화하고 부분미분을 rows=cols=arange(nn) 대각 희소로 선언 |
| partition-of-unity-localization | problem-structure | 전역 RBF 보간을 겹치는 지역 클러스터로 분할(분할단위) 후 가중 합성 |
| patch-whitening-init | problem-structure | 첫 conv 를 훈련 이미지 패치 공분산의 고유분해로 초기화(±고유벡터/√λ)하고 가중치 고정 |
| per-island-parallel-solve | problem-structure | 접촉으로 연결된 섬(island)을 찾아 섬별로 제약 풀이를 스레드풀에 분배 |
| pseudospectral-mission-discretization | problem-structure | 체비쇼프 미분·적분 행렬로 구간 전체를 대수 방정식화 |
| qr-reorthonormalized-lyapunov | problem-structure | 접선 공간을 매 스텝 QR 로 재직교화하고 R 대각 로그 누적(리아푸노프 스펙트럼) |
| recovery-traffic-spread-chain-placement | problem-structure | 체인 테이블을 균형 불완전 블록 설계(BIBD)로 짜 SSD 하나가 죽어도 그 읽기 트래픽이 나머지 모든 SSD에 1/(n-1)씩 퍼지게(정수계획으로 풂) |
| reduced-element-space-newton | problem-structure | 기체 화학종 변수를 해석적으로 소거해 뉴턴 선형계 크기를 화학종 수 |
| replicate-global-parameter-per-stage | problem-structure | 전역 변수(최종 시간 T)를 단계마다 복제하고 T_{k+1}=T_k 등식으로 묶기 |
| run-length-dedup-compute | problem-structure | 같은 필드점이 긴 연속 구간으로 반복되면 구간별로 한 번 계산 후 확장(4096 광선 이상, 평균 구간 64 이상) |
| scc-block-nonlinear-solve | problem-structure | 비선형계를 강연결성분(SCC) 블록으로 쪼개 순차 풀이 |
| semilinear-split-codegen | problem-structure | RHS 를 선형 A·x + 2차 xᵀBx + 나머지 C 로 분해해 IMEX/분할 적분기에 넘김 |
| separable-fft-tridiagonal-poisson | problem-structure | 분리 가능한 Poisson 연산자를 수평 FFT + 수직 3중대각(Thomas, lax.scan)으로 직접 풀이 |
| separable-lowrank-covariance | problem-structure | 대각(sep-CMA)·저랭크(VD/VkD) 공분산으로 선형 시간 |
| sequential-variable-split | problem-structure | 표본 위치는 무작위 시험, 확률 가중만 최적화(순차) vs 공동 최적화 선택 |
| smooth-surrogate-functions | problem-structure | max/min/abs 를 hardness 조절 softmax 류로 매끈하게 |
| sparse-jacobian-wrt | problem-structure | 제약별 의존 변수(wrt)와 고정 희소 패턴으로 야코비안 조립 |
| sparse-partials-kron | problem-structure | 미분 행렬 D 와 상태 크기 단위행렬의 크로네커 곱으로 결함(defect) 희소 Jacobian 상수 선언 |
| sparse-variational-ode-compaction | problem-structure | 상태천이행렬 Φ·B_d·C_d 의 구조적 비영 원소만 변분 방정식에 넣어 적분 |
| spline-policy-parameterization | problem-structure | 제어열을 스플라인 knot(num_spline_points)으로 매개화해 탐색 차원 축소 |
| stagewise-variable-ordering-for-structure-detection | problem-structure | 결정변수를 단계 순서(X_k, T_k, U_k)로 끼워 넣어 OCP 블록 구조를 자동 감지시키기 |
| steady-state-gain-precompute | problem-structure | 정상상태 칼만 이득을 DARE로 한 번 풀어 고정 이득으로 사용 |
| structural-tearing-alias-elimination | problem-structure | 구조 변환(별칭 제거·tearing·지표 축소)으로 미지수 수를 줄인 뒤 코드 생성 |
| structure-exploiting-gpu-modeler | problem-structure | 반복되는 지지점 구조를 ExaModels 로 넘겨 모델·AD 시간 단축, MadNLPGPU 로 GPU 풀이 |
| svd-identifiability-truncation | problem-structure | Jacobian SVD 로 조건수·약식별 방향을 찾아 공분산을 잘라내고 경고 |
| symbolic-lu-inlined | problem-structure | 질량행렬 선형계 M x = F 를 기호 LU 로 풀어 C 코드에 펼침(매 스텝 수치 solve 제거) |
| symmetric-pair-flux-halving | problem-structure | 대칭 2점 플럭스로 절반만 계산 + 대각 생략 |
| symmetry-in-kernel | problem-structure | 대칭 경계를 거울상 평가점으로 커널 안에서 처리(반쪽 격자만 저장) |
| time-resolution-quantization | problem-structure | 미래 자원 지도를 60 s 해상도로 양자화 |
| tlsq-denoising | problem-structure | 전체 최소제곱(TLSQ) 투영으로 잡음 편향 제거 |
| tridiagonal-state-parametrization | problem-structure | A 를 삼중대각(modal) 형태로 파라미터화해 변수 수 축소 |
| union-by-min-label | problem-structure | 돌을 놓을 때 인접 아군 체인 id 들을 최소 id 로 한 번에 재라벨(증분 union) — 매 스텝 연결 성분 재계산 없음 |
| unit-rhs-superposition | problem-structure | 단위 우변 6개만 풀고 비행 조건마다 선형 결합 |
| weak-form-integration-by-parts | problem-structure | 시험함수 적분+부분적분으로 미분을 시험함수에 옮겨 잡음 데이터 미분 회피 |
| accuracy-driven-int8-quantization | quantization | 정확도 기준 자동 튜닝 INT8 양자화(Intel Neural Compressor, QDQ) |
| activation-int8-dot | quantization | 활성값을 블록(32개)마다 즉석 int8 양자화(q8_1 = 스케일 d 와 d*합)한 뒤 양자화 가중치와 정수 내적(dp4a, int8 MMA, vdotq) |
| additive-codebook-quantization | quantization | 가중치 묶음(in_group 8)을 M개 코드북 항목의 합으로 표현하고 코드는 빔서치로(가중치 MSE 또는 XᵀX 가중 활성 MSE) 최적화 |
| awq-activation-aware-scale-search | quantization | AWQ — 채널 스케일 s = x_mean^r / w_mean^(1-r) 를 r 격자(기본 20점)로 탐색 |
| calibration-absmax-hooks | quantization | max 보정기로 축별 amax 를 배치마다 누적 최대(torch.max)하고 448/amax 로 E4M3 가짜양자화, 단일·축별 CUDA 확장 분기 |
| calibration-range-method-choice | quantization | 활성 범위 보정을 ema(기본)·minmax·iqr(25–75분위, 이상치 강건) 중 선택, 대표 데이터·개수 조절 |
| computed-codebook-decode | quantization | 트렐리스 양자화 코드북 값을 메모리 표 대신 정수 곱셈 해시 + LOP3(fp16 비트 패턴) 또는 dp4a 바이트합으로 3명령 안에 계산 |
| double-quant-absmax | quantization | 블록 스케일(absmax)을 다시 8비트로 양자화(이중 양자화) + offset |
| fixed-point-requantization | quantization | int32 누산 → (행 오프셋×B zero-point |
| hadamard-rotation-incoherence | quantization | 직교(무작위 아다마르) 회전으로 은닉 상태의 이상치를 퍼뜨려 저비트 양자화 오차를 줄임 — 오프라인 회전은 가중치에 흡수, 일부는 온라인 FWHT |
| hessian-obs-error-compensation | quantization | 층별 Hessian(2XX^T) 역행렬의 상삼각 Cholesky 인자로 열 단위 양자화·가지치기 후 남은 열에 오차 보정(OBS), 128열 블록 지연 갱신 |
| hqq-zero-point-shrinkage | quantization | HQQ — 보정 데이터 없이 영점(zero)을 lp(p<1) 노름 축소 연산자 기반 반이차 교대 최적화로 20회 갱신, β 를 κ 배씩 키움 |
| int4-nibble-shift-unpack | quantization | 부호 있는 int4 쌍을 'shl |
| int8-block-quantized-spmv | quantization | 블록 행렬 행마다 스케일(uint8)+int8 값으로 양자화해 SpMV 대역폭 절감, CPU와 같은 인코딩 함수 공유 |
| int8-dot-instructions | quantization | AVX2/AVX-512: vpmaddubsw(u8×s8→s16 쌍합) + vpmaddwd(×1 로 s32 확장) + vpaddd |
| lattice-vector-codebook | quantization | E8 격자(+1/4 이동) 기반 8차원 벡터 코드북 — 절댓값 256개만 저장하고 부호 7비트·패리티는 비트 연산으로 복원(2^16 코드를 1KB 테이블로) |
| layerwise-error-hybrid-quant | quantization | 층별 전체/단독 양자화 오차(코사인·유클리드)를 출력하고 오차 큰 층만 고정밀로 지정하는 2단계 혼합 양자화 |
| learned-rounding-hard-sigmoid | quantization | 반올림 방향(floor+p)을 학습 가능한 p=clamp(sigmoid(v)(ζ-γ)+γ,0,1) 로 두고 평가 때 p>0.5 로 굳힘(AdaRound) |
| lop3-magic-number-dequant | quantization | uint8→fp16 은 __byte_perm 으로 0x64 지수 바이트를 붙이고 1024 빼기 |
| lossless-fp4-to-fp8-requant | quantization | (1x32) FP4 E2M1 블록을 (32x32) FP8 E4M3 블록으로 정보 손실 없이 재양자화(역전파의 전치 레이아웃용) |
| native-int8-train-serve | quantization | 가중치·활성·KV 를 int8 로 처음부터 학습해 학습-서빙 정밀도 일치 |
| nf4-blockwise-quant | quantization | 정규분포 분위수 4비트 코드북(NF4) 블록별 absmax 양자화 |
| partial-high-precision-layers | quantization | 대부분 int8, 민감한 일부 층(기본 10%)만 int16/fp16으로 남기는 Lite-MP 혼합 정밀 |
| per-op-quant-recipe | quantization | 연산자 종류별로 다른 양자화(임베딩 int4 채널, FC int8 동적, Conv 가중치 전용, FC 블록32 int4 OCTAV) 조합 레시피 |
| per-token-per-channel-absmax-scaling | quantization | 활성은 토큰별(행), 가중치는 출력 채널별 absmax 대칭 스케일 — INT8 GEMM 바깥에서 행·열 스케일로 복원 |
| per-warp-quant-granularity | quantization | 양자화 스케일을 MMA 조각 소유 단위(워프·스레드)로 잡아 역양자화를 레지스터에서 바로 |
| post-quant-finetune-continuous-params | quantization | 양자화로 고정된 코드 외의 연속 파라미터(부호 벡터·스케일·정규화)를 층 단위 → 종단 순으로 미세조정해 층간 상호작용 보정 |
| pow2-hw-aligned-fp8-scale | quantization | FP8 스케일을 2^ceil(log2 s) 또는 장치가 지원하는 고정 스케일 집합(16^k 등)으로 올림해 스케일 곱을 지수 비트 조정으로 대체 |
| progressive-two-level-quant | quantization | 2단계 양자화 — 가중치를 먼저 채널별 FP 스케일로 INT8, 다시 그룹별 INT8 스케일·영점으로 UINT4 |
| quantization-aware-training-fake-quant | quantization | QAT — 학습 중 가중치(그룹별)·활성(토큰별)을 가짜 양자화(양자화→역양자화)하고 기울기는 직선 통과로 흘려 배포 시 정수 모델과 수치 일치 |
| quantize-during-pack | quantization | LHS(활성) 를 행마다 동적 int8 양자화하면서 동시에 커널용 블록 배치로 패킹(kai_lhs_quant_pack_qai8dxp_f32) |
| runtime-stats-to-parameter-scale | quantization | QAT 첫 N 스텝은 활성값 통계를 모멘텀 이동평균 버퍼에 모으고 N 스텝 뒤 학습 가능한 스케일 파라미터로 제자리 초기화 |
| sensitivity-mixed-bit-recipe | quantization | 층별 단독 압축 시 종단 PSNR을 측정해 임계값을 넘는 가장 낮은 비트를 고르는 혼합 비트 레시피 |
| sensitivity-weighted-kmeans-palettization | quantization | 보정 데이터 기울기 제곱(Fisher 근사)으로 가중치 민감도를 재 가중 k-means 팔레트(LUT) 생성 |
| shift-free-lowbit-dequant-dot | quantization | 입력을 1/4·1/16·1/64로 미리 나눠 두고 가중치 바이트를 마스크만 해서 곱 — 비트 시프트 제거, 영점은 sum(x)·bias로 사후 보정 |
| smooth-k-int8-attention | quantization | K 에서 시퀀스 평균을 빼 이상치(채널 편향)를 제거한 뒤 INT8 양자화 — softmax 의 행 이동 불변성으로 결과 동일, LSE 만 보정 |
| smoothquant-outlier-migration | quantization | 활성 이상치를 채널 스케일로 가중치에 옮기는 동등 변환(앞 LayerNorm 에 접어 넣어 실행 비용 0) |
| straight-through-pv-tuning | quantization | PV-tuning — 연속 파라미터(코드북·스케일)는 역전파, 이산 코드는 역양자화 가중치의 갱신 방향으로 빔서치 재할당(직선 통과 추정과 혼합 가능) |
| swar-register-level-dequant | quantization | uint32 한 개에 바이트 4개를 담아 마스크(0x0F0F0F0F)·시프트로 니블을 펴고 |
| vnni-dot-product | quantization | VNNI(vpdpbusd) 한 명령으로 u8xs8 4개 곱합 누산 — 3명령 시퀀스 대체 |
| weight-only-dequant-on-load | quantization | 하드웨어 MMA 가 FP4 를 못 받으면 가중치만 4비트로 DRAM 에 두고 B 조각을 소비 직전 레지스터 |
| weight-palettization-lut | quantization | 가중치를 k-means 팔레트(LUT) + nbit 인덱스로 압축, 그룹별 팔레트 지원 |
| zero-point-folding-into-bias | quantization | 영점을 scale*zero 로 미리 곱한 scaled_zeros 로 저장해 역양자화를 w*s - sz 한 번의 FMA 로 |
| batched-rows-per-block-spmv | registers-occupancy | 작은 블록(nVar 4~6) 희소 행렬 GPU 커널에서 블록당 여러 행을 묶어(~128 스레드) 워프 빈칸·낮은 점유율 제거 |
| block-size-specialized-kernels | registers-occupancy | 블록 크기(1~6,8)마다 완전 언롤한 BCSR 분해·곱 커널을 따로 둠 |
| compile-time-intensity-sweep | registers-occupancy | 연산 반복 수·원소/스레드·융합 정도를 템플릿 상수로 박아 강도별 커널을 각각 인스턴스화(완전 언롤, 독립 레지스터 사슬) |
| deferred-register-shuffle | registers-occupancy | 의존 스톨 생기는 레지스터 재배치를 다른 메모리 요청 발행 뒤로 미뤄 지연 숨김 |
| inline-asm-register-pin | registers-occupancy | 빈 inline asm 제약("+x", "+w,m") 으로 누산기·lhs 패킷을 레지스터에 고정해 GCC/clang 의 불필요한 spill 방지 |
| k-split-intra-block-reduce | registers-occupancy | 출력 타일을 키우지 않고 워프 수를 늘리려 같은 출력 타일을 여러 워프가 k 방향으로 나눠 계산 후 공유메모리 로그 축소 |
| lane-distributed-triangular-solve | registers-occupancy | 레인 tid가 tid+i*TILE 행을 레지스터에 들고, 행 j 소유 레인이 풀고 브로드캐스트하는 열 지향 전진·후진 대입 |
| lane-indexed-constant-packing | registers-occupancy | 스칼라 상수 4개(ln2_hi, ln2_lo, c0 |
| loop-carried-load-reuse | registers-occupancy | 반복마다 한 칸씩 이동하는 적재는 이전 반복 값을 레지스터로 넘겨(loop carry) 중복 로드 제거 |
| occupancy-sized-persistent-grid | registers-occupancy | 사전 컴파일로 레지스터·공유메모리 사용량을 읽어 occupancy 를 계산하고 그리드를 SM×occupancy 로 고정 |
| occupancy-sized-threads-per-world | registers-occupancy | wp.get_suggested_block_size 로 occupancy 를 구해 world 당 제약 행 스레드 수를 6 wave 기준·워프 배수로 결정 |
| reduction-launch-heuristics | registers-occupancy | 축소 블록·워프 수를 크기 힌트에서 계산(스레드당 최소 8원소, r>8192면 최대 32워프) |
| regcap-from-target-occupancy | registers-occupancy | 목표 블록 수에서 레지스터 상한을 계산해 -maxrregcount와 __launch_bounds__에 박기 |
| register-resident-row-softmax | registers-occupancy | log2(행 길이)를 템플릿 인자로 받아 WARP_ITERATIONS·WARP_BATCH·벡터 폭을 컴파일 상수로 정하고 행 전체를 워프의 레지스터 배열에 올… |
| register-spill-avoid-reload | registers-occupancy | 행이 너무 커 레지스터에 다 못 들면 스필 대신 smem/GMEM 에서 다시 읽기(재로드) 설계, NCU 로 스필 진단 |
| serpentine-mma-order | registers-occupancy | 워프 안 mma 타일 순회를 행마다 좌우 지그재그로(레지스터 B fragment 재사용) |
| team-size-from-avg-work | registers-occupancy | 평균 클러스터 크기로 2의 거듭제곱 팀 크기 결정(최소 1워프, 권장 상한) |
| warp-shuffle-register-lut | registers-occupancy | 16칸 역양자화 표를 레인별 레지스터에 두고 __shfl_sync 로 조회 |
| warpgroup-register-reallocation | registers-occupancy | 워프 특화에서 메모리(적재) 스레드에 레지스터를 적게(기본 40) 주고 나머지를 계산 스레드들에 균등 분배 |
| backfill-scheduling | scheduling-batching | 높은 우선순위 작업의 예약 시작을 늦추지 않는 범위에서 짧은 작업을 빈칸에 채우기 |
| batching-strategy-par-iter | scheduling-batching | par_iter 배치 크기를 항목수/스레드수로 자동, 상·하한과 스레드당 배치 수 조절 |
| cache-aware-scheduling | scheduling-batching | 대기열을 캐시 접두사 일치 길이 순(LPM)·DFS 가중치로 정렬해 캐시 적중을 최대화 |
| calibrated-auto-offload | scheduling-batching | 원소당·FLOP당 CPU 비용 상수를 보정·디스크 저장하고 크기 임계로 CPU/GPU 자동 배치 |
| central-batched-inference | scheduling-batching | 모든 액터의 관측을 학습자 TPU/GPU 에서 inference_batch_size 고정 배치로 추론(tf.function input_signature 고정) |
| chunked-prefill-token-budget | scheduling-batching | 긴 프롬프트를 청크 단위로 prefill (Pallas chunked_prefill_attention) |
| colocated-sync-vs-disaggregated-async | scheduling-batching | 수학·코드 RL 은 공존 동기, agentic(SWE) RL 은 분리 비동기로 과제별 배치 모드 선택 |
| continuous-batching | scheduling-batching | in-flight 배칭 — 용량 스케줄러(MaxUtilization / GuaranteedNoEvict / Static) |
| cost-model-solved-chunk-size | scheduling-batching | 프리필 청크 크기를 고정하지 않고, 적합한 이차 비용모델 cost(q,c) 를 스텝 시간 예산으로 풀어 최대 q(≤32,768)를 구함 |
| cpu-budget-async-case-runner | scheduling-batching | asyncio Condition 으로 CPU 예산 안에서 케이스 동시 실행 |
| dynamic-inference-batching | scheduling-batching | 추론 워커가 최대 25 ms 동안 요청을 모아 한 번에 forward |
| head-start-before-workers | scheduling-batching | 호출 스레드가 싼 작업부터 먼저 처리하고 headMs(150 ms) 안에 못 끝날 때만 워커를 기동. 이후 워커는 비싼 쪽 끝 |
| karmarkar-karp-seqlen-balance | scheduling-batching | 시퀀스 작업량(24576·L + L²)을 Karmarkar-Karp 차분법으로 DP 랭크·마이크로배치에 균등 분할 |
| kv-event-global-radix-index | scheduling-batching | 워커들이 보내는 KV 블록 저장·삭제 이벤트로 라우터가 전역 radix 트리(블록 해시 체인)를 유지해 요청마다 워커별 접두사 겹침 블록 수를 계산 |
| kv-overflow-aware-gpu-sizing | scheduling-batching | KV 캐시 넘침(선점·재프리필)이 없을 최소 GPU 수로 실험을 쪼개 병렬 실행 |
| lpt-l2-aware-scheduler | scheduling-batching | 인과 어텐션 타일을 가장 긴 작업 우선(LPT)으로 배정하되 K·V 가 L2(32MB)에 들어가는 구역 단위로 스위즐 |
| m-grouped-contiguous-moe-gemm | scheduling-batching | MoE 전문가 GEMM 을 M 축만 그룹화(N·K 고정), 토큰을 블록 크기 정렬로 이어 붙인 contiguous/masked 레이아웃 |
| mixed-adapter-batch | scheduling-batching | 한 배치 안에서 샘플별로 다른 어댑터 적용(하위 배치 인덱싱) |
| overprovision-prompts-dynamic-sampling | scheduling-batching | 동적 샘플링(전부 맞음/전부 틀림 그룹 폐기)에 대비해 추가 프롬프트를 상한(max_additional_running_prompts)까지 미리 띄우고 |
| overprovision-stop-at-quota | scheduling-batching | 필요한 인구 수보다 많은 자손(n_offsprings)을 만들어 Pool.imap_unordered 로 완료 순서대로 받고 |
| plan-run-load-balanced-schedule | scheduling-batching | 배치 길이 정보로 CPU 에서 작업 분할 계획(plan)을 세워 페이지 고정 버퍼→비동기 복사, GPU 커널(run)은 계획만 읽음 |
| prefill-decode-disaggregation | scheduling-batching | prefill/decode 클러스터 분리 + GPU 서버 유휴 CPU·DRAM·SSD 로 분산 KV 캐시 풀, 예측 기반 조기 거절 |
| prefix-trie-packing | scheduling-batching | 공통 접두사를 가진 롤아웃들을 트라이로 접어 공유 토큰은 한 번만 순전파(트리 어텐션) |
| progressive-input-resizing | scheduling-batching | 점진적 해상도 — 0.5배 크기로 시작, 마지막 20%는 원래 크기(4의 배수) |
| repetition-early-truncation | scheduling-batching | 연속 3,000 토큰이 모두 확률 0.99 초과면 롤아웃 조기 종료 |
| slurm-async-submission | scheduling-batching | 같은 비동기 API 로 Slurm 클러스터 제출 |
| small-message-bypass-path | scheduling-batching | 작은 메시지는 페이싱(타이밍 휠)·혼잡 제어 단계를 건너뛰고 캐시된 QP 로 바로 전송 |
| sort-stride-dynamic-batch | scheduling-batching | 청크 안에서 길이로 정렬 후 DP 랭크에 스트라이드 분배, 마이크로배치는 그 안의 최대 길이까지만 패딩 |
| streaming-executor-backpressure | scheduling-batching | 단계 사이 큐 적체 / 하류 처리 용량 비율과 객체 저장소 예산으로 상류 작업 발행을 멈추는 역압 |
| tail-aware-chunk-gating | scheduling-batching | 남은 꼬리가 최소 청크의 절반보다 작아질 선택은 미뤄 작은 마지막 청크(모델 전환 비용) 방지 |
| tail-batching-long-rollouts | scheduling-batching | 긴 응답을 낼 프롬프트를 소수의 '긴 라운드'로 몰고 나머지 스텝은 짧은 응답만으로 균형(RollPacker) |
| throughput-ranked-op-selection | scheduling-batching | 자원·역압 조건을 통과한 연산자 중 순위 함수로 다음에 작업을 띄울 연산자를 선택 |
| throughput-scaling-batch-size-selection | scheduling-batching | 배치 크기를 2배씩 키워 짧게 돌려 처리량(예제/초)이 배치에 비례하는 상한을 찾고, 스텝 수가 더 줄어드는 가장 큰 배치를 고른다(그 이상은 병목 진단) |
| token-budget-dynamic-microbatch | scheduling-batching | 마이크로배치를 샘플 수가 아닌 토큰 합 상한으로 나누고 DP 랭크 간 마이크로배치 수 맞추기 |
| two-tier-load-cache-routing | scheduling-batching | 부하 불균형이 절대·상대 임계를 둘 다 넘으면 최소 부하 워커 |
| unordered-output-option | scheduling-batching | in_order=False 면 먼저 끝난 결과를 바로 내보내 느린 표본(꼬리)이 뒤 표본을 막지 않게, True 면 정렬 스레드가 사전 버퍼로 순서 복원 |
| varlen-packed-sequences | scheduling-batching | 가변 길이 시퀀스를 패딩 없이 이어 붙이고 cu_seqlens(누적 경계)로 커널이 bos/eos 를 읽음 |
| frozen-reference-copy-port-loop | sim-porting | CPU→GPU 포팅을 계획→리팩터→번역→평가 라운드로 돌리며 |
| gpu-kernel-in-solver-callback | sim-porting | CasADi Callback 안에서 Warp GPU 커널로 비용·야코비안을 계산해 CPU NLP 해법(IPOPT)에 연결 |
| pluggable-vector-backend | sim-porting | NVector 추상화 하나로 serial/OpenMP/pthreads/CUDA/HIP/SYCL/RAJA/MPI 백엔드 교체 |
| aos-soa-shuffle-transpose | simd-intrinsics | AoS(xyz xyz…)를 셔플/unpack으로 SoA(xxx yyy zzz)로 바꿔 SIMD 처리 후 되돌리기 |
| bitmask-ffs-compaction | simd-intrinsics | 비교 결과를 set.gtu.s32.bf16x2 → prmt → dp4a 로 비트마스크에 모아 한 번만 스캔하고 |
| chunked-aosoa-autovec | simd-intrinsics | 고정 폭(8) 청크 배열(AoSoA) + 패딩으로 컴파일러 자동 벡터화 유도 |
| contiguous-slice-iteration | simd-intrinsics | 쿼리를 테이블 단위 연속 슬라이스로 받아 컴파일러 자동 벡터화(AVX2) |
| core-type-kernel-dispatch | simd-intrinsics | 실행 시 감지한 ARM 코어 종류(A53·A35·A73)마다 다른 GEMM 마이크로커널·패킹 선택 |
| float-add-for-int-add | simd-intrinsics | 0≤x,y≤2^22 정수 덧셈을 비정규 float 덧셈(__uint_as_float)으로 바꿔 비교·비트 연산과 겹치는 정수 파이프 경합을 피함 |
| fma-latency-multi-accumulator | simd-intrinsics | FMA 지연을 숨기려면 독립 누산기 수 ≥ 지연 x 파이프 수(Neoverse V2 FMLA 4사이클, V 파이프 4개) |
| hand-asm-bandwidth-kernels | simd-intrinsics | 4배 언롤·zmm 레지스터·비시간(NT) 저장을 쓴 손 어셈블리 스트림 커널로 실측 대역폭 천장 |
| inorder-dual-issue-scheduling | simd-intrinsics | 인오더 코어(Cortex-A53/A55)용 64비트 분할 로드·FMLA 교차 배치 |
| isa-feature-tiered-kernels | simd-intrinsics | llamafile_sgemm 진입 시 X86_HAVE(AVX/FMA/AVX2/AVX512F/VNNI/BF16…) 로 판별해 파일별(…_amd_avx2.cpp |
| ispc-simd-kernels | simd-intrinsics | ISPC 로 CPU SIMD 커널 작성(uniform/varying 오버로드) |
| lut-based-lowbit-gemv | simd-intrinsics | 활성 4개(g=4) 의 ±b 조합 합 16개를 표로 만들고(대칭으로 절반만 계산 |
| masked-tail-handling | simd-intrinsics | memcpy — 0..32·33..128 바이트는 앞·뒤에서 겹쳐 쓰는 고정 로드/저장으로 분기 최소화 |
| multi-accumulator-unroll | simd-intrinsics | 분할 루프를 num_unroll 개 벡터 단위로 언롤(양 끝에서 num_unroll 벡터씩 미리 적재해 저장 공간 확보) |
| overlapping-tail-copy | simd-intrinsics | 꼬리 바이트를 앞·뒤에서 겹치는 두 번의 넓은 적재·저장으로 처리(바이트 루프 제거) |
| portable-simd-wrapper | simd-intrinsics | 인트린식 단위 에뮬레이션 — simde_mm_add_ps 가 x86 이면 _mm_add_ps |
| register-blocked-microkernel | simd-intrinsics | 남은 m,n 을 (min(m,5)<<4)/min |
| simd-bitmask-classification | simd-intrinsics | 64바이트를 벡터 비교로 64비트 마스크화(eq('"'), eq('\\')), 구조 문자·공백은 하위 니블 16항 표 조회(/ 0x20 트릭) 로 분류 |
| simd-intrinsics | simd-intrinsics | Vec4/Mat44 를 SSE4.1·AVX·NEON·RVV 인트린식으로 한 소스에 구현, FMA 사용 시 정확한 차곱(Kahan식 오차 보정) |
| simd-sorting-network | simd-intrinsics | 분할: 비교 마스크 k 로 mask_compressstoreu 두 번 |
| size-threshold-memcpy-dispatch | simd-intrinsics | 복사 크기별로 memcpy(작음) / rep movsb(ERMS) / 비시간 저장(큰 전송) 경로를 고르는 디스패치 |
| sve-predicated-vla-loop | simd-intrinsics | SVE 길이 무관(VLA) 루프 — svwhilelt 프레디케이트로 꼬리 없이, 고정 길이 타입은 선택 |
| sxtb16-dual-mac | simd-intrinsics | int8 4개를 SXTB16으로 16비트 2쌍으로 펼쳐 SMLAD 한 번에 MAC 2개(DSP 확장) |
| target-gated-kernel-form | simd-intrinsics | 대칭 행렬 곱을 열 누적(레지스터 24개)·행 내적 중 타깃별 실측 결과로 컴파일 시점 선택 |
| ternary-2bit-int8-dot-simd | simd-intrinsics | 삼진 가중치를 2비트 4개/바이트로 패킹 → 시프트·마스크 |
| user-defined-instruction-replace | simd-intrinsics | 하드웨어 명령어(SIMD·가속기)를 의미가 같은 작은 프로시저로 정의하고 |
| vector-length-agnostic-code | simd-intrinsics | SVE 는 arm_sve_vector_bits 로 고정 길이 타입을 만들어 일반 batch 처럼 저장 |
| vector-math-library | simd-intrinsics | exp(x)=2^n(1+poly(r)), r 을 ln2 hi/lo 두 항으로 축소, 지수 비트에 정수 n 을 시프트 가산해 스케일 생성 |
| block-sparse-dropless-moe | sparsity | 전문가별 토큰 수를 128 의 배수로 올림(round_up)해 블록 대각 희소 위상(topology)을 만들고 블록 희소 GEMM 한 번으로 모든 전문가 처리 |
| live-block-skip | sparsity | 해 전체에서 0으로 남는 죽은 16-노드 블록을 모든 노드 커널(평활·전달·CG 벡터 연산)에서 건너뜀 |
| nm-sparse-softmax-boolean-topk | sparsity | 4개 중 상위 N 개 선택을 정수 변환 없이 6번 비교와 불리언 다수결로 레지스터 안에서 계산(N:M 어텐션 희소) |
| semi-structured-2-4-sparsity | sparsity | n:m(2:4) 반구조 희소 마스크를 m열마다 OBS 점수 w²/[H⁻¹]²_ii 최소 n개로 선택 |
| skip-softmax-tile-skipping | sparsity | 플래시 어텐션 커널 안에서 KV 타일 최대 점수가 누적 행 최대보다 log2 임계값만큼 작으면 softmax·V 로드·BMM2 를 통째로 생략 |
| softmax-sparsity-grad-filter | sparsity | 역전파에서 softmax 기울기 블록 전체가 filter_eps 미만이면 그 블록 matmul 을 건너뛰기 |
| sparsity-aware-training-hook | sparsity | 학습 루프 앞에 sparsity_model(model, optimizer, mode) 한 줄로 NPU 희소 추론용 희소 학습 |
| sparsity-pattern-precompute | sparsity | 요소 연결로 야코비안·관성 희소 패턴을 미리 만들어 재사용 |
| vocab-reorder-by-avg-logit | sparsity | 평균 로짓으로 어휘를 정렬해 무시 가능 원소를 같은 블록에 모아 블록 건너뛰기 비율 상승 |
| confidence-scheduled-verification | speculative-decoding | 초안 토큰별 수락 확률을 신뢰도 헤드로 예측해, 측정한 처리량 곡선 기준 기대 처리량을 최대화하는 접두 길이만 검증(고정 5 대신 가변) |
| dynamic-draft-tree | speculative-decoding | 깊이마다 누적 로그확률 상위 top_k 가지만 확장하고, 마지막에 전체 후보 중 상위 total_tokens 개만 남겨 트리 어텐션 마스크로 한 번에 검증 |
| feature-level-draft-head | speculative-decoding | 초안 모델을 따로 두지 않고 목표 모델 은닉 특징(+직전 토큰 임베딩)에서 다음 특징을 외삽하는 1층 헤드로 초안 생성 |
| gated-speculation | speculative-decoding | 이득일 때만 켜는 추측 실행(MTP 초안 + 손익 게이트) |
| jump-forward-decoding | speculative-decoding | 문법 상태가 다음 문자열을 유일하게 정하면 모델 디코드 없이 바로 붙이고, 경계 토큰은 재토큰화로 롤백 |
| mtp-speculative-rollout | speculative-decoding | 사전학습 MTP 층을 롤아웃 추측 디코딩 초안으로(1층 수락률 약 90%) |
| ngram-prompt-lookup-draft | speculative-decoding | 초안 모델 없이 지금까지의 문맥·캐시에서 n-gram 일치로 다음 토큰들을 추측(prompt lookup) |
| rollout-decode-latency-stack | speculative-decoding | 단일 샘플 디코딩 지연 공략 — fp8 블록 양자화 롤아웃 + DeepEP 저지연 all2all + MTP 투기적 디코딩 |
| speculative-rejection-sampling | speculative-decoding | 초안 토큰을 목표 모델 한 번으로 검증하고 확률비 u<p/q 로 수락, 거절 시 잔여 분포에서 재표본 |
| candidate-subsampling-acquisition | surrogate-optimization | SMBO 획득함수는 전체 격자 대신 표본 후보(기본 random 1,000,000, max_sample_size)에서만 최대화 |
| cost-aware-adaptive-refinement | surrogate-optimization | 희소격자 적응 세분 우선순위 = 잉여(surplus)/점당 비용 |
| hidden-constraint-pov | surrogate-optimization | 실패 평가(숨은 제약)를 분류기로 예측해 유효 확률로 획득 제약 |
| log-scaled-cost-transform | surrogate-optimization | 비용을 [0,1] 선형 스케일 후 로그 변환해 대리모델 학습 |
| multi-fidelity-kriging | surrogate-optimization | 저충실도 표본 다수 + 고충실도 소수로 자기회귀 다충실도 크리깅(MFK) |
| surrogate-archive-cap-clustering | surrogate-optimization | O(n³) 대리모델 적합을 막기 위해 아카이브를 LHS 중심 군집으로 n_max_doe 개만 사용 |
| surrogate-assisted-infill | surrogate-optimization | 진짜 평가 전에 대리모델 위에서 alpha 토너먼트·beta 세대 선행 탐색 |
| surrogate-inner-generations | surrogate-optimization | 대리 신경망 위에서 여러 세대를 먼저 진화시킨 뒤 실제 평가는 한 번만(NSGA-III ML) |
| surrogate-rank-gate | surrogate-optimization | 2차 대리모델 + Kendall τ 검사로 실제 평가 수 줄이기(lq-CMA-ES) |
| surrogate-retrain-amortization | surrogate-optimization | 대리모델 재학습을 N개 제안마다 한 번 |
| weak-greedy-error-estimator | surrogate-optimization | 값싼 오차추정기로 훈련 집합 최대 오차 파라미터를 골라 기저 확장 |
| accumulator-as-next-mma-operand | tensor-cores | 16x8 MMA 의 fp32 누산 조각을 레지스터 안에서 half 로 변환·재배치해 다음 16x16 MMA 의 A 피연산자로 바로 사용(공유메모리 왕복 없음 |
| amx-tile-gemm | tensor-cores | AMX 타일 배치 TMM0-2=A(16행씩 3개), TMM3=B, TMM4-6=C — B 타일 하나를 A 3개가 재사용, tdpbssd/tdpbf16ps 누산 |
| fp8-v-transpose-in-smem | tensor-cores | FP8 wgmma 는 K-major 만 지원 → V 를 smem 에서 LDSM.T·바이트 퍼뮤트·STSM 으로 전치, P 레지스터 퍼뮤트 |
| fused-dequant-mma-gemm | tensor-cores | 4비트 가중치를 공유메모리 타일 적재 중에 역양자화, ldmatrix + mma.sync m16n8k16 이중 버퍼 GEMM |
| matrix-extension-outer-product | tensor-cores | fast_mode 이고 bf16 지원이면 fp32 입력을 bf16 으로 바꿔 BFMMLA 커널(interleaved_bf16fp32_mmla_8x12 |
| symmetric-gram-half-compute | tensor-cores | X·Xᵀ 같은 대칭 출력은 대각선 위 타일만 계산하고 레지스터 타일을 전치 저장으로 아래 삼각형 채움(GEMM 일 절반) |
| tensor-core-mma-fragments | tensor-cores | ldmatrix.x4(8x8 b16 타일 4개) → mma.m16n8k16, cvta로 32비트 smem 주소 |
| w4a4-int4-tensorcore-gemm | tensor-cores | 활성을 실행 중 토큰별 대칭 INT4 로 양자화·니블 패킹 후 CUTLASS int4b_t 텐서코어 GEMM(INT32 누적) + 행·열 스케일 역양자화 |
| wgmma-async-warpgroup-mma | tensor-cores | delay_release=1 + wgmma_wait(1) 로 WGMMA 하나를 항상 비행 중으로 유지해 텐서코어 파이프라인을 비우지 않음 |
| acquire-release-phase-handshake | thread-sync-reduction | 락 없이 atomic phase 값(posted/complete) 하나를 acquire/release 로 주고받는 트랜잭션 프로토콜 |
| adaptive-poll-interval | thread-sync-reduction | 작업 완료 폴링 간격을 최근 작업 시간 평균의 1/10 로(1e-7~1 s 클립) — 바쁜 대기 없이 지연 약 10% |
| append-only-journal-storage | thread-sync-reduction | 저널(추가 전용 로그) 저장소 — 쓰기 append 에만 파일 락(symlink/O_EXCL), 읽기는 락 없이 크기 스냅숏+줄 오프셋 캐시로 증분 재생 |
| async-periodic-param-pull | thread-sync-reduction | update_period 스텝/시간마다 ThreadPoolExecutor(1) 로 파라미터를 비동기 요청, 도착하면 교체(액터는 기다리지 않음) |
| atomic-chunk-work-stealing | thread-sync-reduction | mjBatch 전용 풀 — 호출자 포함 nthread |
| atomic-compare-minmax | thread-sync-reduction | 최솟값·최댓값 리덕션은 omp atomic compare(지원 시), 아니면 critical로 대체 |
| atomic-scatter-residual-assembly | thread-sync-reduction | 요소별 국소 잔차·야코비안을 전역 벡터·행렬에 Kokkos::atomic_add 로 누적 |
| avoid-shared-atomic-on-hot-path | thread-sync-reduction | 작업자 유휴 마스크(공유 캐시 라인)는 유휴↔활성 전환 때만 원자 갱신, 일하는 동안은 건드리지 않음(펌프당 2N 원자 RMW 제거) |
| batch-outer-parallel-inner-serial | thread-sync-reduction | 배치 OCP/시뮬 솔버 — 문제 단위로 OpenMP 병렬, 라이브러리 내부 스레드는 1 로 고정해 과다구독 방지 |
| batched-amax-reduction | thread-sync-reduction | 모든 FP8 텐서의 amax 를 전역 버퍼에 모아 torch.cat 후 all-reduce(MAX) 1회 + 융합 amax·scale 갱신 커널 1회 |
| batched-signal-thread | thread-sync-reduction | 엔진→파이썬 콜백을 전용 신호 스레드가 버퍼에서 한꺼번에 꺼내(take_all) 실행 — 엔진 스레드는 락·GIL 대기 없이 계속 |
| block-idle-threads-on-queue | thread-sync-reduction | 할 일 없는 스레드는 큐 get 에서 블로킹해 GIL 을 돌려줌(폴링 금지), generate 스레드만 논블로킹 |
| bounded-inflight-semaphore | thread-sync-reduction | 진행 중 작업 수를 세마포어로 상한(기본 2x워커) — 메모리 폭주와 큐 대기 방지 |
| bounded-queue-backpressure | thread-sync-reduction | maxQueueSize 로 대기 큐를 제한하되 batchSize 보다 약간 많이 쌓아 워커가 굶지 않게 |
| branch-sharded-prefix-index | thread-sync-reduction | 얕은 라우팅 접두사 트리만 공유하고 깊은 가지는 앵커로 스레드 풀(또는 원격) 샤드에 나눠 각 샤드가 단일 소유로 잠금 없이 갱신·조회 |
| cgroup-aware-worker-count | thread-sync-reduction | 작업자 수를 os.cpu_count 대신 cgroup v2 cpu.max / v1 cfs_quota·shares 와 sched_getaffinity 중 작은… |
| cub-block-primitives | thread-sync-reduction | CUB 블록 수준 프리미티브(BlockRadixSort 등)를 커널 안에서 써서 직접 짠 smem 정렬·축약 대체 |
| decoupled-lookback-scan | thread-sync-reduction | 단일 패스 스캔 — 타일마다 상태(INVALID/PARTIAL/INCLUSIVE)를 게시하고 워프 32개 선행 타일 창을 뒤로 밀며 접두합 확정 |
| dedicated-stage-thread-pool | thread-sync-reduction | CPU 무거운·큰 버퍼 할당 단계에 전용 스레드 풀을 줘 공유 풀 경합과 jemalloc 아레나 간 페이지 폴트를 줄임 |
| device-side-signal-sync | thread-sync-reduction | 프로세스 간 동기화를 IPC 이벤트(launch 시 호스트 장벽) 대신 대칭 메모리 카운터를 증가/바쁜 대기하는 장치 측 신호로 |
| device-work-queue-polling | thread-sync-reduction | 작업자·스케줄러가 장치 메모리 큐 끝 인덱스를 ld.acquire 로 폴링 |
| dynamic-work-queue-threads | thread-sync-reduction | 블록 id 를 atomic fetch_add(relaxed) 로 가져가되 '다음 블록 예약을 현재 블록 계산 전에' 해서 원자 연산 지연을 숨김 |
| float-flip-atomic-max | thread-sync-reduction | float 비트를 부호 뒤집기로 uint 순서 보존 키로 바꾸고 (깊이/인덱스) 를 uint64 하나로 묶어 atomic_max 한 번에 argmax |
| generation-ring-buffer-pubsub | thread-sync-reduction | 토픽 데이터를 2의 거듭제곱 크기 링 버퍼에 두고 원자적 세대 번호(fetch_add)로 쓰기 위치 결정 |
| generation-weight-sync-lock | thread-sync-reduction | 생성과 가중치 브로드캐스트가 같은 엔진에서 겹치지 않도록 비동기 뮤텍스 |
| graph-coloring-partitions | thread-sync-reduction | 간선을 그룹 단위로 색칠해 같은 색 안에서는 원자연산 없이 스레드 병렬 누적, 색칠 효율이 낮으면 간선 루프+점 루프 reducer 전략으로 전환 |
| hierarchical-reduction-cluster-dsmem | thread-sync-reduction | 리덕션을 메모리 계층 순서대로 — 스레드(레지스터)→워프 셔플→블록(smem)→클러스터(DSMEM, st.async+mbarrier) |
| lagged-metric-logging | thread-sync-reduction | 현재 스텝 손실을 출력하지 않고 지표 캐시에 넣어 지난 스텝 값만 출력 — 호스트가 장치를 기다리지 않아 다음 스텝 데이터 로딩과 겹침 |
| lazy-cooperative-packing | thread-sync-reduction | 패킹 상태 배열(kNotStarted/kInProgress/kFinished) 에 compare_exchange_strong |
| lock-free-shm-broadcast-ring | thread-sync-reduction | 랭크 간 스케줄 결과를 /dev/shm 2의 거듭제곱 링버퍼 + 랭크별 lock-free atomic 커서(release/acquire)로 브로드캐스트 |
| lockfree-job-queue | thread-sync-reduction | 고정 크기 프리리스트 위 락 없는 큐(카운터 붙인 64비트 포인터로 ABA 방지), 대기는 세마포어, 작업 수만큼만 깨우기 |
| lookback-backoff-delay | thread-sync-reduction | 선행 타일 대기 스핀에 고정/지수/지터 백오프 __nanosleep — 아키텍처별 튜닝 상수 |
| loss-spike-skip-update | thread-sync-reduction | 최근 128스텝 손실·기울기 노름 평균+6σ 초과 시 step_factor=0 텐서를 곱해 호스트 동기 없이 갱신 생략 |
| manual-gc-schedule | thread-sync-reduction | Python 자동 GC를 끄고(gc.disable) N스텝마다 모든 랭크가 같은 시점에 gc.collect(1), 영구 객체는 gc.freeze |
| materialize-then-reduce-over-atomics | thread-sync-reduction | 모든 스레드가 같은 주소에 atomic_add 하던 야코비안을 (점×장애물) 버퍼에 각자 고유 칸으로 쓰고 array_sum(axis=1) 로 축소 |
| memory-aware-worker-count | thread-sync-reduction | 워커 수 = min(코어/2, 6, 메모리 예산 / (120 MB + 40 B×파일 문자 수)). 두 개도 안 들어가면 직렬 |
| monotonic-event-counter-deps | thread-sync-reduction | 작업 완료 시 이벤트 카운터를 atom.add.release 로 올리고 '카운터+1 == 트리거 수 × 반복 번호'일 때만 다음 작업을 큐에 넣음 |
| multi-reduction-single-launch | thread-sync-reduction | 여러 벡터 내적(DotProdMulti)·선형결합을 그리드=nvec 커널 하나와 축소 버퍼 한 번 복사로 |
| numa-cpu-binding | thread-sync-reduction | NUMA 노드별 서브 풀 — 스레드·메모리를 노드에 묶고(numa_bind, hwloc) 노드별 가중치 사본·작업 분배(NumaJobDistributor) |
| parallel-section-task-amortization | thread-sync-reduction | 병렬 구간(parallel section)에서 작업자 태스크를 한 번 만들고 여러 병렬 루프가 재사용(루프마다 태스크 생성·깨우기 비용 제거) |
| per-device-serial-worker-pool | thread-sync-reduction | 가속기마다 직렬 작업자 1개(submit_serial)인 장치 스레드 풀 |
| per-job-event-instead-of-polling | thread-sync-reduction | N 개 대기 스레드가 큐 락을 잡고 완료 여부를 폴링하던 것을 작업별 threading.Event.wait() 로 바꿔 락 획득 자체를 없앰 |
| per-thread-clone-shared-state | thread-sync-reduction | 공유 정규식 객체를 스레드 수(128)만큼 복제해 스레드 ID 해시로 고름 — 내부 스크래치 락 경합 제거 |
| per-thread-lockfree-event-queue | thread-sync-reduction | 계측 이벤트를 스레드별 토큰의 무잠금 큐 슬롯에 직접 쓰고 tail만 release로 갱신 |
| per-thread-model-data-pool | thread-sync-reduction | 시간에 따라 바뀌는 모든 것을 mjData 하나에 |
| periodic-lock-yield | thread-sync-reduction | 긴 탐색 중 2 s 마다 전역 락을 내려 RPC 처리 |
| pin-memory-single-thread | thread-sync-reduction | pin-memory 복사 스레드는 torch.set_num_threads(1) 로 묶어 CPU 코어를 독점하지 않게 |
| pthread-create-pinning | thread-sync-reduction | LD_PRELOAD로 pthread_create를 가로채 새 스레드를 지정 코어에 고정, 관리 스레드는 스킵 마스크로 제외 |
| publish-triggered-callback-scheduling | thread-sync-reduction | 소비자가 토픽을 폴링하지 않고 registerCallback 으로 등록 |
| read-before-atomic | thread-sync-reduction | 원자 RMW 전에 일반 load 로 조건을 먼저 확인해 캐시 줄 핑퐁·카운터 넘침 방지 |
| reader-sharded-rwlock | thread-sync-reduction | 매 요청 읽기·드문 쓰기 테이블은 리더 카운트를 스레드 인덱스별 8개 샤드로 분산한 RwLock |
| serial-parallel-threshold | thread-sync-reduction | 개체 수가 임계 미만이거나 스레드 1개면 직렬 반복 |
| sharded-atomic-loop-counter | thread-sync-reduction | 병렬 루프 반복을 캐시 라인 정렬 샤드(최대 8개) 카운터로 나누고 작업자는 홈 샤드에서 fetch_add 로 블록을 가져가다 소진되면 다음 샤드로 |
| shared-work-queue-threads | thread-sync-reduction | 모듈별 스레드 대신 버스(SPI·I2C·UART)·역할 |
| shm-cross-rank-state | thread-sync-reduction | 같은 노드 랭크·워커들이 공유 메모리 배열·스칼라·장벽으로 에폭·샤드 상태와 로컬 캐시를 공유(중복 다운로드 제거) |
| shm-flag-spin-wait | thread-sync-reduction | 워커 완료 신호를 mp.Event 대신 공유 메모리 바이트 플래그 스핀 폴링으로(시스템 콜 제거), 65536 회마다 타임아웃·생존 검사 |
| shm-struct-ipc-no-serialization | thread-sync-reduction | 요청 상태를 ctypes 구조체 배열로 공유메모리에 두고 프로세스들이 from_buffer 로 직접 읽고 씀 — pickle·소켓 직렬화 제거, 소켓은 신호만 |
| single-pass-grid-reduction-ticket | thread-sync-reduction | 블록마다 부분합 기록 → __threadfence → atomicInc 티켓으로 마지막 블록만 최종 합산 — 두 번째 커널 실행·호스트 동기 제거 |
| snapshot-run-diff-merge | thread-sync-reduction | 태스크 실행 시 대상 데이터를 memento 로 직렬화·태스크 복제 → QThreadPool 에서 사본 위 실행 → 초기/결과 memento diff 만 원본… |
| spin-atomic-threadpool | thread-sync-reduction | 작업 배치마다 원자 부호 신호(signal ±1) 하나로 깨우고, 메인 스레드도 일하다가 PAUSE 스핀으로 완료 대기 — 뮤텍스·조건변수 없음 |
| spin-then-sleep-worker-wait | thread-sync-reduction | 유휴 작업 스레드가 조건변수로 바로 잠들지 않고 원자 카운터를 40회(유지 요청 시 최대 4096회) 폴링 후 잠듦 — 병렬 for 사이 깨우기 비용 제거 |
| spin-wait-event-sync | thread-sync-reduction | GPU 완료 대기를 블로킹 동기(cudaEventBlockingSync, 스레드 잠듦) 대신 스핀 대기로 — 짧은 커널에서 깨우기 지연 제거(측정 기본값) |
| spinlock-blocked-accumulate | thread-sync-reduction | 여러 프로그램이 같은 기울기 행에 더할 때 D 구간별 스핀락(n_locks)으로 직렬화, 선택적 Kahan 합 |
| static-size-nonzero | thread-sync-reduction | jnp.nonzero(size=1) 처럼 출력 크기를 고정해 동적 형상·호스트 동기화 회피 |
| targeted-wakeup-no-thundering-herd | thread-sync-reduction | 작업자를 A/B 두 팀 조건변수로 나눠 작업 수만큼만 깨우고, 세마포어 대기 작업자는 별도 채널로 분리(유휴 작업자 일괄 기상 방지) |
| thread-ceiling-below-cores | thread-sync-reduction | 커널 스레드 상한 = 풀 폭의 3/4 — 모든 논리코어를 쓰면 배경 작업 하나에 closing barrier 가 지연 |
| thread-count-env-cap | thread-sync-reduction | 스레드 수를 환경 변수(DRAKE_NUM_THREADS→OMP_NUM_THREADS)로 받고 하드웨어 동시성으로 상한, 테스트는 1스레드 기본 |
| thread-local-slice-pool | thread-sync-reduction | 전송 조각 객체를 2의 거듭제곱 원형 배열 풀(head/tail 마스크)과 스레드 로컬 캐시에서 재사용 — 할당자 락·new/delete 제거 |
| thread-or-process-mapper | thread-sync-reduction | 변환 함수 병렬을 thread/process 중 선택 — GIL 을 푸는 연산(디코딩·torch)·자유 스레드 파이썬이면 스레드로 직렬화 비용 제거 |
| thread-oversubscription-guard | thread-sync-reduction | 스레딩을 기본 끔(configure 시 명시적 활성) + 루프별 스레드 수(JC/IC/JR/IR_NT) 지정 |
| tile-atomics-to-local-accumulator | thread-sync-reduction | 쓰기 충돌(WCR) 병렬 맵을 타일링하고 타일마다 임시 배열에 먼저 누적해 전역 원자 연산 횟수를 줄임 |
| tma-reduce-atomic-grad-accum | thread-sync-reduction | 어텐션 역전파의 dQ(및 GQA dK/dV) 를 공유메모리 타일에서 TMA 축소 명령(원자 덧셈)으로 전역에 한 번에 누적 — 원소별 atomicAdd 대신 |
| torch-num-threads-control | thread-sync-reduction | --num-threads 로 PyTorch CPU 스레드 수 지정 |
| two-phase-slab-scatter | thread-sync-reduction | 셀을 z-슬랩으로 묶어 짝수 슬랩 동시 → 홀수 슬랩 동시, 2단계 scatter-add 로 원자 연산·락 없이 병렬(8색 패스 → join 2회) |
| values-only-fixed-pattern-assembly | thread-sync-reduction | 희소 패턴은 메쉬당 1회, 뉴턴 반복마다 값만 쓰는 무원자 조립 |
| wake-tree-relay | thread-sync-reduction | 깨어난 작업자가 원하는 깨우기 수(desired_wake)의 일부를 가져가 다른 유휴 작업자를 연쇄로 깨움(한 스레드가 N개를 깨우는 직렬 지연 제거) |
| warp-aggregated-atomics | thread-sync-reduction | coalesced_threads() 로 활성 스레드를 모아 대표 하나만 atomicAdd(size) 후 shfl 로 기준값 배포 — 원자연산 수를 워프당 1회로 |
| warp-shuffle-reduction | thread-sync-reduction | 그리드 보폭 루프로 스레드당 여러 원소를 레지스터에 먼저 더하고(reduce6) 워프 내부는 __shfl_down_sync 로 |
| windows-timer-resolution-1ms | thread-sync-reduction | 프로세스 수명 동안 timeBeginPeriod(1) 로 Windows sleep 해상도를 15.6 ms 에서 1 ms 로 |
| work-grain-thread-count | thread-sync-reduction | 병렬 커널 호출마다 스레드 수 = 평가수/GRAIN(10,000) (최소 1, 점 개수 상한) — 작은 호출은 단일 스레드로 집결 비용 회피 |
| auto-reset-in-worker | training-loop | 종료된 환경은 다음 send 때 워커 안에서 자동 리셋 |
| autoreset-mode-contract | training-loop | 자동 리셋 시점 계약(NEXT_STEP / SAME_STEP / DISABLED) 명시 |
| batch-seqlen-schedule | training-loop | 시퀀스 길이 워밍업 — 처음 30% 동안 길이를 선형 증가(8의 배수 유지) |
| branchless-emit-mask-accumulation | training-loop | MultiSteps — k 미니스텝 누적을 Python 분기 없이 emit 마스크 곱·jnp.where 로 상태 선택 |
| cached-first-state-autoreset | training-loop | 리셋 때 새 초기화 대신 저장된 첫 상태·첫 관측으로 jnp.where 교체, 진짜 리셋은 평가 주기마다 num_resets_per_eval 회 |
| causal-time-weighting | training-loop | 앞선 시간 구간 누적 잔차로 뒷구간 가중 exp(-ε ΣL_j) (인과 학습) |
| chunked-cosim-steps | training-loop | 외부 시뮬과의 왕복을 K 스텝 묶음으로 줄여 IPC 비용 분할 상환 |
| decimated-rendering | training-loop | 렌더링은 물리보다 낮은 주기로만 |
| decoupled-ppo-objective | training-loop | 행동 정책·근위 정책·현재 정책을 분리한 PPO 목적(오프폴리시 데이터용) |
| frameskip-substeps | training-loop | 에이전트 한 스텝 = 물리 mj_step N 회 후 mj_forward 1회(센서용), N 은 이항분포 표본(기본 결정적 10) |
| generation-reuse-steps-per-generation | training-loop | 생성 배치를 steps_per_generation×num_iterations 번 재사용(생성 빈도 낮추기) |
| gradient-norm-loss-balancing | training-loop | 조건별 손실의 파라미터 기울기 노름 비율로 손실 가중을 지수 이동 평균 갱신(NTK식) |
| in-process-elastic-retry | training-loop | Pathways 가 슬라이스 장애를 알리면 같은 파이썬 프로세스에서 예외를 잡고 마지막 commit 체크포인트로 복구 → XLA 재컴파일 생략 |
| jittered-collocation-sampling | training-loop | 매 에폭 등간격·체비쇼프 점에 정규 잡음(기본 간격/4)을 더해 재표본 |
| loss-based-selective-backprop | training-loop | 선택적 역전파 — 정방향 손실 상위 keep(0.5) 비율 예제만 역전파, 학습 50~90% 구간에만 |
| multirate-subsampled-update | training-loop | 물리 주기를 제어·카메라 주기의 정수배로 강제하고 나머지 스텝은 건너뜀 |
| paused-lockstep-multistep | training-loop | 시뮬을 일시정지 상태로 두고 RL 스텝마다 WorldControl multi_step N 물리스텝 진행 |
| per-observable-update-interval | training-loop | 관측별 update_interval·delay·buffer_size 로 하위 스텝 중 필요한 시점에만 관측 계산 |
| per-sim-error-isolation | training-loop | 배치에서 한 시뮬 오류는 그 시뮬만 이전 상태 유지·상태 플래그, 나머지는 계속(오류 trap) |
| policy-lag-mask | training-loop | 오래된 정책 버전 샘플은 valids 마스크로 손실에서 제외 + V-trace 보정 |
| proximal-logp-version-interpolation | training-loop | 근위 정책 로그확률을 행동·현재 로그확률의 버전 비례 로그선형 보간으로 근사(순전파 1회 제거) |
| recoverable-hot-reload-loop | training-loop | 오류를 삼키고 프레임을 건너뛰는 실시간 수정 루프 |
| relative-loss-balancing | training-loop | 다항 손실 가중 자동화(ReLoBRaLo·SoftAdapt·LR annealing·증강 라그랑주·PCGrad) |
| reset-from-buffer | training-loop | 대리 환경 리셋 초기상태를 실제 데이터 버퍼에서 무작위 추출 |
| residual-adaptive-resampling | training-loop | 잔차 기반 적응 샘플링(RAR) + 주기적 콜로케이션 재샘플(PDEPointResampler) |
| restart-before-spike-skip-batches | training-loop | 손실 급등 시 약 100 스텝 전 체크포인트로 돌아가 200~500 배치 건너뜀(비트 결정성 전제) |
| retrospective-best-checkpoint | training-loop | 고정 스텝 수로 끝까지 돌리며 최고 N 개 체크포인트를 유지하고 끝난 뒤 고른다(능동적 조기 종료 불필요) |
| reuse-linesearch-evaluation | training-loop | 라인서치 마지막 평가의 (값, 기울기)를 다음 반복 상태로 그대로 사용 |
| rl-generation-pause-weight-sync | training-loop | RL 학습기용 생성 일시정지·진행 중 요청 중단/재개·가중치 갱신 RPC 제어기 |
| rollout-length-curriculum | training-loop | 학습 롤아웃 길이 T 를 선형으로 늘리는 커리큘럼(T → T-max, curriculum-frac 지점에 도달) |
| rtf-zero-unthrottled | training-loop | 실시간 배수 0 이면 스텝 간 대기 없이 최대 속도 |
| sim-clock-scaling | training-loop | ClockSpeed 로 시뮬 시계를 벽시계보다 빠르게(ScalableClock), 스텝 시계(SteppableClock)로 고정 dt 진행 |
| skip-already-evaluated | training-loop | 이미 평가된 개체는 다시 평가하지 않음 |
| skip-recompile-when-unchanged | training-loop | 모델이 안 바뀌면 에피소드마다 MJCF 재컴파일을 건너뜀(recompile_mjcf_every_episode=False) |
| skip-trivial-hooks | training-loop | 엔티티 훅 중 본문이 비어 있는 함수(바이트코드 비교)는 등록에서 빼 호출 오버헤드 제거 |
| sparse-teacher-logit-distillation | training-loop | 증류 시 토큰당 교사 로짓 256개만 교사 확률로 샘플 |
| steppable-clock-lockstep | training-loop | 실시간 클록과 외부 스텝 클록(ContinueForNBaseSteps·ContinueUntilSimTime)을 분리해 학습 측이 시간을 소유 |
| streaming-minibatch-rl-train | training-loop | 궤적이 미니배치만큼 모이면 즉시 forward_backward — 전체 배치 대기 없이 샘플링과 학습을 한 반복 안에서 겹침 |
| subepisode-reference-precompute | training-loop | 기준 신호를 하위 에피소드 길이만큼 한꺼번에 생성해 두고 스텝마다 인덱스로 읽음 |
| substep-processor-pipeline | training-loop | 지연·잡음·드롭아웃을 하위 스텝 주파수의 명령/측정 처리기로 배치 텐서에서 적용(도메인 랜덤화를 GPU 에서) |
| timeout-bootstrap | training-loop | TimeLimit 절단 시 terminal_observation 의 가치로 보상 부트스트랩 |
| train-inference-mismatch-is-correction | training-loop | 롤아웃 엔진과 학습 엔진의 로그확률 차이를 절단·마스크 중요도 비율로 보정(TIS/MIS) |
| unchecked-fast-path-ops | training-loop | 검사 있는 공개 API와 검사 없는 fast_* 핫패스 함수를 분리 |
| vecnormalize-stats-persist | training-loop | VecNormalize 관측·보상 정규화 통계를 저장·재로드(평가·재개 일관성) |
| vectorized-goal-reward-relabel | training-loop | 보상 함수를 (달성 목표, 원하는 목표) 순수 함수로 외부화 — 배치 재라벨링 |
| analytic-gradient-vectorized | vectorization | 불확실성 기울기를 해석식 + einsum 으로 질의점 일괄 계산 |
| batched-cfg-doubling | vectorization | 분류기 없는 안내(CFG)의 조건·무조건 두 번 평가를 배치 두 배 한 번으로 |
| batched-element-matrices-einsum | vectorization | 요소별 국소 강성·변환을 루프 대신 (요소, 12, 12) 배치 einsum으로 |
| batched-frequency-linear-solve | vectorization | 주파수 축 전체를 einsum 교차스펙트럼 + 배치 np.linalg.solve 한 번 |
| batched-hyperparameter-population-eval | vectorization | 하이퍼파라미터 후보 J개를 쌓아 한 번의 일괄 Cholesky/GLS 로 평가 |
| batched-masked-bracket-root | vectorization | 스테이션별 스칼라 근찾기를 배열로 묶음 — 64점 격자에서 부호변화 브래킷 |
| batched-primal-derivative-contraction | vectorization | 순환(gamma)과 5개 안정성 미분(alpha |
| batched-stateless-evaluate | vectorization | 인스턴스 상태 변경 없는 배치 평가 경로(fast_evaluate)로 객체 갱신 오버헤드 제거 |
| batched-sweep-single-call | vectorization | 격자 전체 조건을 한 배열로 쌓아 해석 한 번에 평가 |
| conv1d-gae | vectorization | γλ 기하급수 필터를 만들어 TD 오차 시퀀스에 conv1d 로 GAE 계산(궤적 분할·패딩, 임계값 아래 항 절단) |
| einsum-vectorized-biot-savart | vectorization | einsum·브로드캐스트로 Biot-Savart 영향 행렬 일괄 계산 |
| group-by-type-vmap | vectorization | 바디·액추에이터를 (관절 유형, 트리 레벨) 키로 묶어 그룹마다 vmap — 순차 트리 순회를 균질 배치로 |
| horner-elemental-thermo-fit | vectorization | 9계수 NASA 열역학 다항식과 도함수를 공유 logT 인자를 받는 Fortran elemental Horner 형식으로 작성해 거듭제곱 호출 제거 및 벡터화… |
| lane-batched-bitwise-eval | vectorization | K 레인 배치 평가·배치 접선 스윕 - 레인별 누적 순서를 스칼라와 같게 해 비트 동일 보장, 레인 폭은 테이프 모양으로 비용 모델 선택 |
| memory-bounded-chunked-vlm | vectorization | 32 MiB 작업 메모리 상한 청킹과 공유변 중복 허용으로 NumPy 전면 벡터화 Biot-Savart 영향계수 조립 |
| multi-re-vectorized-surrogate-batch | vectorization | 호환되는 다중 레이놀즈 수 폴라를 하나의 (N_re*N_alpha, 25) 행렬로 묶어 단일 GEMM 배치 추론 후 슬라이스 분배 |
| pairwise-broadcast-interactions | vectorization | 다중 에이전트 상호 판정(거리·각도·명중)을 [n,n] 브로드캐스트 한 번으로 |
| prefix-scan-vectorization | vectorization | 순차 재귀를 누적 XOR(scan) 한 번으로 벡터화 |
| simd-loopvectorization-eval | vectorization | 식 트리 평가에 LoopVectorization(turbo) SIMD + Bumper 범프 할당기(실험적) |
| simd-stage-pairing | vectorization | 서로 독립인 RK 단계 두 개를 SIMD 벡터 하나로 묶어 RHS 동시 평가 |
| stack-postfix-program-execution | vectorization | 전위 토큰을 역순 스택으로 실행해 데이터 전체에 벡터화 평가 |
| time-vectorized-trajectory | vectorization | 시간축 전 노드를 한 벡터로 동시 계산(시간 루프 대신 num_nodes 배열 + 적분 행렬) |
| vectorized-acquisition-local-search | vectorization | 획득함수 최적화를 벡터화 전략(Eagle/무작위) + jax.lax.fori_loop 로 jit 한 번에(제안 배치 25, 최대 75,000 평가) |
| vectorized-ode-all-nodes | vectorization | ODE 컴포넌트를 num_nodes 축 벡터화 — 모든 배치점에서 한 번의 호출로 평가, 대각 Jacobian 은 rows=cols=arange 로 선언 |
| vectorized-population-eval | vectorization | 개체군 전체를 한 번에 평가(벡터화 Problem), 원소별은 starmap/joblib/GPU 러너로 |
| vectorized-segment-id | vectorization | diff→ne(0)→cum_sum 식 하나로 구간(이벤트) 번호 부여 |
| zobrist-xor-reduce | vectorization | 반복 국면 판정용 Zobrist 해시를 테이블 gather + lax.reduce(bitwise_xor) 로 계산, 이력 배열과 일괄 비교 |
| agent-rules-file | verification | 사용자 교정을 rust/RULES.md 에 한 문장 규칙으로 쌓아 모든 에이전트 프롬프트에 포함, 정체(stall) 감지 시 멈추고 사용자에게 질문 |
| allocation-budget-test | verification | LimitMalloc 가드로 시뮬레이터 AdvanceTo 중 힙 할당 0회를 테스트로 강제 |
| ambiguity-fallback-exact-path | verification | 반올림이 결과를 바꿀 수 있는 애매한 경우(스침·끝점·동거리)만 느린 단일 센서 경로로 — 배치 결과는 비트 동일 보장 |
| anti-cheat-port-checks | verification | 기록값 하드코딩·원본 실행·다른 프로그램 실행·기록 파일 읽기·테스트/assert 감소·unwrap/panic·과대 줄 수를 gate 에서 거부 |
| atomic-order-nondeterminism-budget | verification | GPU atomicAdd 순서 차이는 ~1e-15 로 허용, 비트 일치는 별도 빌드 옵션 |
| bagged-ensemble-validation | verification | 부트스트랩 SINDy 앙상블(20개) + 검증 데이터 MSE 로 발산 멤버 제외, 평균/중앙값/무작위 계수 선택 |
| bagging-ensemble-sparse-regression | verification | 데이터 배깅·라이브러리 앙상블로 희소 모델 강건화 |
| batch-invariant-kernels | verification | 배치 불변 커널 — 축소 순서가 배치 크기에 따라 바뀌지 않도록 split-K/stream-K 금지 |
| beat-baseline-perf-test | verification | 성능 회귀 테스트 = 감싼 기준 알고리즘보다 큰 여유로 더 좋아야 통과 |
| bit-accurate-python-golden-model | verification | RTL 고정소수점 연산을 파이썬 정수로 그대로 흉내 낸 비트 정확 참조 모델로 공동 시뮬레이션 |
| bitwise-deterministic-rl | verification | 결정적 추론(SGLang)+Megatron 결정 모드+NCCL Ring·cuBLAS 작업공간 고정으로 RL 실험 비트 재현 |
| bootstrap-uncertainty-ranges | verification | 부트스트랩으로 고유값·부분공간 거리 신뢰 구간 |
| check-out-of-bound-debug | verification | 디버그 모드에서 컴파일러가 모든 전역 인덱스에 범위 검사 삽입 |
| commit-bisection-regression | verification | 야간 A/B에서 지표 변화가 7%를 넘으면 두 커밋 사이를 이분 탐색해 성능 회귀 커밋 특정 |
| compile-time-conformance-check | verification | 포트·상태 스키마 및 타입 적합성 검사를 @generated 코드 생성 시점에 결정해 정상 경로 비용 0화 |
| complex-step-derivative-check | verification | 복소 스텝 빌드(TacsScalar=complex)로 기계 정밀도 미분 검증 |
| coord-check-verification | verification | coord check — 폭을 바꿔가며 몇 스텝 학습 후 층별 활성값 평균 크기(l1)가 폭에 무관한지 그려 매개변수화 버그 검출 |
| counter-based-rng | verification | 카운터 기반 Philox/Threefry 난수(키+카운터, 상태 저장 없음) |
| dataset-checksum-verify | verification | 데이터셋 내려받기 후 md5/sha256 체크섬으로 입력 동일성 검증 |
| derivative-check-utility | verification | 사용자 기울기·Hessian 을 유한차분과 대조하는 유틸 |
| deterministic-atomics-scatter-sort | verification | 부동소수 원자 누적은 scatter-sort-reduce로, 카운터 할당 원자는 기록→정렬→scan→실행 2패스로 바꿔 실행마다 비트 동일 |
| deterministic-ordered-merge | verification | 병렬 결과를 모델 순서로 조립하고 추적 로그도 캡처했다가 순서대로 재생해 직렬 결과와 비트 동일 |
| deterministic-per-particle-rng | verification | 병렬 영역에서 입자별 결정론적 난수 생성기(기본 시드 파생) |
| deterministic-reduction | verification | atomicAdd 대신 공유메모리 블록 트리 축소 + 2단 reduce 로 비트 결정적 합 |
| differential-fuzzing | verification | 새 시드로 원본과 이식본을 동시에 돌려 기록이 놓친 불일치를 찾고 --keep 으로 케이스에 추가 |
| doc-snippet-regression-test | verification | 문서(스킬 참고자료) 코드 블록을 AST로 추출해 CPU 가짜 객체로 회귀 테스트 |
| domain-gated-fast-path | verification | 범용 참조 구현 하나 + 정확한 타입·dtype·크기 영역에서만 켜지는 고속 경로, 영역 밖이면 자동 폴백, 공개 API 불변 |
| dual-backend-env-switch | verification | numpy/순수 파이썬 배열 백엔드를 환경변수로 강제 선택해 양쪽 모두 테스트 |
| early-stopping-replay-audit | verification | 과거 실험 데이터를 재생해 '최고 시행이 조기 종료됐을지'와 절감량을 사전 추정 |
| equivalent-param-remap-hook | verification | 최적화 모듈이 원본 가중치를 그대로 받도록 state_dict 로드 훅으로 파라미터 변환 |
| exact-op-precision-consistency | verification | 같은 결정을 내리는 연산들은 같은 정밀도(fp32)로 통일, 근사 top-k 대신 정확 top-k — 약간의 효율 손해 감수 |
| fd-step-size-ladder | verification | 유한차분 민감도의 스텝 크기를 사다리로 스캔해 선택하고 근거 파일로 저장 |
| file-end-marker-sync | verification | 외부 프로그램이 쓴 파일을 크기 안정 + 끝 표식 둘 다로 완료 판정 |
| float-relative-tolerance-parity | verification | 부동소수는 /e-a/ <= tol*max(/e/,/a/,1) 로만 느슨하게, 1e-6 초과는 명시 허가, 정수·문자열·3 vs 3.0 은 정확히 |
| forbid-cuda-sync-guard | verification | 핫 경로를 forbid_cuda_sync() 스코프로 감싸 torch.cuda.set_sync_debug_mode('error') |
| formal-verification-cdc | verification | SymbiYosys 형식 검증으로 클록 도메인 교차·제어 FSM 속성 증명 |
| formally-verified-profiler-core | verification | 샘플러·귀속 로직을 Lean으로 형식 증명하고 추출 코드와 대조 |
| graph-address-census | verification | CUDA Graph가 구운 모든 텐서의 data_ptr·shape를 리셋 전후로 조사해 재바인딩(p.data=...)을 단언으로 차단 |
| harmonic-mean-nan-guard | verification | 이웃 둘 다 k=0 일 때 조화평균 0/0 NaN 을 조립 직후 nan_to_num 으로 0 처리 |
| held-out-replay-cases | verification | 기록 호출의 5번째마다(k%5==4) 에이전트에게 숨기고 verify 때만 재생, 실패 시 값은 '(held out) f(…)' 로 가림 |
| held-out-workload-variants | verification | 제출 후 무작위로 뽑는 숨은 워크로드 변형(구조·정규화 변경)으로 기준 과적합 튜닝 방지 |
| independent-oracle-tests | verification | 90 개 부품을 해석해(69)·독립 커널 FreeCAD(21)와 부피·면적·무게중심·bbox(상대 1e-3)·Hausdorff 거리로 대조 |
| index-derived-seeding | verification | 시뮬 i 의 난수 시드를 (스터디 시드, 인덱스)에서 유도해 직렬·병렬·워커 수와 무관하게 같은 입력 |
| known-failures-ratchet | verification | known-failures.txt 에 넣은 케이스가 통과하기 시작하면 gate 실패(줄 삭제 요구) — 목록은 줄기만 함 |
| large-paired-result-audit | verification | 최적화 전후 결과를 17,372쌍(34,744회 호출) 독립 감사로 확인. 수렴 손실 없음, 외부 반복 수 변화 없음, 목적값 최대 차이 0.0 |
| local-rng-streams | verification | 전역 RNG 대신 호출마다 지역 생성기 |
| no-silent-skip-bench | verification | 필요한 장치가 없거나 설정 실패 시 벤치·테스트가 통과로 둔갑하지 않게 |
| ood-confidence-mahalanobis | verification | 학습 입력분포 마할라노비스 거리로 신뢰도 출력 보정 |
| parity-assert-before-bench | verification | 속도 비교 전 컴파일판·GPU판이 일반판과 출력·기울기가 같은지 assert |
| peak-relative-tolerance | verification | float 은 rel 1e-9, 절대 허용은 같은 리스트·배열 최대 크기 기준(1e-9*scale) |
| physics-divergence-guard | verification | MuJoCo 경고(발산)를 예외로 바꾸고 리셋 실패 시 재시도 |
| recorded-call-replay-parity | verification | 실제 워크로드를 다시 돌려 핫 함수의 실제 호출을 최대 500개 기록 |
| reduction-order-nondeterminism | verification | 부동소수 덧셈 순서·atomicAdd로 축약 결과가 달라짐을 보여 결정성·정밀도 정책을 정하기 |
| reference-convergence-points | verification | 배치 크기별 다중 시드 기준 수렴점(RCP) 로그로 제출 수렴 속도의 정상 범위 판정 |
| reversible-marked-block-swap | verification | 원본 모듈 끝에 표시 블록을 덧붙여 함수를 교체 |
| sdc-deterministic-replay-checksum | verification | 지표가 수상한 스텝을 결정적으로 즉시 재실행하고 장치별 중간 체크섬을 비교해 조용한 데이터 손상(SDC) 장치를 몇 분 안에 특정 |
| seeded-bit-reproducible-stochastic | verification | 모든 확률적 진입점에 seed, 고정 seed 면 비트 재현 |
| shadow-dual-run | verification | 원본과 이식본을 나란히 돌려 원본 결과를 반환하고 불일치만 저널에 기록(MODE=old/shadow/new, 단위별 킬 스위치) |
| source-fingerprint-staleness | verification | 기록 시점 원본 소스 해시(sha256)를 state.json 에 두고 바뀌면 stale 경고·enable/check 실패 |
| static-batch1-shape-constraint | verification | NPU 컴파일은 배치 1·정적 형상만 — 내보낼 때 더미 입력 배치 1로 고정하고 입력 이름 일치 확인 |
| true-on-policy-bitwise-sampler | verification | 샘플러와 학습기를 비트 동일하게 만들어 샘플-학습 로그확률 KL 을 0 으로(중요도 보정 불필요) |
| unpaced-lockstep-seed-batch | verification | 몬테카를로는 페이싱 끄고(--rtf 0) 락스텝으로 돌려 결과를 시드만의 함수로, 시드 하나로 센서·난류 전부 파생 |
| weekly-validator-node-quarantine | verification | 주간 자동 검증기(메모리 테스트, GEMM 스트레스, 노드 내 allreduce 대역)로 불량 노드를 스케줄에서 제외 + 5분 주기 체크포인트 |
| adaptive-step-continuation | warm-start-continuation | 갱신 크기 기반 적응 Δt·파라미터 임베딩(성공 ×1.2, 실패 ×0.5), Newton 감쇠 1.0에서 ×1.2 성장 |
| analytic-initial-guess | warm-start-continuation | 진공(무항력) 해석해로 초기값 → LM 소수 반복 |
| arc-length-continuation | warm-start-continuation | 원통형/지라섹 호장 연속법 + 판별식 음수 시 호장 반감 |
| as-rti-advanced-step | warm-start-continuation | AS-RTI — 예측 상태로 준비 단계에서 레벨 A~D(선형계 재사용~완전 반복)만큼 추가 반복 |
| bagging-warm-start-parallel | warm-start-continuation | BOP-DMD 부트스트랩 시도를 초기 해로 warm start, Dask 로 병렬 |
| bitwise-key-factor-reuse | warm-start-continuation | QP 헤시안의 패턴과 값을 to_bits 로 완전 비교해 같으면 Cholesky 분해를 재사용하고, 회전 전 역행렬은 호출 간 재사용이 확인된 뒤에만 캐시로 승격 |
| coarse-solve-then-refine-restart | warm-start-continuation | 거친 메시 1차 풀이 → 장(field) 매핑 → 세분화 → 재스냅 후 2차 풀이 |
| coarse-to-fine-warm-start | warm-start-continuation | 격자 세분 반복마다 이전 해를 새 격자로 보간해 초기값(재풀이) |
| complexity-continuation-schedule | warm-start-continuation | 메시 복잡도를 단계별로 고정→점진 전이(2배)하는 연속법 일정 |
| contact-warm-start | warm-start-continuation | 이전 프레임 접촉 임펄스로 웜스타트 + 바이어스 없는 완화 패스 |
| dynamically-consistent-cold-guess | warm-start-continuation | 냉시작 추정은 직선 보간보다 '제자리 정지'(동역학적으로 일관된) 궤적 |
| elliptic-initial-guess | warm-start-continuation | 타원 순환 분포로 초기값 |
| feasibility-driven-multiple-shooting | warm-start-continuation | 다중 사격 갭을 남긴 채 시작해 선탐색으로 갭과 비용을 함께 줄이는 FDDP(+ 스레드 수 기반 하이브리드 사격 구간) |
| first-step-normalization | warm-start-continuation | 곡률 정보 없는 첫 스텝은 1//d/, 이후는 alpha=1 로 시작 |
| freeze-variables-as-parameters | warm-start-continuation | 변수 범주 동결을 파라미터로 — 재구성 없이 값만 교체 |
| history-hotstart-replay | warm-start-continuation | 이력 파일로 핫스타트 — 이전 실행의 평가를 순서대로 재생 |
| hotstart-coldstart-freshstart-api | warm-start-continuation | 생성 C API 에 hotstart/coldstart/freshstart 세 가지 초기화 경로 |
| incremental-persistent-update | warm-start-continuation | 영속 솔버 인터페이스가 추가·삭제·변경된 제약/변수/파라미터만 솔버에 반영(검사 항목별 끄기 옵션) |
| krylov-subspace-recycling | warm-start-continuation | FGCRODR로 재시작 사이 조화 Ritz 벡터 부분공간을 재활용(deflation) |
| lagged-term-extrapolation | warm-start-continuation | 과도 해석에서 플럭스·점성 등 지연 항을 CN 이면 이전 두 스텝에서 외삽해 비선형 반복 대신 사용 |
| lhs-initial-guess-screening | warm-start-continuation | 라틴 하이퍼큐브 표본 중 잔차가 가장 작은 것을 초기값으로 |
| load-continuation-step-halving | warm-start-continuation | 하중 계수 σ를 0→1로 올리는 연속법, 수렴 실패 시 스텝 반감·이전 상태 복원, 최소 스텝에서 정지 |
| miqp-warm-start | warm-start-continuation | 혼합정수 최적 부분집합 선택(MIOSR)을 이전 계수로 웜스타트 |
| ml-warm-start-solver | warm-start-continuation | ML 대리모델 예측을 포텐셜 유동과 섞어 고충실도 솔버 초기값으로(하이브리드 초기화) |
| multistart-lhs-hyperparam | warm-start-continuation | GP ARD 하이퍼파라미터를 여러 무작위 시작점에서 배치 최적화하고 상위 몇 개를 앙상블 |
| neighbor-solution-warm-start | warm-start-continuation | 이전 탐색 데이터(DataFrame)로 캐시·SMBO 학습 데이터를 웜스타트 |
| nominal-snapshot-fork | warm-start-continuation | 단계형 실행 - 공칭 시나리오를 한 번 돌리며 고장 주입 시각(ctimes)마다 모델 사본을 저장하고 |
| param-sweep-warm-start | warm-start-continuation | 파라미터 스윕에서 직전 해로 다음 풀이 웜스타트(연속법) |
| persistent-backend-parameter-update | warm-start-continuation | 재풀이 시 모델·솔버를 재구성하지 않고 MOI.Parameter 값만 갱신(지속 백엔드) |
| persistent-subproblem-modify-rhs | warm-start-continuation | 부분문제 제약을 한 번만 추가하고 우변만 바꿔 재사용 |
| phase-restart-checkpointing | warm-start-continuation | 세대마다 알고리즘 상태(alg_data CSV, 구버전 pkl)와 힘 데이터를 저장하고 warm_start_generation 에서 재개 |
| physics-informed-initial-guess | warm-start-continuation | 반복 해법 초기값을 하중 방향 선형 온도 분포 i/(len_x-1) 로(주기 섭동 문제는 0) |
| picard-then-newton | warm-start-continuation | Picard 몇 번 후 Newton 으로 전환 + 완화 계수 스케줄 |
| preconditioner-reuse-rebuild-threshold | warm-start-continuation | AMG 계층을 재사용하다 반복 수가 문턱을 넘으면 재구축 |
| quasi-newton-coupling-reuse | warm-start-continuation | 고정점 결합 반복을 IQN-ILS 준뉴턴 + 과거 시간창 열 재사용 + QR 필터로 가속 |
| scoped-bitexact-run-memo | warm-start-continuation | 한 편집 해법 범위 안에서만 LM 실행을 읽는 모든 입력(스케치·배치·값·시작점 비트·반복 상한)의 해시로 기억 |
| search-direction-heuristic | warm-start-continuation | 운전 조건(Vx, Vy 부호)에 따라 사분면 탐색 순서·괄호 탐색 방향을 바꿔 첫 사분면에서 근을 찾게 함 |
| shifted-warm-start-mpc | warm-start-continuation | 10 Hz 재계획 CEM MPC — 이전 분포를 0.1 s 밀어 시작, 기동 라이브러리 시드, 엘리트 평균·분산 2회 갱신, C++ 축소 예측기 |
| skip-rebuild-when-unchanged | warm-start-continuation | 메쉬 불변·위상 유지 스텝은 재구축 생략, 셋업 재사용 |
| solver-cache-reinit | warm-start-continuation | init으로 만든 솔버 캐시를 reinit!(u0, p, 경계)로 재사용해 반복 풀이·웜스타트 |
| solver-warm-start | warm-start-continuation | SIMP 반복마다 이전 변위로 CG 웜 스타트, 최대 고유값 추정 power iteration 도 저장된 고유벡터에서 재시작(콜드 8회 → 웜 3회) |
| subspace-warm-start-pem | warm-start-continuation | 부분공간 식별(N4SID) 해를 PEM 비선형 최적화 초기값으로 |
| time-window-marching | warm-start-continuation | 시간 영역을 창으로 나눠 순차 학습, 앞 창 끝 예측을 다음 창 초기조건으로 |
| warm-start-center-sample | warm-start-continuation | 근접 샘플 병렬 평가 시 중심 샘플 해로 나머지 웜스타트, skip 메커니즘으로 공통 계산 재사용 |
| warm-start-hpo-from-previous-trials | warm-start-continuation | 관련 과거 실험 데이터로 다중 과제 GP 를 학습하는 전이학습 어댑터(과제 선택 교차검증 포함) |
| warm-start-seed-rollback | warm-start-continuation | EqSolution 워크스페이스와 마지막 수렴 시드(온도·몰수·활성 응축상)를 스윕 간 재사용하고 비수렴 시 안전 시드로 자동 롤백 |
| warm-started-continuation-sweep | warm-start-continuation | T2 양력계수 스윕에서 직전 수렴 받음각을 초기 추정으로 재사용하고 최초 실패 시 냉시동 재시도 없이 경계 구간만 세분화 |
| lazy-set-const-dirty-level | preprocessing-reduction | 모델 상수 변경을 더러움 수준으로 표시해 두고 필요한 만큼만 다시 계산 |
| privileged-clean-measurements | training-loop | 비평가(critic)에는 잡음 없는 특권 관측을, 정책에는 잡음 관측을 분리해 공급 |
| tf32-cudnn-autotune | precision | TF32 matmul 허용과 cuDNN 오토튠을 켜서 합성곱·행렬곱 가속 |
| inference-mode-eval | postprocessing-reduction | 평가·롤아웃을 inference_mode 로 돌려 autograd 기록 비용 제거 |
| tracy-optional-profiling-zones | diagnose | Tracy 프로파일링 구역을 선택적으로 켜 오버헤드 없이 핫스팟 확인 |
| clear-memory-between-benchmarks | measurement | 벤치마크 사이에 GPU 메모리·캐시를 비워 측정 간 간섭 제거 |
