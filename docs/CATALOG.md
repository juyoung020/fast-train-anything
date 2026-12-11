# 기법 카탈로그 (분류별)

`tfa build`가 생성. 저장소 수 = 이 기법이 근거와 함께 확인된 저장소 수.

## diagnose

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`layered-profiling`](../ontology/techniques/layered-profiling.md) | 함수 데코레이터로 NVTX 범위(@nvtxp)와 MPI 리듀스되는 채널 타이머(@cr, 호출 수·min·max·합) 계측 | developer-time, gpu-idle, host-sync, measurement-error, pcie-transfer, python-overhead | 12 |
| [`amdahl-split-timing`](../ontology/techniques/amdahl-split-timing.md) | 프로파일로 모델 선택이 87% 임을 찾고 단계별 비용 모델 문서화 | developer-time, measurement-error | 10 |
| [`roofline-analysis`](../ontology/techniques/roofline-analysis.md) | 프로파일의 유용 FLOP·바이트 합으로 커널별 루프라인 위치 계산 | communication, compute-bound, launch-overhead, measurement-error, memory-bandwidth | 6 |
| [`effective-bandwidth-metric`](../ontology/techniques/effective-bandwidth-metric.md) | 읽기·쓰기 바이트 선언으로 GB/s와 피크 대비 %를 자동 계산 | measurement-error, memory-bandwidth | 5 |
| [`preflight-memory-budget`](../ontology/techniques/preflight-memory-budget.md) | 할당 전에 필요 메모리를 배열 단위로 계산해 상한·기계 한도와 비교, 거부 메시지에 바꿀 것 제시 | activation-memory, developer-time, memory-capacity | 5 |
| [`straggler-rank-detection`](../ontology/techniques/straggler-rank-detection.md) | 지배적 통신 커널의 시작 시각 편차로 느린 랭크 찾기 | load-imbalance, straggler | 3 |
| [`perf-event-counter-groups`](../ontology/techniques/perf-event-counter-groups.md) | 이벤트를 하드웨어 카운터 수에 맞춘 그룹으로 묶어 동시 측정(비율 정확도 확보) | cache-miss, instruction-throughput, measurement-error | 2 |
| [`allocation-count-diagnostics`](../ontology/techniques/allocation-count-diagnostics.md) | 조립 루프를 @allocations 로 감싸 할당 수를 매번 측정·경고(희소 패턴 성장 중·병렬 고정비는 제외) | memory-roundtrip, python-overhead | 1 |
| [`async-activity-buffer-tracing`](../ontology/techniques/async-activity-buffer-tracing.md) | CUPTI 활동 레코드를 고정 크기 비동기 버퍼로 받아 계측 오버헤드 최소화 | host-sync, measurement-error | 1 |
| [`cache-upper-bound-headspace`](../ontology/techniques/cache-upper-bound-headspace.md) | 배치를 메모리에 캐시해 로딩 비용 0 일 때의 학습 속도(상한)를 먼저 재고 최적화 여지를 판단 | dataloader-stall, measurement-error | 1 |
| [`collective-flight-recorder`](../ontology/techniques/collective-flight-recorder.md) | NCCL flight recorder(집합 통신 링버퍼 기록) + 온라인 설정 변경 추적 + 느린 랭크 탐지로 멈춤 원인 빠르게 찾기 | gpu-idle, straggler | 1 |
| [`comm-comp-overlap-ratio`](../ontology/techniques/comm-comp-overlap-ratio.md) | 통신 커널 시간 중 계산과 겹친 비율을 누적 상태 스윕으로 계산 | communication | 1 |
| [`complexity-fit-bigo`](../ontology/techniques/complexity-fit-bigo.md) | 여러 입력 크기 결과를 O(1)/O(N)/O(NlogN)/O(N^2)/O(N^3)에 최소제곱 맞춤하고 RMS 보고 | algorithmic-complexity | 1 |
| [`copy-volume-sampling`](../ontology/techniques/copy-volume-sampling.md) | memcpy 복사 바이트를 샘플링해 줄별 복사량(MB/s)으로 숨은 데이터 복사 노출 | memory-bandwidth, pcie-transfer, serialization | 1 |
| [`cpu-gpu-correlation-linking`](../ontology/techniques/cpu-gpu-correlation-linking.md) | CPU 런치와 GPU 실행을 correlation id·외부 correlation으로 이어 연산자별 GPU 시간 귀속 | launch-overhead | 1 |
| [`cpu-headroom-noisy-neighbour`](../ontology/techniques/cpu-headroom-noisy-neighbour.md) | 데이터 로딩 CPU 사용률을 40% 이하로 유지 — CPU 가 바쁘면 GPU 커널 실행이 늦어져 학습이 느려짐 | gpu-idle, launch-overhead, thread-oversubscription | 1 |
| [`device-choice-benchmark`](../ontology/techniques/device-choice-benchmark.md) | CPU 8코어 대 GPU(A40/A5000) 스텝 시간을 재 전체 런 시간을 환산해 장치 선택 | wallclock-eval-cost | 1 |
| [`dry-run-workload-dump`](../ontology/techniques/dry-run-workload-dump.md) | dry_run 으로 작업량(점유 셀·광선 수)만 덤프해 알고리즘 A/B | developer-time | 1 |
| [`ecm-performance-model`](../ontology/techniques/ecm-performance-model.md) | ECM 모델: max(T_OL, Σ T_nOL)로 캐시라인당 사이클 예측, 메모리 버스 활용률로 포화 코어 수 계산 | cache-miss, compute-bound, memory-bandwidth | 1 |
| [`folded-stack-aggregation`](../ontology/techniques/folded-stack-aggregation.md) | 샘플 스택을 'a;b;c 횟수' 한 줄로 접어 도구 간 공통 형식으로 집계 | algorithmic-complexity, python-overhead | 1 |
| [`framework-overhead-pct`](../ontology/techniques/framework-overhead-pct.md) | 같은 env 수로 순수 물리 스텝 SPS(디시메이션 정규화)와 env.step SPS 를 각각 sync 로 감싸 재고 overhead% = 100(1 - env/physics) | measurement-error, postprocessing-cost, python-overhead | 1 |
| [`gil-idle-aware-sampling`](../ontology/techniques/gil-idle-aware-sampling.md) | OS 스레드 상태와 GIL 보유 스레드를 함께 읽어 유휴·GIL 대기 샘플을 분리 | dataloader-stall, python-overhead | 1 |
| [`gpu-clock-boost`](../ontology/techniques/gpu-clock-boost.md) | nvidia-smi boost-slider --vboost 1로 메모리 클럭을 낮추고 코어 클럭을 올림(계산 바운드 LLM용) | compute-bound | 1 |
| [`gpu-idle-time-taxonomy`](../ontology/techniques/gpu-idle-time-taxonomy.md) | GPU 유휴 시간을 호스트 대기·커널 간 지연·기타로 분류 | gpu-idle, host-sync, launch-overhead, python-overhead | 1 |
| [`hw-counter-derived-metrics`](../ontology/techniques/hw-counter-derived-metrics.md) | 하드웨어 카운터 이벤트 묶음과 공식으로 FLOP/s·DRAM 대역폭·연산 강도·벡터화율을 계산 | compute-bound, instruction-throughput, memory-bandwidth | 1 |
| [`inject-solver-runtime-stats`](../ontology/techniques/inject-solver-runtime-stats.md) | 생성 코드를 정규식으로 패치해 솔버 실행 시간·상태 통계 구조체와 QP 실패 조기 반환 삽입 | correctness-risk, measurement-error | 1 |
| [`isolated-pipeline-benchmark`](../ontology/techniques/isolated-pipeline-benchmark.md) | 합성 데이터로 목표 스텝 시간을 재고 standalone_dataloader로 데이터 적재만 따로 재서 데이터가 병목인지 판정 | dataloader-stall, measurement-error | 1 |
| [`kernel-sequence-mining`](../ontology/techniques/kernel-sequence-mining.md) | 자주 반복되는 커널 열을 찾아 융합 후보로 표시 | launch-overhead, memory-roundtrip | 1 |
| [`kv-cache-memory-estimate`](../ontology/techniques/kv-cache-memory-estimate.md) | GGUF 헤더·명령줄로 가중치/KV(토큰당 바이트×컨텍스트)/계산 버퍼 추정 | kv-cache-memory, memory-capacity | 1 |
| [`latency-split-queue-device`](../ontology/techniques/latency-split-queue-device.md) | 지연을 전체 latency·장치 실행 시간·큐 대기 시간으로 나눠 평균·표준편차·횟수 기록 | gpu-idle, measurement-error | 1 |
| [`launch-delay-stats`](../ontology/techniques/launch-delay-stats.md) | CPU 런치 API와 GPU 커널을 correlation id로 짝지어 런치 지연·짧은 커널 통계 | launch-overhead | 1 |
| [`loop-carried-dependency-analysis`](../ontology/techniques/loop-carried-dependency-analysis.md) | 레지스터·메모리 의존 그래프(DAG)의 최장 경로와 반복 간 의존 사이클 지연으로 지연 바운드 판정 | instruction-throughput, latency-bound | 1 |
| [`marker-region-counters`](../ontology/techniques/marker-region-counters.md) | 코드 구간 마커(LIKWID_MARKER_START/STOP)로 관심 구간만 카운터 측정 | measurement-error | 1 |
| [`null-injection-zero-cost-annotation`](../ontology/techniques/null-injection-zero-cost-annotation.md) | 계측 함수 포인터가 도구 미주입 시 NULL — 주석 호출 비용을 분기 하나로, 초기화는 원자적 1회 | lock-contention, measurement-error | 1 |
| [`on-demand-trace-trigger`](../ontology/techniques/on-demand-trace-trigger.md) | 실행 중 작업에 설정 파일·데몬으로 추적을 원격 촉발 | developer-time | 1 |
| [`out-of-process-sampling`](../ontology/techniques/out-of-process-sampling.md) | 대상 프로세스 메모리를 외부에서 읽어 스택 샘플링(계측 코드 없이) | measurement-error, python-overhead | 1 |
| [`pairwise-regroup-straggler-precheck`](../ontology/techniques/pairwise-regroup-straggler-precheck.md) | 학습 전 노드를 짝지어 DDP 과제 실행 → 느린 노드를 빠른 노드와 다시 짝지어 2회 모두 느린 노드를 straggler 로 판정 | straggler | 1 |
| [`per-chip-batch-comm-roofline`](../ontology/techniques/per-chip-batch-comm-roofline.md) | 통신 한계 판정식: bf16 matmul 은 토큰 배치>240 이어야 계산 묶임, FSDP/DP 는 장치당 배치 < 2550/M_X 면 통신 묶임, TP 는 Y > M_Y·F/2550, 최적 FSDP X=sqrt(B/F·M_X/M_Y·N) | communication, measurement-error | 1 |
| [`per-process-vram-attribution`](../ontology/techniques/per-process-vram-attribution.md) | 프로세스별 VRAM·GPU 활동 귀속(OS 카운터·NVML·DRM fd 스캔) | measurement-error, memory-capacity | 1 |
| [`per-step-exec-time-logging`](../ontology/techniques/per-step-exec-time-logging.md) | 매 제어 주기 RK4+제어 알고리즘 실행 시간(µs)을 측정해 로그 | tail-latency | 1 |
| [`portability-blockers`](../ontology/techniques/portability-blockers.md) | 핫스팟마다 I/O·난수·전역 상태·엔트리 스크립트 소재 등 이식 차단 사유를 붙이고 헬퍼의 차단 사유를 호출자에 전파 | correctness-risk, developer-time | 1 |
| [`queue-stats-bottleneck-locate`](../ontology/techniques/queue-stats-bottleneck-locate.md) | 단계 사이 큐의 점유·대기 시간 통계로 병목 단계를 찾음(큐가 차면 뒤 단계, 비면 앞 단계가 병목) | dataloader-stall, measurement-error | 1 |
| [`registered-string-handles`](../ontology/techniques/registered-string-handles.md) | 반복되는 범위 이름을 한 번 등록해 핸들로 재사용(매 호출 문자열 복사 제거), 도메인으로 라이브러리별 분리 | measurement-error | 1 |
| [`signal-deferral-python-native-split`](../ontology/techniques/signal-deferral-python-native-split.md) | 타이머 시그널이 네이티브 호출 동안 지연되는 성질로 줄별 파이썬/네이티브 시간 분리 | python-overhead | 1 |
| [`smallest-layer-first-porting`](../ontology/techniques/smallest-layer-first-porting.md) | GPU 이식은 가속 모드→네이티브 라이브러리→직접 커널 순으로 가장 덜 침습적인 층부터, GPU 네이티브 프레임워크 코드는 그 안에서 최적화 | correctness-risk, developer-time | 1 |
| [`static-port-pressure-throughput`](../ontology/techniques/static-port-pressure-throughput.md) | 명령어별 실행 포트 후보에 부하를 최적 분배해 루프 1회 최소 사이클(처리량 하한) 예측 | compute-bound, instruction-throughput | 1 |
| [`threading-layer-check`](../ontology/techniques/threading-layer-check.md) | Numba 가 느린 workqueue 스레딩 레이어로 떨어지면 UserWarning (TBB/OpenMP 없음 감지), 설정을 디버그 로그로 | launch-overhead | 1 |
| [`threshold-allocation-sampling`](../ontology/techniques/threshold-allocation-sampling.md) | 할당-해제 순변화가 임계(1MB)를 넘을 때만 샘플 기록하는 저비용 메모리 프로파일 | measurement-error, memory-capacity | 1 |
| [`tight-feedback-loop-first`](../ontology/techniques/tight-feedback-loop-first.md) | 고치기 전에 빠르고 결정적이며 실패를 잡을 수 있는 명령 하나부터 만들기 | developer-time, measurement-error | 1 |
| [`topdown-microarch-analysis`](../ontology/techniques/topdown-microarch-analysis.md) | 파이프라인 슬롯을 Frontend·Bad Speculation·Backend(Memory/Core)·Retiring으로 계층 분해해 병목 가지를 따라 내려감 | branch-divergence, cache-miss, instruction-throughput, memory-bandwidth | 1 |
| [`trace-critical-path-attribution`](../ontology/techniques/trace-critical-path-attribution.md) | 트레이스로 CPU 연산자·런치·커널 의존 그래프를 만들고 최장 경로로 병목 종류 판정 | communication, dataloader-stall, host-sync, launch-overhead | 1 |
| [`tracy-optional-profiling-zones`](../ontology/techniques/tracy-optional-profiling-zones.md) | Tracy 프로파일러 존을 데코레이터로, 미설치 시 no-op | measurement-error | 1 |

## kernel-structure

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`substeps-in-kernel`](../ontology/techniques/substeps-in-kernel.md) | 하위 스텝을 lax.scan 으로(unroll 조절) | iteration-count, launch-overhead, memory-roundtrip, numerical-drift, python-overhead | 15 |
| [`lazy-auxiliary-compute`](../ontology/techniques/lazy-auxiliary-compute.md) | 필요 없으면 이상점(ideal point) 계산을 끈다 | algorithmic-complexity, launch-overhead, memory-roundtrip, python-overhead, wallclock-eval-cost | 12 |
| [`hoist-invariant-precompute`](../ontology/techniques/hoist-invariant-precompute.md) | 탐색 변수와 무관한 중간량(성분별 차이)을 한 번만 계산해 재사용 | algorithmic-complexity, instruction-throughput, memory-roundtrip, pcie-transfer, preprocessing-cost, wallclock-eval-cost | 6 |
| [`split-k-stream-k`](../ontology/techniques/split-k-stream-k.md) | 출력 열을 SM 수에 맞춰 stripe 로 나누고 k 축이 갈라진 곳만 전역 락으로 순차 축약(stream-K 류) | load-imbalance, low-occupancy, tail-latency | 6 |
| [`persistent-megakernel-taskgraph`](../ontology/techniques/persistent-megakernel-taskgraph.md) | 지속형 메가커널 + 장치 태스크 그래프 스케줄러 | gpu-idle, host-sync, launch-overhead, low-occupancy, memory-bandwidth | 4 |
| [`split-reduction-two-stage`](../ontology/techniques/split-reduction-two-stage.md) | 출력이 적은 긴 축소를 두 단계(부분합 → 최종합)로 쪼개 SM을 채움 | communication, load-imbalance, lock-contention, low-occupancy, memory-bandwidth | 4 |
| [`thread-per-entity`](../ontology/techniques/thread-per-entity.md) | 스레드 1개 = 궤적 1개 | launch-overhead, low-occupancy, memory-roundtrip | 4 |
| [`batch-reduce-gemm`](../ontology/techniques/batch-reduce-gemm.md) | BRGeMM — 주소 배열로 주어진 여러 작은 A_i·B_i 곱을 한 커널 안에서 같은 C 누산기에 합산(C += Σ A_i B_i), 합성곱·RNN·어텐션을 이 하나로 표현 | launch-overhead, memory-roundtrip | 2 |
| [`thread-block-cluster-launch`](../ontology/techniques/thread-block-cluster-launch.md) | 배치가 작아 SM 이 놀면 한 행을 클러스터(16 CTA)로 나눠 각자 top-k 후 CTA0 이 DSMEM 으로 모아 최종 선택 | gpu-idle, low-occupancy, memory-bandwidth | 2 |
| [`thread-coarsening`](../ontology/techniques/thread-coarsening.md) | 스레드당 COARSE_FACTOR개 원소를 먼저 누적한 뒤 블록 축약 | instruction-throughput, thread-oversubscription | 2 |
| [`warp-per-entity`](../ontology/techniques/warp-per-entity.md) | 큰 상태는 궤적당 워프 1개(opt-in) | latency-bound, low-occupancy, register-pressure | 2 |
| [`batched-small-system-team-per-cluster`](../ontology/techniques/batched-small-system-team-per-cluster.md) | 지역 소형 선형계 수천 개를 팀(블록) 하나당 하나로 배치 풀이 | launch-overhead, low-occupancy | 1 |
| [`chunk-carry-prefix`](../ontology/techniques/chunk-carry-prefix.md) | 긴 시퀀스를 청크(kNThreads*kNItems) 로 나눠 블록 스캔하고 청크 끝 접두값을 smem 에 이월(prefix callback) | memory-capacity, memory-roundtrip | 1 |
| [`cyclic-half-sweep-gpu`](../ontology/techniques/cyclic-half-sweep-gpu.md) | GPU 에서 대칭 절반 쌍을 순환 오프셋으로 스레드 균등 분배 + 공유메모리 교환 | branch-divergence, compute-bound, load-imbalance | 1 |
| [`demote-loop-unique-atomics`](../ontology/techniques/demote-loop-unique-atomics.md) | 루프 인덱스로 유일하게 접근되는 주소의 원자 연산을 load-add-store로 강등 | instruction-throughput | 1 |
| [`embed-solver-in-graph`](../ontology/techniques/embed-solver-in-graph.md) | ODE·근 찾기·보간을 계산 그래프 노드로 내장 | launch-overhead, python-overhead | 1 |
| [`entropy-guided-blending`](../ontology/techniques/entropy-guided-blending.md) | 엔트로피 잔차가 양일 때만 안정화 볼륨적분으로 국소 전환 | wallclock-eval-cost | 1 |
| [`flat-instruction-tape-eval`](../ontology/techniques/flat-instruction-tape-eval.md) | 식 트리를 위상정렬된 평탄 명령 배열(op,i0,i1,i2)로 바꿔 switch 루프 하나로 수치 평가 | cache-miss, python-overhead | 1 |
| [`flattened-multidim-thread-index`](../ontology/techniques/flattened-multidim-thread-index.md) | 1차원 스레드 id 를 차원별 stride 로 나눠 다차원 인덱스로 복원(요소×qp×성분 등) | low-occupancy | 1 |
| [`gae-thread-per-row-vector-io`](../ontology/techniques/gae-thread-per-row-vector-io.md) | GAE/V-trace 를 행(env)당 스레드 1개 역방향 루프로, 16바이트 벡터 로드·저장 + 언롤 | launch-overhead, memory-bandwidth | 1 |
| [`host-type-erasure-device-static-dispatch`](../ontology/techniques/host-type-erasure-device-static-dispatch.md) | 디스패처 기반 클래스는 호스트 가상 함수로 타입 소거하고, 장치 커널 안에서는 구체 타입으로 정적 호출해 GPU 가상 호출 제거 | branch-divergence, instruction-throughput | 1 |
| [`interaction-list-freeze`](../ontology/techniques/interaction-list-freeze.md) | 상호작용 목록을 매 반복 다시 만들지 않고 지정 반복 이후 고정 | algorithmic-complexity | 1 |
| [`megakernel-whole-solve`](../ontology/techniques/megakernel-whole-solve.md) | 매 추적마다 살아있는 객체에서 정수(단계 종류)·실수(값) 계획 표를 만들고 numba 커널 하나가 모든 면을 통과 | memory-roundtrip, python-overhead | 1 |
| [`moe-token-align-sort`](../ontology/techniques/moe-token-align-sort.md) | MoE 토큰을 전문가별로 히스토그램·워프 스캔으로 정렬하고 블록 크기로 패딩(단일 CTA, 랭크는 레지스터 보관) | launch-overhead, load-imbalance | 1 |
| [`multirate-sensor-update`](../ontology/techniques/multirate-sensor-update.md) | 물리 적분 주기와 추정 필터 갱신 주기를 누산기로 분리 | wallclock-eval-cost | 1 |
| [`persistent-reduction`](../ontology/techniques/persistent-reduction.md) | 짧은 축소는 한 블록이 축소 축 전체를 레지스터에 올려 루프 없이 한 번에(다중 변형 런타임 선택) | launch-overhead, memory-roundtrip | 1 |
| [`reuse-diagnostic-as-rk-stage`](../ontology/techniques/reuse-diagnostic-as-rk-stage.md) | 스텝 진단 출력 계산 시 반환된 미분값을 RK4 첫 스테이지(k1)로 재사용해 RHS 중복 평가 제거 | wallclock-eval-cost | 1 |
| [`scan-unroll`](../ontology/techniques/scan-unroll.md) | lax.scan unroll 인자로 루프 본문 펼치기 | launch-overhead | 1 |
| [`static-array-gpu-kernel-solve`](../ontology/techniques/static-array-gpu-kernel-solve.md) | StaticArrays·ImmutableNonlinearProblem 기반 SimpleNonlinearSolve를 KernelAbstractions.@kernel 1회 실행 안에 내장해 대규모 파라미터 스윕 GPU 병렬화 | launch-overhead, memory-bandwidth | 1 |
| [`thread-local-reduction`](../ontology/techniques/thread-local-reduction.md) | 오프로드 안의 전역 원자 리덕션(add/max/min)을 스레드 로컬 버퍼 누적 후 스레드당 원자 1번으로 자동 변환 | instruction-throughput, memory-bandwidth | 1 |
| [`tree-level-parallel-sweep`](../ontology/techniques/tree-level-parallel-sweep.md) | 운동학 트리를 레벨별로 훑어 env당 레인 8개가 한 레벨의 링크를 병렬 처리 | latency-bound, load-imbalance | 1 |
| [`warp-role-specialization`](../ontology/techniques/warp-role-specialization.md) | 블록 안 워프를 알림(notify)·전송(dispatch) 역할로 나눠 메타데이터 교환과 본 데이터 전송을 동시에 | latency-bound, low-occupancy | 1 |
| [`warp-shuffle-reduce-then-atomic`](../ontology/techniques/warp-shuffle-reduce-then-atomic.md) | 워프가 꽉 찼으면 shfl_down 5단계 리덕션 후 레인 0만 원자 연산, 아니면 그냥 원자 | instruction-throughput, memory-bandwidth | 1 |
| [`weight-only-gemv-interleaved`](../ontology/techniques/weight-only-gemv-interleaved.md) | W4A16 GEMV — 출력 4행을 인터리브 저장해 스레드가 float4(int4 32개)로 읽고 레지스터에서 역양자화, shfl_xor 16·8·1 로 인터리브된 부분합만 축약 | latency-bound, memory-bandwidth | 1 |

## memory-layout

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`fixed-capacity-buffers`](../ontology/techniques/fixed-capacity-buffers.md) | 환경별 에이전트 상태·unroll 을 학습자 쪽 고정 크기 Aggregator/UnrollStore 에 보관, 리셋은 인덱스 where | communication, correctness-risk, launch-overhead, memory-bandwidth, memory-capacity, memory-roundtrip, recompilation | 16 |
| [`table-interp-search`](../ontology/techniques/table-interp-search.md) | 표 함수 보간 인덱스를 스칼라는 bisect, 배열은 searchsorted 로 | algorithmic-complexity, branch-divergence, cache-miss, python-overhead, wallclock-eval-cost | 11 |
| [`offline-weight-repack`](../ontology/techniques/offline-weight-repack.md) | 연산자 생성 시 가중치·바이어스를 마이크로커널 nr×kr 순서로 한 번 패킹(packing.cc), 추론 때는 패킹된 버퍼만 사용 | cache-miss, instruction-throughput, latency-bound, memory-bandwidth, memory-roundtrip, preprocessing-cost, uncoalesced-access | 10 |
| [`smem-swizzle-bank-conflict`](../ontology/techniques/smem-swizzle-bank-conflict.md) | 행 번호 하위 3비트로 16B 열 인덱스 XOR(swizzle_better) — 패딩보다 빠름 | instruction-throughput, latency-bound, memory-bandwidth | 9 |
| [`software-prefetch-distance`](../ontology/techniques/software-prefetch-distance.md) | 패킹된 blA/blB 를 고정 거리(+48, +16*LhsProgress) 앞서 prefetch, Arm/MIPS 에서만 rhs prefetch 추가 | cache-miss, latency-bound, memory-bandwidth | 8 |
| [`vectorized-128bit-loads`](../ontology/techniques/vectorized-128bit-loads.md) | 정렬 안 맞는 앞부분만 스칼라로 처리하고 나머지는 128비트 벡터 적재 | instruction-throughput, memory-bandwidth, uncoalesced-access | 8 |
| [`objective-memo-cache`](../ontology/techniques/objective-memo-cache.md) | 평가한 점을 해시 키 캐시로 재평가 방지 | wallclock-eval-cost | 7 |
| [`shared-memory-stencil-cache`](../ontology/techniques/shared-memory-stencil-cache.md) | 타일링(smem 재사용)·privatization(지역 변수 복사) 점검 예제 | memory-bandwidth, memory-roundtrip | 6 |
| [`soa-layout`](../ontology/techniques/soa-layout.md) | 필드 마지막 축이 ENVS (env 축이 가장 빠르게 변함), 협력 커널용 배열만 env-first | cache-miss, memory-bandwidth, uncoalesced-access | 6 |
| [`cache-hint-loads`](../ontology/techniques/cache-hint-loads.md) | 무작위 코드북 조회는 ld.cg(L1 우회, L2 캐시)로 — 재사용 없는 스트리밍이 L1 을 오염시키지 않게(주석상 2배 이상) | cache-miss, correctness-risk, memory-bandwidth | 4 |
| [`arena-allocator-no-malloc-hotpath`](../ontology/techniques/arena-allocator-no-malloc-hotpath.md) | 런타임 코드에서 malloc·new·스레드·예외·stdlib 컨테이너 금지, 플랫폼 추상층(PAL)으로 주입 | memory-capacity, memory-roundtrip, tail-latency | 3 |
| [`locality-renumbering`](../ontology/techniques/locality-renumbering.md) | 요소를 Morton 순서 등으로 재번호해 메모리 지역성 확보, 기존보다 margin 이상 좋을 때만 채택 | cache-miss, memory-bandwidth, uncoalesced-access | 3 |
| [`smem-row-padding`](../ontology/techniques/smem-row-padding.md) | 공유메모리 타일 행 끝에 벡터 길이만큼 패딩(storage_align factor=8, offset=vec_len)해 뱅크 충돌 회피 | latency-bound, memory-bandwidth, uncoalesced-access | 3 |
| [`sort-by-world-for-locality`](../ontology/techniques/sort-by-world-for-locality.md) | 셀 정렬 순서대로 위치·속도·밀도 등 SoA 배열을 재배치(reorderDataD)해 이웃 루프의 읽기를 연속으로 | cache-miss, uncoalesced-access | 3 |
| [`static-small-matrices`](../ontology/techniques/static-small-matrices.md) | 소형 상태·야코비안을 StaticArrays(SVector/SMatrix)로 스택 할당 | memory-bandwidth, memory-capacity, memory-roundtrip, python-overhead | 3 |
| [`ad-preparation-reuse`](../ontology/techniques/ad-preparation-reuse.md) | DifferentiationInterface prepare_* 로 AD 준비물·작업 버퍼 1회 생성 후 재사용 | algorithmic-complexity, memory-capacity, python-overhead | 2 |
| [`auto-dense-sparse`](../ontology/techniques/auto-dense-sparse.md) | 혼합 dense/sparse 블록 행렬 유틸(libsparse), 선형 UVLM 은 use_sparse 기본 | memory-capacity | 2 |
| [`blocked-to-striped-exchange`](../ontology/techniques/blocked-to-striped-exchange.md) | cub BlockLoad WARP_TRANSPOSE + 길이가 맞으면 벡터 직접 IO(kDirectIO) | memory-bandwidth, uncoalesced-access | 2 |
| [`channels-last-cudnn-benchmark`](../ontology/techniques/channels-last-cudnn-benchmark.md) | channels_last 메모리 형식 + cudnn.benchmark (환경변수로 켜는 실험 토글) | memory-bandwidth, tensor-core-underuse | 2 |
| [`coalesced-thread-mapping`](../ontology/techniques/coalesced-thread-mapping.md) | 스레드→원소 매핑을 바꿔 워프 연속 주소 접근(병합) 만들기 | memory-bandwidth, uncoalesced-access | 2 |
| [`data-tiling-packed-layout`](../ontology/techniques/data-tiling-packed-layout.md) | matmul 피연산자를 M0×K0 / N0×K0 타일 연속 배치(pack)로 바꿔(mmt4d) 마이크로커널이 순차 vld1q 만 하도록, 레이아웃을 그래프 전체에 전파해 재포장 제거 | cache-miss, memory-bandwidth, preprocessing-cost | 2 |
| [`indirection-buffer-conv`](../ontology/techniques/indirection-buffer-conv.md) | 합성곱을 im2col 복사 없이 '입력 픽셀 포인터 배열' 로 GEMM(igemm) 에 공급, 패딩 위치는 zero 버퍼 포인터 | memory-bandwidth, memory-capacity | 2 |
| [`numa-interleave-bandwidth`](../ontology/techniques/numa-interleave-bandwidth.md) | 상주 가중치를 NUMA 노드에 인터리브해 메모리 컨트롤러 둘 다 사용 | memory-bandwidth | 2 |
| [`replicated-smem-table-bank-conflict`](../ontology/techniques/replicated-smem-table-bank-conflict.md) | 작은 코드북(256x8)을 공유메모리에 레인별로 회전 배치해 8벌 복제 — 무작위 인덱스 조회의 뱅크 충돌 제거, 입력 타일은 +1 패딩 | cache-miss, instruction-throughput, memory-bandwidth | 2 |
| [`scratch-object-reuse`](../ontology/techniques/scratch-object-reuse.md) | 핫루프 임시 객체 재사용(가변 좌표) | memory-bandwidth, memory-capacity, python-overhead | 2 |
| [`simd-element-packing`](../ontology/techniques/simd-element-packing.md) | 채널 축을 SIMD 레지스터 폭(4/8)으로 묶는 elempack 저장 배치 | cache-miss, instruction-throughput, uncoalesced-access | 2 |
| [`stream-aware-memory-pool`](../ontology/techniques/stream-aware-memory-pool.md) | 장치 메모리는 CUDA VMM 위 스트림 인지 풀, 핀 메모리는 cudaMallocHost 위 풀, 사전 할당 API | gpu-idle, host-sync, memory-capacity | 2 |
| [`tma-cache-hint-evict-first`](../ontology/techniques/tma-cache-hint-evict-first.md) | 한 번만 읽는 스트림(KV)은 TMA EVICT_FIRST 캐시 힌트로 L2 오염 방지 | cache-miss, instruction-throughput, memory-bandwidth | 2 |
| [`aa-inplace-streaming`](../ontology/techniques/aa-inplace-streaming.md) | 격자 볼츠만 AA 패턴 — 버퍼 하나로 충돌과 스트리밍을 제자리에서 | memory-bandwidth, memory-capacity | 1 |
| [`aosoa-batch32`](../ontology/techniques/aosoa-batch32.md) | 제약 32개를 한 배치 구조체에 [32] 배열로 넣고 128/256바이트 정렬 — 레인 i가 원소 i | memory-bandwidth, uncoalesced-access | 1 |
| [`atomic-ring-slot-reservation`](../ontology/techniques/atomic-ring-slot-reservation.md) | 공유 링 버퍼 슬롯을 atomicAdd 한 번으로 연속 예약, 마지막 슬롯 가용만 확인 | host-sync, latency-bound | 1 |
| [`batch-state-rows-memory-by-threads`](../ontology/techniques/batch-state-rows-memory-by-threads.md) | mjBatch — 시뮬 상태는 nsim×nstate 행 표, mjData 는 스레드당(메모리∝스레드), 결과는 스레드 수와 무관하게 직렬 루프와 비트 동일 | correctness-risk, memory-capacity | 1 |
| [`batched-preallocated-search-tree`](../ontology/techniques/batched-preallocated-search-tree.md) | 노드 수 = num_simulations+1 로 트리 배열 사전 할당, UNVISITED 인덱스 마스크, batch_update 로 배치별 노드 쓰기 | branch-divergence, python-overhead | 1 |
| [`binned-memory-pool`](../ontology/techniques/binned-memory-pool.md) | 크기를 지수+상위 비트(가수) 빈으로 나눠 해제 블록을 재사용하는 장치 메모리 풀 | host-sync, memory-capacity | 1 |
| [`buffer-cache-page-aligned`](../ontology/techniques/buffer-cache-page-aligned.md) | 페이지 단위 정렬 + 크기별 버퍼 캐시 재사용, 메모리 압박 시 캐시 회수, 작은 버퍼는 힙에서 | memory-capacity, tail-latency | 1 |
| [`cache-rho-at-insertion`](../ontology/techniques/cache-rho-at-insertion.md) | rho=1/s·y 를 쌍 삽입 시 한 번 계산해 순환 버퍼에 저장 | algorithmic-complexity | 1 |
| [`chunked-assembly`](../ontology/techniques/chunked-assembly.md) | 메모리 상한을 두고 셀을 묶음 단위로 조립 | memory-capacity, python-overhead | 1 |
| [`chunked-broadcast-geometry-queries`](../ontology/techniques/chunked-broadcast-geometry-queries.md) | 점×면 브로드캐스트 계산을 메모리 상한(약 5e5 원소) 크기 덩어리로 나눠 처리 | memory-capacity, python-overhead | 1 |
| [`coarse-re-grid-polar-interp`](../ontology/techniques/coarse-re-grid-polar-interp.md) | 고정된 거친 Re 격자(10k~3.2M)의 사전 계산/디스크 캐시된 T1 폴라 사이를 보간해 임의 Re 폴라를 고속 생성 | wallclock-eval-cost | 1 |
| [`compact-solver-body-array`](../ontology/techniques/compact-solver-body-array.md) | 깨어 있는 동적·키네마틱 물체만 연속 SolverBody 배열로(정적·수면은 더미) | cache-miss, memory-bandwidth | 1 |
| [`compile-time-fixed-eigen-newton`](../ontology/techniques/compile-time-fixed-eigen-newton.md) | 컴파일 타임 차원 N을 템플릿으로 고정한 스택 상주 Eigen 고정 크기 뉴턴 루프(제로 힙 할당) | latency-bound, memory-bandwidth | 1 |
| [`coop-lanes-obs-write`](../ontology/techniques/coop-lanes-obs-write.md) | 시뮬은 lane 0 이 하고 관측 쓰기는 env 당 8 lane 이 나눠 coalesced 기록 | memory-bandwidth, uncoalesced-access | 1 |
| [`copy-elision-call-inputs`](../ontology/techniques/copy-elision-call-inputs.md) | CALL 입력을 조립만 하는 복사 노드를 생략하고 원래 인자 포인터+오프셋을 바로 넘김(코드 생성) | memory-roundtrip | 1 |
| [`count-scan-write-two-pass`](../ontology/techniques/count-scan-write-two-pass.md) | 이웃 수 세기 커널 → exclusive_scan 으로 오프셋 → 같은 탐색을 다시 돌며 ID 기록(원자 연산 없는 가변 길이 출력) | correctness-risk, memory-capacity | 1 |
| [`csr-row-kernels`](../ontology/techniques/csr-row-kernels.md) | 희소행렬 CSC→CSR 전환 + 행(셀) 기준 커널 | memory-bandwidth, uncoalesced-access | 1 |
| [`device-resident-static-geometry`](../ontology/techniques/device-resident-static-geometry.md) | 정적 장애물 기하를 한 번 텐서화해 장치에 상주, 매 스텝 충돌 검사를 장치에서 | host-sync, pcie-transfer | 1 |
| [`dict-api-over-array`](../ontology/techniques/dict-api-over-array.md) | dict 처럼 키로 접근하지만 numpy 배열이 원본인 상태 컨테이너 — 잡음·갱신은 .matrix 로 벡터 연산 | python-overhead | 1 |
| [`direct-collate-into-output`](../ontology/techniques/direct-collate-into-output.md) | collate 결과를 공유메모리 아레나에 미리 잡은 버퍼로 torch.stack/cat(out=) 직접 기록(중간 배치 복사 제거) | memory-roundtrip, serialization | 1 |
| [`enum-execution-cursor`](../ontology/techniques/enum-execution-cursor.md) | 실행 커서 필드를 참조형 Symbol 대신 값형 Enum/Int로 두어 원자 저장 장벽을 없애고 LLVM 저장 병합 유도 | instruction-throughput, latency-bound | 1 |
| [`event-gated-workspace-pool`](../ontology/techniques/event-gated-workspace-pool.md) | 장치·dtype 별 작업공간 버퍼 풀 — 반납 시 CUDA 이벤트 기록, 다른 스트림이 재사용 전 wait_event(record_stream 은 수명 연장용일 뿐) | host-sync, lock-contention, memory-capacity | 1 |
| [`expand-field-domain-randomization`](../ontology/techniques/expand-field-domain-randomization.md) | mjb_expand 로 필요한 모델 필드만 시뮬별 배열로 확장(나머지 공유), mjb_setConst 로 파생 상수 갱신 | memory-capacity, preprocessing-cost | 1 |
| [`fixed-capacity-ring-buffer-nearest`](../ontology/techniques/fixed-capacity-ring-buffer-nearest.md) | 고정 용량 링버퍼 + 단조 타임스탬프 이분 탐색(할당 없음), toArray 는 dirty 플래그 캐시 | memory-capacity, postprocessing-cost | 1 |
| [`flat-comm-buffer-views`](../ontology/techniques/flat-comm-buffer-views.md) | 랭크별 블록을 64B 정렬된 단일 평탄 버퍼의 view 로 잡아 all_gather_into_tensor 한 번 | communication, launch-overhead | 1 |
| [`flat-state-eigen-map`](../ontology/techniques/flat-state-eigen-map.md) | 제어기 내부 상태(필터·적응 이득 행렬)를 하나의 평탄 벡터로 두고 Eigen::Map 으로 행렬처럼 참조해 odeint 에 한 번에 넘김 | memory-roundtrip | 1 |
| [`flatten-params-single-vector`](../ontology/techniques/flatten-params-single-vector.md) | flatten — 모든 파라미터를 한 벡터로 이어 내부 변환을 큰 단일 배열에 적용(작은 텐서 다수의 커널 호출 감소) | launch-overhead | 1 |
| [`float4-pack-spare-lane`](../ontology/techniques/float4-pack-spare-lane.md) | vec3 를 float4 로 저장하고 남는 w 칸에 스칼라(최소 충격량·응답 등)를 넣어 16바이트 벡터 로드 1번으로 | instruction-throughput, memory-bandwidth | 1 |
| [`frequent-directions-sketch`](../ontology/techniques/frequent-directions-sketch.md) | 기울기를 스트리밍으로 받아 frequent directions 스케치(메모리 dim 열) | memory-capacity | 1 |
| [`geometric-result-buffer-growth`](../ontology/techniques/geometric-result-buffer-growth.md) | 결과 버퍼를 남은 시간 비율로 추정해 덩어리로 늘림 | memory-bandwidth | 1 |
| [`gpu-memory-presizing`](../ontology/techniques/gpu-memory-presizing.md) | PhysX GPU 메모리 설정(접촉·쌍 버퍼 용량)을 과제별 sim_config 로 미리 지정 | correctness-risk, memory-capacity | 1 |
| [`grow-only-buffer-reuse`](../ontology/techniques/grow-only-buffer-reuse.md) | 핀·GPU 버퍼는 모자랄 때만 키우고 줄이지 않음(재할당·장치 동기화 제거), 호스트 버퍼만 축소 임계값 | host-sync, memory-capacity | 1 |
| [`heat-based-tiered-residency`](../ontology/techniques/heat-based-tiered-residency.md) | 측정한 사용 빈도로 가중치를 VRAM/RAM/디스크 계층에 배치(LRU+고정 핫셋) | memory-capacity, pcie-transfer | 1 |
| [`hierarchical-state-views`](../ontology/techniques/hierarchical-state-views.md) | 하위 모델이 부모 평탄 상태 벡터의 뷰를 공유 | memory-roundtrip, python-overhead | 1 |
| [`immediate-mesh-batching`](../ontology/techniques/immediate-mesh-batching.md) | 문자열 전체 글리프를 한 메시로 모아 1회 그리기 | launch-overhead | 1 |
| [`inplace-addmm-no-temp`](../ontology/techniques/inplace-addmm-no-temp.md) | 블록 오차 전파 W -= E·H 를 torch.addmm(out=W, alpha=-1) 로 — 곱 결과 임시 버퍼(쓰기+읽기) 제거, 행 타일링도 불필요 | memory-capacity, memory-roundtrip | 1 |
| [`inplace-rhs-remake`](../ontology/techniques/inplace-rhs-remake.md) | 제자리(in-place) f(du,u,p) 형식 + remake 로 문제 재생성 시 할당 최소화 | memory-capacity, python-overhead | 1 |
| [`isbits-immutable-outputs`](../ontology/techniques/isbits-immutable-outputs.md) | 출력은 스택 할당 isbits 불변 구조체로 | memory-roundtrip | 1 |
| [`iterative-butterfly-twiddle-rom`](../ontology/techniques/iterative-butterfly-twiddle-rom.md) | 단일 나비 반복 FFT + 1/4파 트위들 ROM + 2의 거듭제곱 보폭을 시프트로 | instruction-throughput, memory-capacity | 1 |
| [`jax-ring-replay-buffer`](../ontology/techniques/jax-ring-replay-buffer.md) | 고정 크기 pytree 링 버퍼(.at[idx % size].set) + 장치 내 균등 샘플링 | host-sync, memory-capacity | 1 |
| [`kv-cache-16b-interleaved-layout`](../ontology/techniques/kv-cache-16b-interleaved-layout.md) | K 캐시를 [B,H,Dh/x,L,x](x=16바이트 원소 수)로 두어 스레드마다 16B 벡터 적재 | memory-bandwidth, uncoalesced-access | 1 |
| [`l1-no-allocate-epilogue`](../ontology/techniques/l1-no-allocate-epilogue.md) | 에필로그 출력 저장에 .L1::no_allocate 캐시 힌트(재사용 없는 쓰기로 L1 오염 방지) | cache-miss | 1 |
| [`l1-no-allocate-streaming-load`](../ontology/techniques/l1-no-allocate-streaming-load.md) | 한 번만 읽는 원격·스트리밍 데이터는 ld.global.nc.L1::no_allocate 로 L1 오염 없이 적재 | cache-miss, memory-bandwidth | 1 |
| [`l2-evict-first-streaming-loads`](../ontology/techniques/l2-evict-first-streaming-loads.md) | 한 번만 읽는 가중치는 L2 evict_first 캐시 힌트로 읽어 재사용 데이터(활성·출력) 자리를 지킴 | cache-miss, memory-bandwidth | 1 |
| [`layout-transpose-elimination`](../ontology/techniques/layout-transpose-elimination.md) | 서로 역인 permute/transpose 쌍 우회 제거, permute를 원소별 층 입력 쪽으로 이동해 상쇄 기회 확대 | memory-bandwidth, memory-roundtrip | 1 |
| [`lazy-chunked-field-cache`](../ontology/techniques/lazy-chunked-field-cache.md) | 3D 장을 청크 단위로 처음 조회될 때만 계산·캐시(비트셋) | memory-capacity, wallclock-eval-cost | 1 |
| [`lazy-representation-cache`](../ontology/techniques/lazy-representation-cache.md) | 여러 표현(쿼터니언·오일러·회전행렬, int/float)을 상태 비트로 관리해 요청 시에만 변환 | algorithmic-complexity | 1 |
| [`licm-global-loads`](../ontology/techniques/licm-global-loads.md) | 루프 불변 전역 변수 로드를 루프 밖 지역 변수로 끌어올리고 끝에 한 번 저장 | memory-bandwidth, memory-roundtrip | 1 |
| [`linear-in-features-model-matrix`](../ontology/techniques/linear-in-features-model-matrix.md) | 모터 ODE 를 파라미터 변경 시 한 번 만든 상수 행렬과 특징 벡터(ω, i, u, ω·i)의 곱 하나로 평가 | python-overhead | 1 |
| [`list-append-then-stack-rollout`](../ontology/techniques/list-append-then-stack-rollout.md) | 롤아웃 출력 누적을 텐서 cat(O(T^2) 복사) 대신 스텝별 리스트 append 후 마지막에 stack 한 번 | algorithmic-complexity, memory-roundtrip | 1 |
| [`lru-cache-evict-callback`](../ontology/techniques/lru-cache-evict-callback.md) | 용량 고정 LRU 캐시, 축출 시 콜백으로 GPU 자원 해제 | memory-capacity | 1 |
| [`masked-fixed-shape-state`](../ontology/techniques/masked-fixed-shape-state.md) | 가변 개수 객체·도로점을 최대 크기 배열 + valid 마스크로 표현(MaskedArray), 연산은 where 로 | branch-divergence, recompilation | 1 |
| [`matrix-free-operator-reused-scratch`](../ontology/techniques/matrix-free-operator-reused-scratch.md) | 희소행렬 대신 Cython matvec 을 LinearOperator 로 감싸 메모리 절약, 면 스크래치는 재사용하되 출력은 매번 새로 할당 | memory-bandwidth, memory-capacity | 1 |
| [`memory-budgeted-tiling`](../ontology/techniques/memory-budgeted-tiling.md) | 장치 메모리 예산에 맞춘 광선 타일 크기 | memory-capacity, pcie-transfer | 1 |
| [`modid-cache-invalidation`](../ontology/techniques/modid-cache-invalidation.md) | 수정 카운터로 캐시 무효화 | algorithmic-complexity | 1 |
| [`nccl-aligned-bucket-padding`](../ontology/techniques/nccl-aligned-bucket-padding.md) | 파라미터 시작은 64원소 정렬, 버킷 끝은 lcm(DP, 128[, 2^16])로 패딩해 DP 균등 분할과 NCCL 대역폭 확보 | communication, uncoalesced-access | 1 |
| [`neighbor-format-dense-sparse`](../ontology/techniques/neighbor-format-dense-sparse.md) | 이웃 리스트 형식을 Dense([N,max]) / Sparse(쌍 목록) / OrderedSparse(i<j 절반)로 선택 | memory-bandwidth, memory-capacity | 1 |
| [`no-copy-result-containers`](../ontology/techniques/no-copy-result-containers.md) | 결과 컨테이너에 _copy=False 로 복사 없이 extend | memory-roundtrip | 1 |
| [`nogc-hot-path`](../ontology/techniques/nogc-hot-path.md) | 핫 경로를 @nogc pure 로 표시해 GC 할당 금지 강제 | tail-latency | 1 |
| [`npu-friendly-tensor-layout`](../ontology/techniques/npu-friendly-tensor-layout.md) | 가속기 선호 배치로 변환 — (B,S,C)를 (B,C,1,S)로, Linear를 1x1 Conv2d로 | memory-bandwidth, tensor-core-underuse | 1 |
| [`numba-jitclass-scalar-unpack`](../ontology/techniques/numba-jitclass-scalar-unpack.md) | Numba @jitclass 상태·파라미터 구조체와 스칼라 공력 미계수 전개 및 역관성 텐서 사전 계산 | memory-bandwidth, python-overhead | 1 |
| [`object-memory-pool`](../ontology/techniques/object-memory-pool.md) | 고정 크기 요소 메모리 풀 | memory-bandwidth | 1 |
| [`owned-alias-inplace-lu-refactor`](../ontology/techniques/owned-alias-inplace-lu-refactor.md) | 초기 1회 복사한 소유 버퍼에 alias_A=true를 넘겨 이후 밀집 LU 재분해를 인플레이스(lu!)로 수행하고 O(n^2) 매 반복 할당 제거 | memory-bandwidth, memory-capacity | 1 |
| [`pad-to-multiple-bound-shapes`](../ontology/techniques/pad-to-multiple-bound-shapes.md) | 시퀀스 길이를 128 배수로 패딩해 커널·캐시 형상 수 제한 | memory-capacity, recompilation | 1 |
| [`particle-budget-cap`](../ontology/techniques/particle-budget-cap.md) | 최대 입자 수 사전 할당 + 정적 입자 매 스텝 제거 | memory-capacity | 1 |
| [`per-eltype-cell-store`](../ontology/techniques/per-eltype-cell-store.md) | 이종 신호 포트를 리프 원소 타입별 연속 배열(CellStore)로 평탄화하고 오프셋을 필드에 저장 | memory-bandwidth, python-overhead, recompilation | 1 |
| [`per-op-buffer-presizing`](../ontology/techniques/per-op-buffer-presizing.md) | 메모리 통계(enable_memory_stats)로 연산자별 최대 출력 크기를 재고 bytes_per_sample_hint 로 사전 크기 지정 | host-sync | 1 |
| [`per-thread-scratch-buffers`](../ontology/techniques/per-thread-scratch-buffers.md) | 스레드별 작업 버퍼 사전 할당(maxthreadid 개) | memory-bandwidth | 1 |
| [`pinned-reduction-buffer-reuse`](../ontology/techniques/pinned-reduction-buffer-reuse.md) | 축소 결과용 장치/핀 호스트 버퍼를 크기 늘 때만 재할당, 핀 할당 실패 시 일반 메모리 | host-sync, pcie-transfer | 1 |
| [`preallocated-batch-slots`](../ontology/techniques/preallocated-batch-slots.md) | 파이프라인 출력 메모리를 (batches_ahead+2) 슬롯으로 미리 잡고 슬롯마다 CUDA 스트림·이벤트를 돌려 씀 | dataloader-stall, host-sync | 1 |
| [`preallocated-derivative-buffer`](../ontology/techniques/preallocated-derivative-buffer.md) | 미분 벡터 버퍼를 첫 호출에 만들고 이후 슬라이스에 제자리 기록 | python-overhead | 1 |
| [`preallocated-out-reductions`](../ontology/techniques/preallocated-out-reductions.md) | 보상 항을 사전 할당 [N, terms] 버퍼에 out= 로 쓰고 sum(out=)·add_(alpha=dt) 로 할당 없는 합산, 가중치 0 항은 건너뜀 | launch-overhead, memory-capacity | 1 |
| [`precomputed-airfoil-maps`](../ontology/techniques/precomputed-airfoil-maps.md) | 2D 익형 공력을 사전 계산 맵에서 보간(점성 결합) | wallclock-eval-cost | 1 |
| [`rank-grouped-scatter-add`](../ontology/techniques/rank-grouped-scatter-add.md) | 반복 인덱스 금지 DSL에서 같은 위치 항목을 순위별로 묶어 몇 번의 set으로 조립 | algorithmic-complexity, python-overhead | 1 |
| [`registration-cache-lru`](../ontology/techniques/registration-cache-lru.md) | RDMA 메모리 등록(핀·키 발급)을 구간 트리 + LRU 등록 캐시로 재사용 | latency-bound, pcie-transfer | 1 |
| [`reusable-workspace-inplace`](../ontology/techniques/reusable-workspace-inplace.md) | lsim!/bodemag! 용 작업공간 객체를 미리 만들어 재사용(스레드당 하나) | memory-capacity, wallclock-eval-cost | 1 |
| [`shared-model-params-unbatched`](../ontology/techniques/shared-model-params-unbatched.md) | env마다 같은 모델 상수(링크·DOF 정보)는 env 축 없이 한 벌만 저장, 도메인 랜덤화 때만 배치 | cache-miss, memory-bandwidth | 1 |
| [`size-adaptive-shift-strategy`](../ontology/techniques/size-adaptive-shift-strategy.md) | 링 버퍼 이동을 프레임 크기로 분기 — 작으면 cat 2커널(지연 지배), 크면 슬롯별 복사(대역폭 지배) | launch-overhead, memory-bandwidth | 1 |
| [`space-filling-curve-ordering`](../ontology/techniques/space-filling-curve-ordering.md) | 공간채움곡선 선형 id 로 요소 정렬·저장·분할 | communication, load-imbalance, uncoalesced-access | 1 |
| [`sparse-hierarchical-snode`](../ontology/techniques/sparse-hierarchical-snode.md) | dense/bitmasked/pointer/dynamic 노드를 쌓은 계층 희소 자료구조와 활성 블록 목록 생성(listgen) | algorithmic-complexity, memory-capacity | 1 |
| [`sparse-key-search-over-dense-table`](../ontology/techniques/sparse-key-search-over-dense-table.md) | 조밀 (2^D+1)^3 룩업 대신 정렬 키 탐색 | memory-capacity | 1 |
| [`static-size-preallocated-buffers`](../ontology/techniques/static-size-preallocated-buffers.md) | 패널 수를 타입 파라미터로 한 MVector + LazyBufferCache 사전 할당 | memory-bandwidth, tail-latency | 1 |
| [`stmatrix-tma-epilogue`](../ontology/techniques/stmatrix-tma-epilogue.md) | 누산기를 stmatrix로 패딩된 공유메모리에 쓰고 TMA 대량 저장 | host-sync, memory-bandwidth, uncoalesced-access | 1 |
| [`streaming-no-allocate-access`](../ontology/techniques/streaming-no-allocate-access.md) | 한 번만 지나가는 데이터는 ld.global.L1::no_allocate(비시간적) 적재로 캐시 오염 방지 | cache-miss, memory-bandwidth | 1 |
| [`symmetric-heap-pgas`](../ontology/techniques/symmetric-heap-pgas.md) | 모든 GPU 가 같은 오프셋에 버퍼를 잡는 대칭 힙으로 원격 주소 계산을 오프셋 덧셈으로 | communication, developer-time | 1 |
| [`transpose-hoisting-data-format`](../ontology/techniques/transpose-hoisting-data-format.md) | 연속 conv 블록 앞뒤에만 NCHW↔NHWC 전치를 두는 AST 최적화 | memory-roundtrip | 1 |
| [`typed-parameter-buffers`](../ontology/techniques/typed-parameter-buffers.md) | 파라미터를 타입별 버퍼(tunable·constant·discrete·caches)로 나눠 저장 | memory-roundtrip, python-overhead | 1 |
| [`vectorized-reduce-copy-unroll`](../ontology/techniques/vectorized-reduce-copy-unroll.md) | 128비트 팩 단위 휘발성 적재 + 워프 "hunk" 언롤로 다중 소스 감산·다중 목적지 복사를 한 루프에 | instruction-throughput, memory-bandwidth | 1 |
| [`virtual-memory-reserve-grow`](../ontology/techniques/virtual-memory-reserve-grow.md) | 큰 가상주소를 예약해 두고 필요한 만큼만 물리 메모리 매핑해 키우기 | memory-capacity, memory-roundtrip | 1 |
| [`write-into-batch-slot`](../ontology/techniques/write-into-batch-slot.md) | 워커가 최종 배치 배열의 자기 슬롯에 직접 기록(모으기 복사 없음) | memory-roundtrip, serialization | 1 |
| [`zero-alloc-array-wrap`](../ontology/techniques/zero-alloc-array-wrap.md) | 1차원 상태 벡터를 정적 크기 PtrArray 로 무할당 재해석 | memory-bandwidth, python-overhead | 1 |

## registers-occupancy

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`compile-time-dims`](../ontology/techniques/compile-time-dims.md) | 타일·스테이지·MMA 모양·스위즐 여부를 comptime 매개변수로 두고 assert 로 레이아웃(레지스터 주소공간·정적 stride) 검증 | branch-divergence, correctness-risk, instruction-throughput, memory-roundtrip, register-pressure | 11 |
| [`warpgroup-register-reallocation`](../ontology/techniques/warpgroup-register-reallocation.md) | 워프 특화에서 메모리(적재) 스레드에 레지스터를 적게(기본 40) 주고 나머지를 계산 스레드들에 균등 분배 | register-pressure | 5 |
| [`register-cap-sweep`](../ontology/techniques/register-cap-sweep.md) | 커널 데코레이터로 launch_bounds·cuda_max_registers(__maxnreg__)·공유메모리 스필 허용 지정 | low-occupancy, register-pressure | 2 |
| [`batched-rows-per-block-spmv`](../ontology/techniques/batched-rows-per-block-spmv.md) | 작은 블록(nVar 4~6) 희소 행렬 GPU 커널에서 블록당 여러 행을 묶어(~128 스레드) 워프 빈칸·낮은 점유율 제거 | low-occupancy, uncoalesced-access | 1 |
| [`block-size-specialized-kernels`](../ontology/techniques/block-size-specialized-kernels.md) | 블록 크기(1~6,8)마다 완전 언롤한 BCSR 분해·곱 커널을 따로 둠 | instruction-throughput, memory-bandwidth | 1 |
| [`compile-time-intensity-sweep`](../ontology/techniques/compile-time-intensity-sweep.md) | 연산 반복 수·원소/스레드·융합 정도를 템플릿 상수로 박아 강도별 커널을 각각 인스턴스화(완전 언롤, 독립 레지스터 사슬) | instruction-throughput, latency-bound | 1 |
| [`deferred-register-shuffle`](../ontology/techniques/deferred-register-shuffle.md) | 의존 스톨 생기는 레지스터 재배치를 다른 메모리 요청 발행 뒤로 미뤄 지연 숨김 | latency-bound, memory-roundtrip | 1 |
| [`inline-asm-register-pin`](../ontology/techniques/inline-asm-register-pin.md) | 빈 inline asm 제약("+x", "+w,m") 으로 누산기·lhs 패킷을 레지스터에 고정해 GCC/clang 의 불필요한 spill 방지 | register-pressure | 1 |
| [`k-split-intra-block-reduce`](../ontology/techniques/k-split-intra-block-reduce.md) | 출력 타일을 키우지 않고 워프 수를 늘리려 같은 출력 타일을 여러 워프가 k 방향으로 나눠 계산 후 공유메모리 로그 축소 | low-occupancy, register-pressure | 1 |
| [`lane-distributed-triangular-solve`](../ontology/techniques/lane-distributed-triangular-solve.md) | 레인 tid가 tid+i*TILE 행을 레지스터에 들고, 행 j 소유 레인이 풀고 브로드캐스트하는 열 지향 전진·후진 대입 | latency-bound, memory-roundtrip | 1 |
| [`lane-indexed-constant-packing`](../ontology/techniques/lane-indexed-constant-packing.md) | 스칼라 상수 4개(ln2_hi, ln2_lo, c0, c2) 를 구조체에 나란히 두고 vld1q 한 번으로 한 레지스터에 적재, vfmsq_laneq/vfmaq_laneq 로 레인 지정 FMA — 상수 레지스터 4개를 1개로 | instruction-throughput, register-pressure | 1 |
| [`loop-carried-load-reuse`](../ontology/techniques/loop-carried-load-reuse.md) | 반복마다 한 칸씩 이동하는 적재는 이전 반복 값을 레지스터로 넘겨(loop carry) 중복 로드 제거 | cache-miss, memory-bandwidth | 1 |
| [`occupancy-sized-persistent-grid`](../ontology/techniques/occupancy-sized-persistent-grid.md) | 사전 컴파일로 레지스터·공유메모리 사용량을 읽어 occupancy 를 계산하고 그리드를 SM×occupancy 로 고정 | launch-overhead, low-occupancy | 1 |
| [`occupancy-sized-threads-per-world`](../ontology/techniques/occupancy-sized-threads-per-world.md) | wp.get_suggested_block_size 로 occupancy 를 구해 world 당 제약 행 스레드 수를 6 wave 기준·워프 배수로 결정 | load-imbalance, low-occupancy | 1 |
| [`reduction-launch-heuristics`](../ontology/techniques/reduction-launch-heuristics.md) | 축소 블록·워프 수를 크기 힌트에서 계산(스레드당 최소 8원소, r>8192면 최대 32워프) | low-occupancy, register-pressure | 1 |
| [`regcap-from-target-occupancy`](../ontology/techniques/regcap-from-target-occupancy.md) | 목표 블록 수에서 레지스터 상한을 계산해 -maxrregcount와 __launch_bounds__에 박기 | low-occupancy, register-pressure | 1 |
| [`register-resident-row-softmax`](../ontology/techniques/register-resident-row-softmax.md) | log2(행 길이)를 템플릿 인자로 받아 WARP_ITERATIONS·WARP_BATCH·벡터 폭을 컴파일 상수로 정하고 행 전체를 워프의 레지스터 배열에 올려 scale·마스크·max·sum·정규화를 한 번 읽기로 | memory-bandwidth, memory-roundtrip | 1 |
| [`register-spill-avoid-reload`](../ontology/techniques/register-spill-avoid-reload.md) | 행이 너무 커 레지스터에 다 못 들면 스필 대신 smem/GMEM 에서 다시 읽기(재로드) 설계, NCU 로 스필 진단 | memory-bandwidth, register-pressure | 1 |
| [`serpentine-mma-order`](../ontology/techniques/serpentine-mma-order.md) | 워프 안 mma 타일 순회를 행마다 좌우 지그재그로(레지스터 B fragment 재사용) | instruction-throughput, register-pressure | 1 |
| [`team-size-from-avg-work`](../ontology/techniques/team-size-from-avg-work.md) | 평균 클러스터 크기로 2의 거듭제곱 팀 크기 결정(최소 1워프, 권장 상한) | low-occupancy | 1 |
| [`warp-shuffle-register-lut`](../ontology/techniques/warp-shuffle-register-lut.md) | 16칸 역양자화 표를 레인별 레지스터에 두고 __shfl_sync 로 조회 | cache-miss, memory-bandwidth | 1 |

## precision

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`fp32-default`](../ontology/techniques/fp32-default.md) | 데이터 정밀도 기본 fp32(16/64 선택) | fp64-throughput, instruction-throughput, memory-bandwidth, memory-capacity, numerical-drift | 6 |
| [`fma-control`](../ontology/techniques/fma-control.md) | 융합 커널을 --fmad=false 와 _rn 내장 함수로 빌드해 파이썬 참조 경로와 비트 단위 일치 | correctness-risk, instruction-throughput, numerical-drift | 5 |
| [`mixed-precision-refinement`](../ontology/techniques/mixed-precision-refinement.md) | 정밀도 필요한 양(거리·지연·위상차)만 FP64, 나머지 FP32 | fp64-throughput, memory-bandwidth, numerical-drift | 4 |
| [`relative-coordinates`](../ontology/techniques/relative-coordinates.md) | 관측을 에이전트 기준 좌표계(위치·heading 상대값)로 변환 | numerical-drift | 3 |
| [`amp-dtype-per-device`](../ontology/techniques/amp-dtype-per-device.md) | 저정밀 LayerNorm — autocast 끄고 입력을 bf16/fp16 로 내려 LayerNorm 실행(융합 커널과 같은 처리량) | correctness-risk, memory-bandwidth | 2 |
| [`compensated-state-accumulation`](../ontology/techniques/compensated-state-accumulation.md) | 시간 적분 상태 갱신을 TwoSum 보상 합(하이·로 레지스터)으로 | numerical-drift | 2 |
| [`single-source-dual-precision`](../ontology/techniques/single-source-dual-precision.md) | typedef 하나로 전체 FP32/FP64 빌드 전환 | correctness-risk, fp64-throughput | 2 |
| [`ulp-accuracy-tiers`](../ontology/techniques/ulp-accuracy-tiers.md) | 디렉터리로 정확도 등급 구분 — cr(정확 반올림)·ha(<1 ULP)·la(<3.5 ULP)·pa(맞춤 절충), 함수마다 TEST_ULP 로 실측 최대 오차 기록 | instruction-throughput, numerical-drift | 2 |
| [`amp-gradscaler-optional`](../ontology/techniques/amp-gradscaler-optional.md) | 선택적 AMP(autocast+GradScaler), 스케일러 상태로 클리핑 전 unscale | memory-bandwidth | 1 |
| [`bf16-obs-storage`](../ontology/techniques/bf16-obs-storage.md) | 관측을 bf16 으로 저장(상위 16비트 절단), AVX2 로 8개씩 변환 | memory-bandwidth, pcie-transfer | 1 |
| [`deviation-storage-fp32`](../ontology/techniques/deviation-storage-fp32.md) | 값을 기준값과의 편차로 저장해 FP32 유효숫자 보존(f_q − w_q, T − T0) | numerical-drift | 1 |
| [`eigenvalue-shift-regularization`](../ontology/techniques/eigenvalue-shift-regularization.md) | 랭크 결손 행렬은 최소 고유값만큼 이동 후 epsilon 더해 역근(큰 고유값에 epsilon 흡수 방지) | ill-conditioning, numerical-drift | 1 |
| [`eigh-fp64-fallback`](../ontology/techniques/eigh-fp64-fallback.md) | eigh 실패 시에만 fp64 로 재시도 | fp64-throughput, numerical-drift | 1 |
| [`estrin-polynomial`](../ontology/techniques/estrin-polynomial.md) | 고차 다항식을 Horner 대신 Estrin 방식(2의 거듭제곱 부분 트리) 으로 평가해 FMA 의존 사슬 단축 | latency-bound | 1 |
| [`exp2-polynomial-emulation`](../ontology/techniques/exp2-polynomial-emulation.md) | FA4 — exp2 일부를 MUFU 대신 FMA 다항식으로 계산해 SFU 병목 분산(ex2_emu_freq) | compute-bound, instruction-throughput | 1 |
| [`exp2-softmax-decomposition`](../ontology/techniques/exp2-softmax-decomposition.md) | softmax를 max 감산 → x/ln2 → exp2 → 합 역수 곱으로 분해(가속기 기본 연산에 맞춤) | instruction-throughput, numerical-drift | 1 |
| [`fast-math-module-option`](../ontology/techniques/fast-math-module-option.md) | 모듈 단위 fast_math·max_unroll·mode(release/debug) 옵션 | instruction-throughput | 1 |
| [`fixed-point-bfp-math`](../ontology/techniques/fixed-point-bfp-math.md) | 물리량별 소수 비트(FRAC) 정한 int32 고정소수점(BFP) 연산 | instruction-throughput | 1 |
| [`fp32-grad-reduce`](../ontology/techniques/fp32-grad-reduce.md) | 마이크로배치 간 기울기 누적과 FSDP reduce-scatter 를 FP32 로 | numerical-drift | 1 |
| [`fp32-lm-head-rl-precision`](../ontology/techniques/fp32-lm-head-rl-precision.md) | RL 에서 학습·추론 토큰 확률 불일치를 LM 출력층 FP32 로 해결 | correctness-risk, numerical-drift | 1 |
| [`fp64-accumulator-fp32-terms`](../ontology/techniques/fp64-accumulator-fp32-terms.md) | 항 계산은 float32, 원자 누적기만 float64 — 실행 간 기울기 퍼짐 5.1e-6 → 1.5e-14 로 IPOPT 선탐색 정체 제거 | iteration-count, numerical-drift | 1 |
| [`fused-broadcast-muladd`](../ontology/techniques/fused-broadcast-muladd.md) | @muladd + @.. 융합 브로드캐스트로 단계 갱신 한 루프·FMA | memory-roundtrip | 1 |
| [`halving-add-fast-aggregation`](../ontology/techniques/halving-add-fast-aggregation.md) | fast-aggregation — int8 부분합을 vrhaddq_s8(반올림 반값 덧셈) 로 트리 합산해 넓히기(widen) 없이 누적, 스케일은 나중에 2^단계로 보정 | instruction-throughput | 1 |
| [`log-sum-exp-weights`](../ontology/techniques/log-sum-exp-weights.md) | 로그 영역 가중치와 log-sum-exp | numerical-drift | 1 |
| [`matmul-precision-scoped`](../ontology/techniques/matmul-precision-scoped.md) | 연산별 fp32 matmul 정밀도 범위 지정 — 고유값 민감 연산은 highest, 누적은 high(TF32), NS 는 bf16 | numerical-drift, tensor-core-underuse | 1 |
| [`ozaki-int8-fp64-emulation`](../ontology/techniques/ozaki-int8-fp64-emulation.md) | Ozaki-I — FP64 행렬을 행/열 지수 정렬 후 INT8 조각으로 나눠 INT8 텐서코어 곱 + 오차 없는 변환으로 FP64 복원 | fp64-throughput | 1 |
| [`pairwise-chunked-accumulation`](../ontology/techniques/pairwise-chunked-accumulation.md) | k 축을 CHUNK 단위로 누산한 부분합을 스택에 쌓고 룰러 함수(bsr(step & -step)) 횟수만큼 병합 — 이진 트리 합산으로 오차가 O(log k) | numerical-drift | 1 |
| [`polyfit-approx-function`](../ontology/techniques/polyfit-approx-function.md) | 비싼 함수를 구간 다항식 근사로 코드 생성 | fp64-throughput | 1 |
| [`power-of-two-scale-bit-trick`](../ontology/techniques/power-of-two-scale-bit-trick.md) | FP8 스케일을 2의 거듭제곱(UE8M0)으로 — log2 올림을 지수 비트 추출+가수 비영 검사, 2^n 을 (n+127)<<23 재해석으로 계산 | instruction-throughput, numerical-drift | 1 |
| [`quaternion-norm-control`](../ontology/techniques/quaternion-norm-control.md) | 비단위 쿼터니언 적분용 정규화 제어 항 c_q | numerical-drift | 1 |
| [`reciprocal-newton-raphson`](../ontology/techniques/reciprocal-newton-raphson.md) | vrcp14pd 근사 역수 + FMA Newton-Raphson 1회로 필요한 정밀도만큼만 나눗셈 | instruction-throughput, latency-bound | 1 |
| [`scaled-eps-jitter`](../ontology/techniques/scaled-eps-jitter.md) | (10+n)·eps 대각 지터를 항상 더해 Cholesky 안정화 | ill-conditioning, numerical-drift | 1 |
| [`square-root-qr-covariance`](../ontology/techniques/square-root-qr-covariance.md) | 공분산을 직접 더하지 않고 제곱근 인자 QR 로 합·조건부 역전(수치 안정) | ill-conditioning, numerical-drift | 1 |
| [`switchable-matrix-precision`](../ontology/techniques/switchable-matrix-precision.md) | 조밀 행렬 정밀도 FP64/FP32 전역 전환(sgetrf 로 메모리·시간 절감) | fp64-throughput, memory-capacity | 1 |
| [`tf32-cudnn-autotune`](../ontology/techniques/tf32-cudnn-autotune.md) | torch float32 matmul 'high'(TF32) + cudnn.benchmark 켜기 | memory-bandwidth | 1 |

## divergence

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`compile-time-branching`](../ontology/techniques/compile-time-branching.md) | 한 루프 중첩을 per_ray·newton 상수 플래그로 두 커널(기본/전체)로 컴파일 — 안 쓰는 코드도 루프에 있으면 5~7% 느려짐 | algorithmic-complexity, branch-divergence, developer-time, instruction-throughput, python-overhead, recompilation, register-pressure | 13 |
| [`mask-instead-of-branch`](../ontology/techniques/mask-instead-of-branch.md) | 히스토리 버퍼 첫 푸시 채움을 boolean 인덱싱 대신 torch.where(out=) 로 장치에서 | branch-divergence, host-sync, python-overhead, tail-latency | 9 |
| [`fixed-step-integration`](../ontology/techniques/fixed-step-integration.md) | 할당 없는 RK4 + 슈퍼샘플링(내부 스텝) + 입력 1차 홀드 | branch-divergence, iteration-count, memory-capacity, python-overhead, tail-latency, wallclock-eval-cost | 7 |
| [`per-entity-early-exit`](../ontology/techniques/per-entity-early-exit.md) | 속도가 연속 10스텝 임계 이하인 링크는 hibernation(계산 생략) | algorithmic-complexity, launch-overhead, low-occupancy, tail-latency | 3 |
| [`early-stop-partial-sort`](../ontology/techniques/early-stop-partial-sort.md) | 필요한 개수만큼 순위가 매겨지면 정렬 중단(n_stop_if_ranked, n_fronts) | algorithmic-complexity | 2 |
| [`fixed-timestep-accumulator`](../ontology/techniques/fixed-timestep-accumulator.md) | 렌더 프레임과 분리된 고정 dt 누적기 루프 | correctness-risk | 2 |
| [`mask-only-boundary-tiles`](../ontology/techniques/mask-only-boundary-tiles.md) | 인과·국소 마스크가 필요한 블록만 마스크 반복, 나머지는 마스크 없는 반복 | branch-divergence, instruction-throughput | 2 |
| [`pad-dynamic-slice-view`](../ontology/techniques/pad-dynamic-slice-view.md) | 지도 테두리를 최대 시야만큼 패딩해 경계 분기 없이 dynamic_slice 로 고정 크기 시야 추출 | branch-divergence, recompilation | 2 |
| [`uniform-fastpath-vector-check`](../ontology/techniques/uniform-fastpath-vector-check.md) | 범위 축소를 Cody-Waite 3항으로 먼저 하고, 벡터 전체가 작은 범위인지 vtestallones 로 한 번 검사해 큰 인자 경로(Payne-Hanek rempif) 는 드물 때만 실행 | branch-divergence, instruction-throughput, register-pressure | 2 |
| [`act-halting-early-exit`](../ontology/techniques/act-halting-early-exit.md) | ACT 누적 정지확률로 위치별 반복 중단, 전부 멈추면 루프 탈출 | wallclock-eval-cost | 1 |
| [`active-list-compaction`](../ontology/techniques/active-list-compaction.md) | 활성 플래그의 프리픽스 합으로 활성 입자만 연속 목록에 압축해 이후 커널은 활성 수만큼만 launch | algorithmic-complexity, branch-divergence | 1 |
| [`batch-with-per-slice-fallback`](../ontology/techniques/batch-with-per-slice-fallback.md) | 일괄 연산 먼저, 실패하면 조각별로 재시도해 불가능 조각만 표시 | correctness-risk, python-overhead | 1 |
| [`carryless-prefix-xor`](../ontology/techniques/carryless-prefix-xor.md) | 따옴표 마스크에 clmul(전부 1 과 캐리리스 곱) = prefix-xor 로 '문자열 내부' 비트를 한 명령에, 블록 간 상태는 산술 시프트로 전달 | branch-divergence | 1 |
| [`conditional-softmax-rescale`](../ontology/techniques/conditional-softmax-rescale.md) | FA4 — 행 최대가 임계(log2 단위)보다 적게 오르면 O 재스케일 생략(rescale_threshold) | instruction-throughput | 1 |
| [`early-exit-unconverged`](../ontology/techniques/early-exit-unconverged.md) | 최적화 중엔 운용점 하나라도 미수렴이면 나머지 해석 중단 | wallclock-eval-cost | 1 |
| [`encoded-task-switch`](../ontology/techniques/encoded-task-switch.md) | 과제 규칙을 정수 인코딩 배열로 두고 lax.switch 디코딩을 scan — env 마다 다른 규칙도 같은 프로그램으로 vmap | branch-divergence, recompilation | 1 |
| [`event-aligned-step-clamp`](../ontology/techniques/event-aligned-step-clamp.md) | 다음 이벤트 시각에 스텝 끝을 맞추기 | correctness-risk, iteration-count | 1 |
| [`event-overshoot-dense-interp`](../ontology/techniques/event-overshoot-dense-interp.md) | 이벤트·센서 샘플 시점을 강제 시간 노드로 쪼개지 않고 적응 스텝이 넘어간 뒤 dense_output 보간으로 평가 | iteration-count | 1 |
| [`event-root-spline-localization`](../ontology/techniques/event-root-spline-localization.md) | 이벤트 함수 영점을 최근 스텝 점들로 만든 스플라인 위에서 brentq 로 찾음 | correctness-risk, wallclock-eval-cost | 1 |
| [`fixed-iteration-scan-solver`](../ontology/techniques/fixed-iteration-scan-solver.md) | 반복 솔버(Jacobi·다중격자 V-cycle·smoother)를 lax.scan 고정 횟수로, 수렴하면 cond로 건너뜀 | branch-divergence, host-sync | 1 |
| [`host-precompute-stage-inputs`](../ontology/techniques/host-precompute-stage-inputs.md) | RK4 각 단계의 시각·제어 입력을 호스트에서 미리 보간해 배열로 전달(jit 안 데이터 의존 분기 제거) | branch-divergence, recompilation | 1 |
| [`inbounds-after-explicit-check`](../ontology/techniques/inbounds-after-explicit-check.md) | 루프 밖에서 한 번 축 검사 후 @inbounds 전파(전역 bounds-check 끄기 금지) | instruction-throughput | 1 |
| [`multirate-model-scheduling`](../ontology/techniques/multirate-model-scheduling.md) | 모델·FCS 채널별 실행 주기(rate, execrate)로 N 프레임마다만 실행 | wallclock-eval-cost | 1 |
| [`skip-eval-zero-prior`](../ontology/techniques/skip-eval-zero-prior.md) | 사전확률 0 인 후보는 모델 평가 생략 | wallclock-eval-cost | 1 |
| [`smooth-piecewise-blend`](../ontology/techniques/smooth-piecewise-blend.md) | 구간식 모델(대기층) 경계를 3차 다항식으로 이어 매끄럽게, 마스크로 분기 제거 | branch-divergence, ill-conditioning | 1 |
| [`static-entity-skip`](../ontology/techniques/static-entity-skip.md) | 정적 모델·하위 링크 집합을 유지해 갱신 제외 | wallclock-eval-cost | 1 |
| [`static-shape-action-mask`](../ontology/techniques/static-shape-action-mask.md) | 가변 길이 조합 문제를 최대 크기 고정 배열 + 불리언 행동 마스크로 표현(.at[].set 갱신) | branch-divergence, recompilation | 1 |
| [`two-arity-zoh-walk`](../ontology/techniques/two-arity-zoh-walk.md) | 연속 내부 스테이지(0-인자)와 이산 경계(tick 인자)용 컴파일 워크를 이원화해 핫패스 분기 제거 | branch-divergence, instruction-throughput | 1 |
| [`verlet-skin-lazy-rebuild`](../ontology/techniques/verlet-skin-lazy-rebuild.md) | 컷오프에 스킨(dr_threshold)을 더해 이웃을 만들고, 최대 이동이 스킨/2 를 넘을 때만 lax.cond 로 재구성 | algorithmic-complexity | 1 |
| [`warp-coalesced-requests`](../ontology/techniques/warp-coalesced-requests.md) | 워프 전체가 같은 목적지면 __match_all_sync 로 확인 후 리더 하나가 대표로 요청 발행 | instruction-throughput, latency-bound | 1 |

## launch-sync

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`cuda-graph-capture`](../ontology/techniques/cuda-graph-capture.md) | 학습 스텝의 순전파+역전파만 CUDA 그래프로 캡처, 클리핑·optimizer.step 은 그래프 밖 | gpu-idle, host-sync, launch-overhead, python-overhead | 27 |
| [`no-host-sync`](../ontology/techniques/no-host-sync.md) | 최대 64 스텝 묶음 제출, 발산 검사는 묶음 끝에서, 팬 피드백은 장치에서 | activation-memory, gpu-idle, host-sync, launch-overhead | 10 |
| [`launch-coalescing`](../ontology/techniques/launch-coalescing.md) | 탐욕 맵 융합(greedy_fuse)으로 이웃 맵·병렬 맵을 하나로 합쳐 중간 배열 왕복 제거 | host-sync, launch-overhead, memory-bandwidth, python-overhead, tail-latency | 6 |
| [`padded-shape-bucket-cudagraph`](../ontology/techniques/padded-shape-bucket-cudagraph.md) | 배치 크기를 미리 정한 버킷으로 패딩해 버킷별 CUDA Graph 재생(FULL/PIECEWISE) | launch-overhead, python-overhead | 4 |
| [`side-streams`](../ontology/techniques/side-streams.md) | 캡처 중일 때만 두 번째 스트림을 돌려줘 의존 없는 단계를 분기·합류(side_stream) | communication, gpu-idle, low-occupancy, pcie-transfer | 4 |
| [`async-dispatch-no-sync`](../ontology/techniques/async-dispatch-no-sync.md) | 파이썬 오버헤드를 비동기 디스패치로 흡수: 모델/배치가 크면 jax.jit 와 nnx.jit 시간이 수렴 | gpu-idle, host-sync, latency-bound, measurement-error, python-overhead | 3 |
| [`programmatic-dependent-launch`](../ontology/techniques/programmatic-dependent-launch.md) | 커널 머리에 T.pdl_sync() 로 앞 커널 꼬리와 겹침(get_pdl 설정) | gpu-idle, latency-bound, launch-overhead, tail-latency | 3 |
| [`async-output-copy-stream`](../ontology/techniques/async-output-copy-stream.md) | 출력 GPU→CPU 복사를 별도 스트림·고정 메모리 non_blocking 으로, 이벤트로 준비 확인 | gpu-idle, host-sync, pcie-transfer, postprocessing-cost | 2 |
| [`device-tensor-hyperparams`](../ontology/techniques/device-tensor-hyperparams.md) | lr·step 카운터를 장치 텐서로 두어 스케줄러가 제자리 갱신, 그래프 재생이 최신 값을 읽게 | host-sync, recompilation | 2 |
| [`flag-in-data-protocol`](../ontology/techniques/flag-in-data-protocol.md) | 데이터와 깃발을 같은 원자 저장 단위에 넣어 펜스 없이 수신 확인(LL·LL128) | host-sync, latency-bound | 2 |
| [`async-stream-partitioning`](../ontology/techniques/async-stream-partitioning.md) | 그래프를 장치 실행 구간(partition)으로 묶고 서로 독립인 구간을 동시 실행(타임라인 펜스로만 동기화)하도록 스트림 스케줄 | gpu-idle, host-sync, launch-overhead | 1 |
| [`auto-stream-assignment`](../ontology/techniques/auto-stream-assignment.md) | 연산자 그래프를 위상 정렬해 GPU 기여 노드에만 스트림을 배정하고 생산자 스트림을 재사용(동기화 최소화) | gpu-idle, host-sync | 1 |
| [`batched-apply-fetch-once`](../ontology/techniques/batched-apply-fetch-once.md) | 모든 물체·관절 상태를 스텝당 한 번 gpu_apply_* 묶음, 한 번 gpu_fetch_* 묶음으로 동기화하고 순서 위반은 assert | correctness-risk, host-sync, launch-overhead | 1 |
| [`batched-host-scalar-reads`](../ontology/techniques/batched-host-scalar-reads.md) | CUDA 텐서의 bool()·isinf 검사값들을 추적 시작 시 한 번의 D2H 복사로 모아 두고 검사는 사본을 읽음 | host-sync | 1 |
| [`conditional-graph-nodes`](../ontology/techniques/conditional-graph-nodes.md) | 미수렴 world 수(nsolving)를 장치 배열로 두고 wp.capture_while 로 반복, sleep·wake 는 capture_if | gpu-idle, host-sync | 1 |
| [`cuda-graph-node-param-patch`](../ontology/techniques/cuda-graph-node-param-patch.md) | 녹화한 그래프의 커널 노드 인자 중 바뀐 포인터만 비교해 노드 파라미터를 갱신하고 재생(재캡처 없음) | launch-overhead, python-overhead, recompilation | 1 |
| [`cuda-graph-scope-selection`](../ontology/techniques/cuda-graph-scope-selection.md) | 전체 반복(fwd+bwd) 그래프와 층별(TE attn·mlp·moe_router) 범위 그래프 중 선택 — 정적 모양, 워밍업 3, RNG 추적기 필수, NaN 검사·CPU 오프로딩과 비호환 | gpu-idle, launch-overhead, python-overhead | 1 |
| [`device-loop-krylov`](../ontology/techniques/device-loop-krylov.md) | 오른쪽 전처리 GMRES 의 Arnoldi 를 lax.fori_loop, 재시작을 lax.while_loop 로 — 호스트 왕복 없음 | host-sync | 1 |
| [`epoch-flag-double-buffer`](../ontology/techniques/epoch-flag-double-buffer.md) | 호출마다 깃발 값을 1 씩 올리고(세대) 스크래치를 flag%N 으로 번갈아 써 버퍼 초기화·정리 단계 제거 | latency-bound, launch-overhead | 1 |
| [`fast-collective-init-redis`](../ontology/techniques/fast-collective-init-redis.md) | NCCL 통신 그룹 초기화를 TCPStore→Redis, 그룹 생성 순서 변경으로 장벽 O(n²)→O(n) | developer-time, host-sync | 1 |
| [`generated-arg-marshalling`](../ontology/techniques/generated-arg-marshalling.md) | 커널 인자 설정·enqueue 파이썬 코드를 시그니처별로 생성해 영속 캐시(인자당 해석 오버헤드 제거) | launch-overhead, python-overhead | 1 |
| [`group-aggregated-collectives`](../ontology/techniques/group-aggregated-collectives.md) | 여러 집합 통신을 ncclGroupStart/End 로 묶어 한 번에 실행(호출 오버헤드 상각) | latency-bound, launch-overhead | 1 |
| [`hybrid-sleep-spin-timer`](../ontology/techniques/hybrid-sleep-spin-timer.md) | 주기 실행기에서 큰 대기는 sleep, 마지막 1 ms는 yield 스핀으로 정밀 주기 유지 | tail-latency | 1 |
| [`lazy-graph-eval-batching`](../ontology/techniques/lazy-graph-eval-batching.md) | 지연 평가로 그래프를 모은 뒤 eval — 너무 잦은 eval(고정 오버헤드)과 너무 큰 그래프 사이 균형 | host-sync, launch-overhead | 1 |
| [`multi-tensor-apply`](../ontology/techniques/multi-tensor-apply.md) | 여러 텐서 주소·크기를 커널 인자 구조체에 담아(깊이별 최대 110/64/48/36/30개) 하나의 런치로 옵티마이저를 모든 텐서에 적용 | launch-overhead | 1 |
| [`response-cache-bitvector`](../ontology/techniques/response-cache-bitvector.md) | 매 스텝 반복되는 텐서 협상 결과를 캐시하고 랭크 간에는 캐시 비트만 비트 AND 로 합의 | host-sync, latency-bound | 1 |
| [`sitl-lockstep`](../ontology/techniques/sitl-lockstep.md) | PX4 SITL 과 lockstep(액추에이터 메시지 올 때까지 물리 대기) | correctness-risk, host-sync | 1 |
| [`synthetic-warmup-zero-lr`](../ontology/techniques/synthetic-warmup-zero-lr.md) | 측정 전 가짜 배치·lr 0·beta 1로 학습 스텝을 돌려 커널 선택·그래프 캡처·할당을 끝내고 상태 복원 | gpu-idle, launch-overhead, measurement-error, recompilation | 1 |
| [`whole-sampling-loop-graph`](../ontology/techniques/whole-sampling-loop-graph.md) | 추론 시 모든 역확산 스텝(난수·문맥 임베딩 포함)을 그래프 하나로 캡처 | launch-overhead, python-overhead | 1 |

## jit-compilation

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`jit-whole-step`](../ontology/techniques/jit-whole-step.md) | 스텝 전체 jit | host-sync, launch-overhead, memory-roundtrip, pcie-transfer, python-overhead, recompilation | 18 |
| [`static-args-recompile-guard`](../ontology/techniques/static-args-recompile-guard.md) | 형상을 정하는 값은 StaticEnvParams(정적), 수치 값은 EnvParams(추적) 로 분리 | python-overhead, recompilation | 10 |
| [`precompile-workload`](../ontology/techniques/precompile-workload.md) | 비강성(Tsit5)·강성(Rodas5P, Robertson) 대표 풀이를 사전 컴파일 | developer-time, measurement-error, recompilation | 9 |
| [`jit-kernel-compile-cache`](../ontology/techniques/jit-kernel-compile-cache.md) | 프리미티브 캐시 — 생성된 프리미티브를 키(연산·형태·속성) 로 LRU 보관해 JIT 재생성 회피 | developer-time, lock-contention, recompilation | 5 |
| [`runtime-jit-shape-specialized-kernel`](../ontology/techniques/runtime-jit-shape-specialized-kernel.md) | 헤드 차원·dtype 별 JIT 컴파일 + 아키텍처별 사전 빌드 cubin/jit-cache 휠 | developer-time, instruction-throughput, recompilation, register-pressure | 3 |
| [`torch-compile-fullgraph`](../ontology/techniques/torch-compile-fullgraph.md) | 블록·함수 단위 torch.compile(전체 모델 대신 반복 블록) — 컴파일 시간 줄이고 같은 그래프 재사용 | launch-overhead, memory-roundtrip, python-overhead, recompilation | 3 |
| [`atomic-publish-cache`](../ontology/techniques/atomic-publish-cache.md) | 컴파일은 <root>/tmp/<uuid> 에서, fsync 후 디렉터리 rename 으로 원자적 게시 + .committed 표식 — 여러 노드·사용자가 같은 캐시 디렉터리를 안전하게 공유 | correctness-risk, developer-time, preprocessing-cost, recompilation | 2 |
| [`optional-jit-backend`](../ontology/techniques/optional-jit-backend.md) | numpy/numba/JAX 백엔드 런타임 선택, numba njit(cache=True, parallel=True) 지연 컴파일, JAX 커널은 lru_cache | python-overhead, recompilation | 2 |
| [`scan-rollout-compile-time`](../ontology/techniques/scan-rollout-compile-time.md) | 폐루프 다단 롤아웃을 파이썬 루프 대신 keras.ops.scan / tf.while_loop 로 | developer-time, python-overhead, recompilation | 2 |
| [`type-erasure-despecialize`](../ontology/techniques/type-erasure-despecialize.md) | 목적함수 타입을 Any 필드 뒤로 숨겨 솔버·AD 캐시 컴파일을 목적함수마다 다시 하지 않음 | developer-time, recompilation | 2 |
| [`xla-custom-call-env`](../ontology/techniques/xla-custom-call-env.md) | 환경 send/recv 를 XLA 커스텀 콜로 등록해 jax.jit 루프 안에서 호출 | host-sync, python-overhead | 2 |
| [`adaptive-loop-scan-saveat`](../ontology/techniques/adaptive-loop-scan-saveat.md) | 저장점 축은 scan, 각 구간은 while_loop 거절 루프 + 보간으로 저장점에 정확히 맞춤 | python-overhead, recompilation | 1 |
| [`aot-export-structural-hash-cache`](../ontology/techniques/aot-export-structural-hash-cache.md) | 기호 AST 구조 해시를 키로 jax.export 직렬화 산출물을 디스크 캐시 | developer-time, recompilation | 1 |
| [`auto-compile-reduce-overhead`](../ontology/techniques/auto-compile-reduce-overhead.md) | 수식 모드 전환 시 CUDA 가 있으면 forward 를 torch.compile(mode="reduce-overhead") 로 자동 감쌈, 실패하면 원래 forward 유지 | launch-overhead, python-overhead | 1 |
| [`cache-key-quantization`](../ontology/techniques/cache-key-quantization.md) | 캐시 키(허용오차)를 10의 거듭제곱으로 내림해 콜드 셋업 방지 | recompilation | 1 |
| [`cached-partial-graph-traversal`](../ontology/techniques/cached-partial-graph-traversal.md) | nnx.cached_partial 로 모델·옵티마이저 그래프 순회를 캐시, 매 스텝 상태 평탄화만 | python-overhead | 1 |
| [`casadi-jit-helper-functions`](../ontology/techniques/casadi-jit-helper-functions.md) | CasADi 도우미 함수 JIT(-O3, ccache gcc) | python-overhead, recompilation | 1 |
| [`chunked-unrolled-tuple-walk`](../ontology/techniques/chunked-unrolled-tuple-walk.md) | 스케줄 엔트리를 참조 보유 청크 튜플 + @noinline 장벽 + @generated 전개로 순회 | launch-overhead, memory-bandwidth, recompilation | 1 |
| [`compile-ocp-once-to-function`](../ontology/techniques/compile-ocp-once-to-function.md) | OCP 를 to_function 으로 한 번 함수화해 매 주기 set_value+solve 재구성 비용 제거 | python-overhead | 1 |
| [`compile-step-not-loop`](../ontology/techniques/compile-step-not-loop.md) | 적분 한 스텝만 torch.compile(dynamic=False), 지평선 루프는 파이썬에 두어 커리큘럼에도 재컴파일 없음 | launch-overhead, python-overhead, recompilation | 1 |
| [`compile-time-constant-precompute`](../ontology/techniques/compile-time-constant-precompute.md) | jax.ensure_compile_time_eval로 연산자 상수(고유값·역행렬)를 추적 밖에서 한 번만 계산 | recompilation, wallclock-eval-cost | 1 |
| [`compiled-objective-reactant`](../ontology/techniques/compiled-objective-reactant.md) | 목적함수·도함수를 Reactant(XLA)로 추적 컴파일하고 서명별 thunk 캐시 | launch-overhead, pcie-transfer, python-overhead | 1 |
| [`custom-op-fake-for-compile`](../ontology/techniques/custom-op-fake-for-compile.md) | 외부 CUDA 커널을 torch.library.custom_op + register_fake 로 감싸 torch.compile 그래프 끊김 없이 사용 | python-overhead, recompilation | 1 |
| [`dependency-slimming-load-time`](../ontology/techniques/dependency-slimming-load-time.md) | 재수출 의존성 정리로 로드 시간 절반 | developer-time, recompilation | 1 |
| [`device-lto-link`](../ontology/techniques/device-lto-link.md) | -dlto + nvJitLink로 장치 코드 전체 링크 타임 최적화 | instruction-throughput, register-pressure | 1 |
| [`escape-analysis-noinline-barrier`](../ontology/techniques/escape-analysis-noinline-barrier.md) | 필드 저장 전용 소비자에 @noinline 입력 수집 장벽을 두어 컴파일러 탈출 분석 O(N^3) 폭발 차단 | developer-time, recompilation | 1 |
| [`fixed-shape-projection`](../ontology/techniques/fixed-shape-projection.md) | 물체가 움직여도 배열 모양이 고정되도록 전 격자에 커널 적용(위상 변화 없는 미분 가능 투영) | recompilation | 1 |
| [`function-barrier-type-stability`](../ontology/techniques/function-barrier-type-stability.md) | Julia 함수 장벽으로 타입 안정성 확보 | python-overhead | 1 |
| [`gpu-pipeline-binary-cache`](../ontology/techniques/gpu-pipeline-binary-cache.md) | Vulkan SPIR-V·드라이버 파이프라인 캐시를 파일로 저장해 콜드 스타트 제거(엄격한 무효화) | recompilation, tail-latency | 1 |
| [`jit-dummy-warmup`](../ontology/techniques/jit-dummy-warmup.md) | 실시간 루프 진입 전 더미 입력으로 모든 Numba JIT 함수를 사전 컴파일(warm-up) | recompilation, tail-latency | 1 |
| [`jit-extension-version-cache`](../ontology/techniques/jit-extension-version-cache.md) | 장치별 C++/CUDA 확장을 첫 사용 시 torch.utils.cpp_extension.load 로 JIT 빌드하고 빌드 디렉터리에 torch 버전 파일을 남겨 버전이 바뀔 때만 재빌드 | developer-time, recompilation | 1 |
| [`numba-jit-enumeration`](../ontology/techniques/numba-jit-enumeration.md) | 조합 열거·검증 루프를 numba njit(parallel)로 컴파일하고 사전 워밍업 | python-overhead, recompilation | 1 |
| [`numba-njit-hot-helpers`](../ontology/techniques/numba-njit-hot-helpers.md) | 작은 핫 수식(추력·토크, 회전행렬)만 numba njit 정적 함수로 분리 | python-overhead | 1 |
| [`per-layer-compile`](../ontology/techniques/per-layer-compile.md) | 모델 전체 대신 트랜스포머 층마다 torch.compile(동일 층 재사용으로 컴파일 시간 단축) | developer-time, recompilation | 1 |
| [`persistent-compilation-cache`](../ontology/techniques/persistent-compilation-cache.md) | 디스크 영속 컴파일 캐시(+XLA 퓨전별 오토튠 캐시) | developer-time, recompilation | 1 |
| [`ptx-once-driver-jit-regcap`](../ontology/techniques/ptx-once-driver-jit-regcap.md) | PTX 는 한 번만 만들고 드라이버 JIT 옵션(CU_JIT_MAX_REGISTERS)만 바꿔 레지스터 상한별 모듈 로드 | developer-time, recompilation | 1 |
| [`scalar-expression-graph-sx`](../ontology/techniques/scalar-expression-graph-sx.md) | 스칼라 기호(SX) 그래프로 스칼라 위주 연산 가속 | algorithmic-complexity, python-overhead | 1 |
| [`scan-fold-constant-graph`](../ontology/techniques/scan-fold-constant-graph.md) | 루프를 fold 노드 하나로 — 길이와 무관한 고정 크기 그래프 | memory-capacity, recompilation | 1 |
| [`self-registering-type-dispatch`](../ontology/techniques/self-registering-type-dispatch.md) | defaultdict.__missing__ 로 처음 본 타입만 검사해 처리기를 등록, 이후 같은 타입은 dict 조회 한 번(정적 메서드로 바인딩 비용 제거) | python-overhead | 1 |
| [`serialized-executable-cache`](../ontology/techniques/serialized-executable-cache.md) | 입력 시그니처별 컴파일 실행 파일을 serialize_executable 로 저장, 다음 프로세스는 백그라운드 스레드에서 역직렬화해 바로 호출 | developer-time, recompilation | 1 |
| [`shape-bucket-padding`](../ontology/techniques/shape-bucket-padding.md) | 가변 크기 데이터를 2의 거듭제곱·10의 배수로 패딩하고 마스크로 무시해 jit 재컴파일 횟수를 로그 수준으로 | recompilation | 1 |
| [`skip-backward-codegen`](../ontology/techniques/skip-backward-codegen.md) | 미분 안 쓰는 커널은 enable_backward=False 로 역방향 커널 생성·컴파일 생략 | developer-time, recompilation | 1 |
| [`static-then-dynamic-recompile`](../ontology/techniques/static-then-dynamic-recompile.md) | 처음엔 모든 모양을 정적으로 컴파일, 가드 실패로 흔들린 차원만 동적으로 표시해 한 번 재컴파일 | recompilation | 1 |
| [`trace-prune-wrapper-ops`](../ontology/techniques/trace-prune-wrapper-ops.md) | 함수 호출을 기록해 출력에서 역추적, 래퍼·미사용 연산을 뺀 DAG 로 재실행 | python-overhead | 1 |
| [`xla-jit-default-on-gpu`](../ontology/techniques/xla-jit-default-on-gpu.md) | TF 백엔드에서 GPU 있으면 XLA jit_compile 자동 켬, JAX 는 학습 스텝 jax.jit | launch-overhead, python-overhead | 1 |

## vectorization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`vmap-batching`](../ontology/techniques/vmap-batching.md) | 함수형 환경(FuncEnv)의 transition·reward·observation 을 jax.vmap 으로 벡터화 | iteration-count, low-occupancy, python-overhead, recompilation | 15 |
| [`vectorized-acquisition-local-search`](../ontology/techniques/vectorized-acquisition-local-search.md) | 획득함수 최적화를 벡터화 전략(Eagle/무작위) + jax.lax.fori_loop 로 jit 한 번에(제안 배치 25, 최대 75,000 평가) | launch-overhead, python-overhead | 2 |
| [`analytic-gradient-vectorized`](../ontology/techniques/analytic-gradient-vectorized.md) | 불확실성 기울기를 해석식 + einsum 으로 질의점 일괄 계산 | python-overhead | 1 |
| [`batched-cfg-doubling`](../ontology/techniques/batched-cfg-doubling.md) | 분류기 없는 안내(CFG)의 조건·무조건 두 번 평가를 배치 두 배 한 번으로 | launch-overhead | 1 |
| [`batched-element-matrices-einsum`](../ontology/techniques/batched-element-matrices-einsum.md) | 요소별 국소 강성·변환을 루프 대신 (요소, 12, 12) 배치 einsum으로 | python-overhead | 1 |
| [`batched-frequency-linear-solve`](../ontology/techniques/batched-frequency-linear-solve.md) | 주파수 축 전체를 einsum 교차스펙트럼 + 배치 np.linalg.solve 한 번 | python-overhead | 1 |
| [`batched-hyperparameter-population-eval`](../ontology/techniques/batched-hyperparameter-population-eval.md) | 하이퍼파라미터 후보 J개를 쌓아 한 번의 일괄 Cholesky/GLS 로 평가 | python-overhead, wallclock-eval-cost | 1 |
| [`batched-masked-bracket-root`](../ontology/techniques/batched-masked-bracket-root.md) | 스테이션별 스칼라 근찾기를 배열로 묶음 — 64점 격자에서 부호변화 브래킷(비유도 흐름에 가장 가까운 근 선택) 후 수렴 안 된 원소만 active 마스크로 Illinois regula falsi 동시 갱신 | iteration-count, python-overhead | 1 |
| [`batched-primal-derivative-contraction`](../ontology/techniques/batched-primal-derivative-contraction.md) | 순환(gamma)과 5개 안정성 미분(alpha, beta, p, q, r)을 (k, N) 행렬로 묶어 단일 Biot-Savart 기하 패스와 einsum으로 동시 평가 | memory-bandwidth, wallclock-eval-cost | 1 |
| [`batched-stateless-evaluate`](../ontology/techniques/batched-stateless-evaluate.md) | 인스턴스 상태 변경 없는 배치 평가 경로(fast_evaluate)로 객체 갱신 오버헤드 제거 | python-overhead, wallclock-eval-cost | 1 |
| [`batched-sweep-single-call`](../ontology/techniques/batched-sweep-single-call.md) | 격자 전체 조건을 한 배열로 쌓아 해석 한 번에 평가 | python-overhead | 1 |
| [`conv1d-gae`](../ontology/techniques/conv1d-gae.md) | γλ 기하급수 필터를 만들어 TD 오차 시퀀스에 conv1d 로 GAE 계산(궤적 분할·패딩, 임계값 아래 항 절단) | launch-overhead, python-overhead | 1 |
| [`einsum-vectorized-biot-savart`](../ontology/techniques/einsum-vectorized-biot-savart.md) | einsum·브로드캐스트로 Biot-Savart 영향 행렬 일괄 계산 | python-overhead | 1 |
| [`group-by-type-vmap`](../ontology/techniques/group-by-type-vmap.md) | 바디·액추에이터를 (관절 유형, 트리 레벨) 키로 묶어 그룹마다 vmap — 순차 트리 순회를 균질 배치로 | branch-divergence, python-overhead | 1 |
| [`horner-elemental-thermo-fit`](../ontology/techniques/horner-elemental-thermo-fit.md) | 9계수 NASA 열역학 다항식과 도함수를 공유 logT 인자를 받는 Fortran elemental Horner 형식으로 작성해 거듭제곱 호출 제거 및 벡터화 유도 | instruction-throughput, wallclock-eval-cost | 1 |
| [`lane-batched-bitwise-eval`](../ontology/techniques/lane-batched-bitwise-eval.md) | K 레인 배치 평가·배치 접선 스윕 - 레인별 누적 순서를 스칼라와 같게 해 비트 동일 보장, 레인 폭은 테이프 모양으로 비용 모델 선택 | memory-bandwidth, python-overhead | 1 |
| [`memory-bounded-chunked-vlm`](../ontology/techniques/memory-bounded-chunked-vlm.md) | 32 MiB 작업 메모리 상한 청킹과 공유변 중복 허용으로 NumPy 전면 벡터화 Biot-Savart 영향계수 조립 | memory-capacity, python-overhead | 1 |
| [`multi-re-vectorized-surrogate-batch`](../ontology/techniques/multi-re-vectorized-surrogate-batch.md) | 호환되는 다중 레이놀즈 수 폴라를 하나의 (N_re*N_alpha, 25) 행렬로 묶어 단일 GEMM 배치 추론 후 슬라이스 분배 | memory-bandwidth, python-overhead | 1 |
| [`pairwise-broadcast-interactions`](../ontology/techniques/pairwise-broadcast-interactions.md) | 다중 에이전트 상호 판정(거리·각도·명중)을 [n,n] 브로드캐스트 한 번으로 | algorithmic-complexity, python-overhead | 1 |
| [`prefix-scan-vectorization`](../ontology/techniques/prefix-scan-vectorization.md) | 순차 재귀를 누적 XOR(scan) 한 번으로 벡터화 | python-overhead | 1 |
| [`simd-loopvectorization-eval`](../ontology/techniques/simd-loopvectorization-eval.md) | 식 트리 평가에 LoopVectorization(turbo) SIMD + Bumper 범프 할당기(실험적) | instruction-throughput, memory-capacity | 1 |
| [`simd-stage-pairing`](../ontology/techniques/simd-stage-pairing.md) | 서로 독립인 RK 단계 두 개를 SIMD 벡터 하나로 묶어 RHS 동시 평가 | algorithmic-complexity | 1 |
| [`stack-postfix-program-execution`](../ontology/techniques/stack-postfix-program-execution.md) | 전위 토큰을 역순 스택으로 실행해 데이터 전체에 벡터화 평가 | python-overhead | 1 |
| [`time-vectorized-trajectory`](../ontology/techniques/time-vectorized-trajectory.md) | 시간축 전 노드를 한 벡터로 동시 계산(시간 루프 대신 num_nodes 배열 + 적분 행렬) | algorithmic-complexity, python-overhead | 1 |
| [`vectorized-ode-all-nodes`](../ontology/techniques/vectorized-ode-all-nodes.md) | ODE 컴포넌트를 num_nodes 축 벡터화 — 모든 배치점에서 한 번의 호출로 평가, 대각 Jacobian 은 rows=cols=arange 로 선언 | python-overhead, wallclock-eval-cost | 1 |
| [`vectorized-population-eval`](../ontology/techniques/vectorized-population-eval.md) | 개체군 전체를 한 번에 평가(벡터화 Problem), 원소별은 starmap/joblib/GPU 러너로 | python-overhead, wallclock-eval-cost | 1 |
| [`vectorized-segment-id`](../ontology/techniques/vectorized-segment-id.md) | diff→ne(0)→cum_sum 식 하나로 구간(이벤트) 번호 부여 | python-overhead | 1 |
| [`zobrist-xor-reduce`](../ontology/techniques/zobrist-xor-reduce.md) | 반복 국면 판정용 Zobrist 해시를 테이블 gather + lax.reduce(bitwise_xor) 로 계산, 이력 배열과 일괄 비교 | algorithmic-complexity | 1 |

## cpu-parallel

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`async-parallel-trial-workers`](../ontology/techniques/async-parallel-trial-workers.md) | 다중 프로세스 생산자 워커가 공유 큐에서 인덱스를 가져가 실행(Manager Lock·Event) | gpu-idle, load-imbalance, straggler, wallclock-eval-cost | 5 |
| [`thread-affinity-pinning`](../ontology/techniques/thread-affinity-pinning.md) | 작업 스레드를 지정 CPU(없으면 GPU 에 가까운 nvmlDeviceGetCpuAffinity)에 고정 | cache-miss, memory-bandwidth, thread-oversubscription | 3 |
| [`multi-instance-isolated-sims`](../ontology/techniques/multi-instance-isolated-sims.md) | 평가마다 UUID 임시 디렉터리에 XFOIL 작업 폴더 복사 후 실행·삭제 | correctness-risk, wallclock-eval-cost | 2 |
| [`offthread-native-call`](../ontology/techniques/offthread-native-call.md) | 긴 네이티브 시뮬 호출을 libuv 작업 스레드로(이벤트 루프 비차단) | preprocessing-cost, python-overhead, tail-latency | 2 |
| [`openmp-dynamic-schedule`](../ontology/techniques/openmp-dynamic-schedule.md) | 평가 시간이 들쭉날쭉한 개체 평가를 OpenMP SCHEDULE(DYNAMIC)으로 | load-imbalance | 2 |
| [`parallel-population-evaluation`](../ontology/techniques/parallel-population-evaluation.md) | ga/gamultiobj UseParallel + parpool(128) 로 개체 병렬 평가 | wallclock-eval-cost | 2 |
| [`process-pool-episode-parallel`](../ontology/techniques/process-pool-episode-parallel.md) | 시나리오 목록을 multiprocessing Pool.imap 으로 작업자에 분배, 공칭 실행은 pool.apply 로, 끝나면 풀 자동 종료 | python-overhead, wallclock-eval-cost | 2 |
| [`seeded-independent-run-pool`](../ontology/techniques/seeded-independent-run-pool.md) | 시드 고정 독립 실행을 스레드 풀로 | wallclock-eval-cost | 2 |
| [`access-conflict-parallel-scheduler`](../ontology/techniques/access-conflict-parallel-scheduler.md) | 시스템별 컴포넌트 접근 집합 충돌 비트셋으로 비충돌 시스템 자동 병렬 실행 | developer-time, load-imbalance | 1 |
| [`async-distributed-evaluation`](../ontology/techniques/async-distributed-evaluation.md) | 평가 분산 백엔드(multiprocessing/joblib/dask/ray), 비동기형은 끝나는 대로 처리 | load-imbalance, wallclock-eval-cost | 1 |
| [`async-multirate-worker-queue`](../ontology/techniques/async-multirate-worker-queue.md) | 무거운 저주파 서브모델(엔진 덱 10 Hz)과 I/O(시각화 60 Hz·디스크 로깅)를 별도 프로세스·스레드와 maxsize=1 최신값 큐로 비동기 분리 | python-overhead, serialization, tail-latency | 1 |
| [`barrier-parallel-postupdate`](../ontology/techniques/barrier-parallel-postupdate.md) | PostUpdate 시스템별 상주 스레드 + 시작/종료 배리어 | launch-overhead | 1 |
| [`batch-fitness-evaluator`](../ontology/techniques/batch-fitness-evaluator.md) | 알고리즘과 분리된 배치 적합도 평가기(bfe) — 결정벡터 묶음을 한 번에 프로세스 풀로 | python-overhead, wallclock-eval-cost | 1 |
| [`block-thread-split`](../ontology/techniques/block-thread-split.md) | 패널을 블록으로 나눠 블록당 std::thread, join 후 부분합 | wallclock-eval-cost | 1 |
| [`cacheline-aligned-work-slots`](../ontology/techniques/cacheline-aligned-work-slots.md) | 작업을 워커별 연속 구간으로 나누고(L2 친화), 슬롯을 64바이트 정렬해 거짓 공유 제거, 끝나면 링 순서로 남의 구간 훔치기 | cache-miss, load-imbalance, lock-contention | 1 |
| [`chunked-static-schedule`](../ontology/techniques/chunked-static-schedule.md) | 작업량·스레드 수·최대 청크로 static 청크 크기를 계산, 병렬 복사·설정은 청크 2048 static | load-imbalance, thread-oversubscription | 1 |
| [`cooperative-time-slicing`](../ontology/techniques/cooperative-time-slicing.md) | 핫루프에서 10 ms 마다 이벤트 루프에 양보 | tail-latency | 1 |
| [`future-pool-throttled-montecarlo`](../ontology/techniques/future-pool-throttled-montecarlo.md) | 몬테카를로 샘플을 std::async future 목록으로 num_threads 개까지만 띄우고 완료된 것만 회수 | load-imbalance, thread-oversubscription | 1 |
| [`hot-loop-batch-class`](../ontology/techniques/hot-loop-batch-class.md) | 항목 배열을 한 번 Rust 로 넘겨 보관하는 FnBatch 클래스 생성, run/rank 가 rayon par_iter 로 모든 코어에서 실행 | launch-overhead, python-overhead | 1 |
| [`lockfree-action-state-queues`](../ontology/techniques/lockfree-action-state-queues.md) | 원자 포인터 링 버퍼 + 경량 세마포어 행동 큐, 슬롯 원자 오프셋 상태 버퍼 | host-sync, python-overhead | 1 |
| [`low-overhead-thread-pool`](../ontology/techniques/low-overhead-thread-pool.md) | 태스크 스케줄러를 우회하는 경량 스레드(Polyester @batch) + 1스레드면 직렬 | launch-overhead | 1 |
| [`map-replica-workspace-partition`](../ontology/techniques/map-replica-workspace-partition.md) | Function.map(n, openmp\|thread) — 복제 i 마다 arg/res/iw/w 를 i*sz 로 분할, 메모리 객체 미리 체크아웃해 락 없이 병렬 | load-imbalance, lock-contention | 1 |
| [`mpi-dynamic-task-farm`](../ontology/techniques/mpi-dynamic-task-farm.md) | MPI 마스터가 ready 신호를 보낸 워커에 다음 하중 케이스를 보내는 동적 분배(ready/start/done/exit 태그), 결과는 케이스별 HDF5 | load-imbalance | 1 |
| [`mpi-multistart-best-of`](../ontology/techniques/mpi-multistart-best-of.md) | MPI 랭크별 무작위 초기 표본 다중 시작 후 최선 수집 | wallclock-eval-cost | 1 |
| [`mpi-round-robin-population-eval`](../ontology/techniques/mpi-round-robin-population-eval.md) | 개체 i 를 rank = i % size 에 배정해 평가, gather/bcast 로 세대 동기화 | load-imbalance, wallclock-eval-cost | 1 |
| [`mpi-scatter-model-eval`](../ontology/techniques/mpi-scatter-model-eval.md) | 모델 평가만 MPI scatter/allgather | wallclock-eval-cost | 1 |
| [`native-kernel-ctypes-offload`](../ontology/techniques/native-kernel-ctypes-offload.md) | 핫 루프(UVLM·보 솔버)는 C++/Fortran 공유 라이브러리, 파이썬은 ctypes 로 조립만 | python-overhead | 1 |
| [`nogil-dynamic-part-scheduling`](../ontology/techniques/nogil-dynamic-part-scheduling.md) | nogil 컴파일 커널을 스레드 풀이 공유 카운터로 다음 조각을 가져가며 실행(스레드당 약 4 조각, 최소 8 블록), 결과 비트 동일 | load-imbalance, straggler | 1 |
| [`numa-first-touch`](../ontology/techniques/numa-first-touch.md) | CPU 다중 스레드에서 배열을 쓸 스레드가 먼저 초기화(first-touch) | memory-bandwidth | 1 |
| [`numa-irq-pinning`](../ontology/techniques/numa-irq-pinning.md) | 통신 프로세스를 NIC 가 붙은 NUMA 노드에 고정하고 NIC 인터럽트도 같은 노드로 | cache-miss, latency-bound | 1 |
| [`omp-schedule-hybrid-cores`](../ontology/techniques/omp-schedule-hybrid-cores.md) | P/E 혼합 코어는 OMP_SCHEDULE=dynamic, 동종 코어(AMD)는 static/auto | load-imbalance, thread-oversubscription | 1 |
| [`openmp-matrix-free-stencil`](../ontology/techniques/openmp-matrix-free-stencil.md) | C++ 유한체적 A·x(내부+경계 잔차)를 | memory-capacity | 1 |
| [`openmp-stage-parallel`](../ontology/techniques/openmp-stage-parallel.md) | 지평선 단계별 선형화·메모리 연결을 omp for nowait 로 병렬, 끝나면 스레드 수 복원 | algorithmic-complexity | 1 |
| [`optional-ray-remote-decorator`](../ontology/techniques/optional-ray-remote-decorator.md) | ray 가 있으면 remote 함수로, 없으면 직접 호출로 떨어지는 병렬화 데코레이터 | developer-time | 1 |
| [`parallel-chunked-pread`](../ontology/techniques/parallel-chunked-pread.md) | 큰 I/O 를 4MiB 작업으로 쪼개 스레드 풀에서 병렬 pread/pwrite, 1MiB 미만은 스레드 풀 우회 | dataloader-stall, latency-bound, thread-oversubscription | 1 |
| [`parallel-input-sets-bit-identical`](../ontology/techniques/parallel-input-sets-bit-identical.md) | 입력 파라미터 집합 여러 개를 rayon 풀로 병렬 풀이, 직렬 루프와 비트 동일 | wallclock-eval-cost | 1 |
| [`parallel-mode-availability-check`](../ontology/techniques/parallel-mode-availability-check.md) | 다중 프로세스 실행 가능·유리 여부를 환경으로 자동 판정, 기본은 비활성 | communication, serialization | 1 |
| [`parallel-tree-predict`](../ontology/techniques/parallel-tree-predict.md) | 랜덤 포레스트 트리별 예측을 스레드 병렬(sharedmem)로 | python-overhead | 1 |
| [`parallelism-mode-switch`](../ontology/techniques/parallelism-mode-switch.md) | serial / multithreading / multiprocessing / 클러스터(slurm 등) 선택, 결정론은 serial 에서만 | load-imbalance, memory-capacity | 1 |
| [`per-node-parallel-derivatives`](../ontology/techniques/per-node-parallel-derivatives.md) | 지평선 노드별 동역학·비용·미분 계산을 스레드 병렬(parallelFor), 비용 합은 omp simd reduction | wallclock-eval-cost | 1 |
| [`pluggable-parallel-eval-backend`](../ontology/techniques/pluggable-parallel-eval-backend.md) | 함수 평가 병렬 백엔드(joblib·futures·mpire)를 프로토콜로 교체 | wallclock-eval-cost | 1 |
| [`problem-size-resource-request`](../ontology/techniques/problem-size-resource-request.md) | 현재 메시 정점 수 / 코어당 정점 수로 계산 노드 수를 자동 요청 | load-imbalance, wallclock-eval-cost | 1 |
| [`shard-data-generation`](../ontology/techniques/shard-data-generation.md) | 비행 데이터 생성을 --shard i --n-shards N 으로 배열 작업 분할 | wallclock-eval-cost | 1 |
| [`single-writer-snapshot-threads`](../ontology/techniques/single-writer-snapshot-threads.md) | 데이터마다 소유 스레드 1개, 다른 스레드는 불변 스냅샷만 읽고 명령은 큐로 | host-sync | 1 |
| [`spawn-only-process-pool`](../ontology/techniques/spawn-only-process-pool.md) | 플랫폼 무관하게 spawn 시작 방식 강제 + 풀 생성 중 SIGINT 무시 + 전역 공유 풀 | correctness-risk | 1 |
| [`stateless-tile-ukernel-api`](../ontology/techniques/stateless-tile-ukernel-api.md) | 상태 없는 마이크로커널이 출력의 일부 타일(m_idx, n_idx) 만 처리 — 스레드 분배·스케줄은 호출 런타임에 맡김 | developer-time, thread-oversubscription | 1 |
| [`static-rank-partition`](../ontology/techniques/static-rank-partition.md) | rank 별 균등 분할 인덱스(load_balance_inds) | load-imbalance | 1 |
| [`subprocess-eval-pool-timeout`](../ontology/techniques/subprocess-eval-pool-timeout.md) | 평가를 독립 프로세스로 동시 N개 실행, 머신파일 코어 분배, 시간 초과 시 kill하고 폴더 보존 | load-imbalance, tail-latency | 1 |
| [`task-graph-executor`](../ontology/techniques/task-graph-executor.md) | Taskflow 작업 그래프(for_each_index·조건 노드)로 CPU 병렬·GPU 커널 순서화 | launch-overhead, load-imbalance | 1 |
| [`task-parallel-offline-stage`](../ontology/techniques/task-parallel-offline-stage.md) | PyCOMPSs @task 로 축소·보간 오프라인 단계를 작업 병렬 | wallclock-eval-cost | 1 |
| [`thread-count-invariant-parallelism`](../ontology/techniques/thread-count-invariant-parallelism.md) | 연산 순서를 고정해 스레드 수와 무관하게 비트 동일한 병렬 분해 | correctness-risk, numerical-drift | 1 |
| [`thread-count-sweep-for-packing`](../ontology/techniques/thread-count-sweep-for-packing.md) | 작은 모델은 스레드 1–32 스윕으로 스텝 시간을 재 노드당 여러 런을 채우는 CPU 수 결정 | load-imbalance, wallclock-eval-cost | 1 |
| [`thread-safety-level-declaration`](../ontology/techniques/thread-safety-level-declaration.md) | 문제·알고리즘이 스레드 안전 수준을 선언, 파이썬 객체는 none → 스레드 섬 대신 프로세스 섬 자동 선택 | correctness-risk, python-overhead | 1 |
| [`threadpool-parallel-rollouts`](../ontology/techniques/threadpool-parallel-rollouts.md) | 샘플 정책 롤아웃을 스레드 풀에 작업으로 던지고 WorkerId 별 mjData 재사용 | memory-roundtrip, wallclock-eval-cost | 1 |
| [`unified-par-layer`](../ontology/techniques/unified-par-layer.md) | rayon 병렬과 순차 폴백(wasm 스레드 없음)을 헬퍼 두 개에 몰아 한 코드 경로로, 원소별 연산만 통과시켜 결과 동일 | correctness-risk, developer-time | 1 |
| [`work-stealing-coprime-walk`](../ontology/techniques/work-stealing-coprime-walk.md) | 작업자별 실행 큐 + 빈 큐 작업자는 서로소 보폭의 무작위 순회로 다른 큐에서 훔침(소유자 PopFront 는 단일 스레드 최적화) | load-imbalance, lock-contention | 1 |
| [`worker-initializer-state-ship`](../ontology/techniques/worker-initializer-state-ship.md) | 프로세스 풀 작업자 초기화(initializer)에서 무거운 린터 객체를 dill 로 한 번만 역직렬화해 전역에 두고, 작업 단위(파일)에는 경로만 보냄 - 결과는 메시지·통계·map 데이터만 돌려받아 부모에서 checker 별 reduce | python-overhead, serialization | 1 |
| [`worker-pool-scatter`](../ontology/techniques/worker-pool-scatter.md) | 워커 풀에 모델 push·훈련집합 scatter 후 병렬 평가 | communication, wallclock-eval-cost | 1 |

## multi-device

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`fp8-weight-allgather`](../ontology/techniques/fp8-weight-allgather.md) | FSDP2 에서 가중치를 FP8 로 캐스팅한 뒤 all-gather(통신량 절반), 모든 가중치 amax 는 _foreach_norm(inf)+stack 으로 all-reduce 1회에 미리 계산 | communication, compute-bound, launch-overhead, network-bandwidth | 3 |
| [`halo-exchange-overlap`](../ontology/techniques/halo-exchange-overlap.md) | 첫 인덱스 슬랩 분할 + shard_map 안 lax.ppermute 로 2행 헤일로 교환 | communication, memory-capacity | 2 |
| [`logical-axis-sharding-rules`](../ontology/techniques/logical-axis-sharding-rules.md) | 텐서 축에 논리 이름(batch, embed, mlp...)을 달고 우선순위 규칙으로 data/model 메시 축에 매핑 | communication, developer-time | 2 |
| [`world-axis-sharding`](../ontology/techniques/world-axis-sharding.md) | 케이스 입력 배열을 1차원 디바이스 메시에 NamedSharding 으로 분배 | low-occupancy, memory-capacity | 2 |
| [`accelerator-core-binding`](../ontology/techniques/accelerator-core-binding.md) | 장치 목록과 NPU 코어 묶음(NPU_ALL, NPU_0, NPU_01 …)을 모델(엔진)별로 지정해 여러 모델을 코어에 나눠 배치 | load-imbalance, lock-contention | 1 |
| [`annotation-driven-spmd-partitioning`](../ontology/techniques/annotation-driven-spmd-partitioning.md) | GSPMD: 소수 텐서 샤딩 주석으로 컴파일러가 모든 연산 분할 추론 | communication, developer-time | 1 |
| [`cpu-gpu-hybrid-moe-offload`](../ontology/techniques/cpu-gpu-hybrid-moe-offload.md) | MoE 에서 자주 쓰는 전문가·어텐션은 GPU, 드문 전문가는 CPU 메모리·CPU 계산으로 — 가중치를 PCIe 로 옮기지 않고 활성만 오감 | gpu-idle, memory-capacity, pcie-transfer | 1 |
| [`custom-allreduce-p2p`](../ontology/techniques/custom-allreduce-p2p.md) | NVLink P2P IPC 버퍼로 작은 메시지는 1단(one-shot), 큰 메시지는 2단(reduce-scatter+all-gather) all-reduce | communication, launch-overhead | 1 |
| [`device-auto-fallback`](../ontology/techniques/device-auto-fallback.md) | CUDA 모듈 하나로 GPU 있으면 GPU, 없거나 구형이면 OpenMP CPU | developer-time | 1 |
| [`hierarchical-allreduce`](../ontology/techniques/hierarchical-allreduce.md) | 노드 내 감산(NVLink/공유메모리) → 노드 간 all-reduce → 노드 내 브로드캐스트의 계층 all-reduce | communication, network-bandwidth | 1 |
| [`horovod-weak-scaling`](../ontology/techniques/horovod-weak-scaling.md) | Horovod 데이터 병렬, 약한 스케일링(랭크마다 콜로케이션 점 분할) | wallclock-eval-cost | 1 |
| [`lamport-flag-free-allreduce`](../ontology/techniques/lamport-flag-free-allreduce.md) | 수신 버퍼를 -0.0 으로 채워 두고 값이 -0 이 아니게 될 때까지 데이터 자체를 폴링 — 별도 플래그·배리어 없는 one-shot all-reduce, 3중 버퍼 순환 청소 | communication, latency-bound | 1 |
| [`lpt-greedy-block-assignment`](../ontology/techniques/lpt-greedy-block-assignment.md) | 블록을 비용 내림차순 정렬 후 힙으로 가장 덜 찬 랭크에 배정(LPT), 비용은 64B 정렬 메모리 또는 차원 다항식 | load-imbalance, straggler | 1 |
| [`multi-nic-slice-striping`](../ontology/techniques/multi-nic-slice-striping.md) | 큰 전송을 slice_size 조각으로 잘라 토폴로지 선호 HCA 여러 개에 분산, 장치별 버킷에 모아 QP 워터마크(max_wr*num_qp)마다 일괄 post | communication, launch-overhead, network-bandwidth | 1 |
| [`multi-plane-fat-tree`](../ontology/techniques/multi-plane-fat-tree.md) | GPU-NIC 쌍마다 독립 네트워크 평면을 둔 2층 팻트리(MPFT)로 3층 대비 저비용 확장 | network-bandwidth | 1 |
| [`multipath-packet-spraying`](../ontology/techniques/multipath-packet-spraying.md) | 한 흐름을 여러 QP(경로)로 쪼개 흩뿌려 단일 경로 혼잡을 피함 | network-bandwidth, straggler, tail-latency | 1 |
| [`per-step-fault-tolerant-quorum`](../ontology/techniques/per-step-fault-tolerant-quorum.md) | 매 스텝 쿼럼(라이트하우스 하트비트)으로 복제 그룹 구성을 바꾸고, 쿼럼 계산은 정방향과 겹쳐 비동기로 | gpu-idle, host-sync, straggler | 1 |
| [`running-stats-delta-merge`](../ontology/techniques/running-stats-delta-merge.md) | 관측 정규화 통계를 랭크 간 '지난 병합 이후 모멘트 델타' 만 all_reduce 로 합산(FP64 버퍼) | communication, numerical-drift | 1 |
| [`sequence-sharded-linear-scan-correction`](../ontology/techniques/sequence-sharded-linear-scan-correction.md) | 시퀀스를 장치에 나눠 각자 h0=0 으로 스캔, 이전 샤드 마지막 h 와 누적곱 prod(a) 로 y 를 사후 보정 | algorithmic-complexity, communication | 1 |
| [`shared-memory-offset-array`](../ontology/techniques/shared-memory-offset-array.md) | 노드 내 공유메모리 오프셋 배열 | communication, memory-capacity | 1 |
| [`single-controller-async-dataflow`](../ontology/techniques/single-controller-async-dataflow.md) | Pathways: 단일 파이썬 클라이언트가 샤딩된 비동기 dataflow(퓨처) 로 수천 가속기를 gang-schedule | host-sync, launch-overhead | 1 |
| [`slice-granularity-elastic-training`](../ontology/techniques/slice-granularity-elastic-training.md) | 슬라이스 하나가 죽으면 잡 재시작 없이 남은 슬라이스로 계속(재구성 수십 초), 복구 중 약 97% 처리량 | gpu-idle, straggler | 1 |
| [`topology-aware-channel-search`](../ontology/techniques/topology-aware-channel-search.md) | PCIe·NVLink·NIC 토폴로지 그래프를 탐색해 링·트리 경로와 채널 수를 정함 | communication, network-bandwidth | 1 |
| [`topology-aware-device-mesh`](../ontology/techniques/topology-aware-device-mesh.md) | 모델 병렬 타일(x,y,z,core)을 물리 토폴로지 인수로 잡고 같은 노드 코어부터 채움, 호스트 연속성 유지 | communication, network-bandwidth | 1 |
| [`topology-aware-rank-order`](../ontology/techniques/topology-aware-rank-order.md) | GCP 클러스터에서 물리 토폴로지(같은 블록·랙) 순서로 랭크 재배치해 이웃 랭크 통신을 가깝게 | communication, network-bandwidth | 1 |
| [`weighted-prefix-partition`](../ontology/techniques/weighted-prefix-partition.md) | 요소 가중치 누적합(Exscan)으로 균등 부하 분할 | load-imbalance | 1 |

## training-loop

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`gpu-resident-rollout`](../ontology/techniques/gpu-resident-rollout.md) | 텐서 관측이면 numpy 변환 없이 ppo_device 로 바로, 행동도 텐서로 env 에 전달 | dataloader-stall, gpu-idle, host-sync, pcie-transfer, python-overhead | 6 |
| [`ic-pool-masked-reset`](../ontology/techniques/ic-pool-masked-reset.md) | 초기조건 풀을 미리 만들어 두고 끝난 env 만 인덱스 gather 로 리셋 | host-sync, python-overhead, wallclock-eval-cost | 5 |
| [`multirate-subsampled-update`](../ontology/techniques/multirate-subsampled-update.md) | 정수 배수 하위 샘플링으로 다중 주기 이산 갱신 | python-overhead, wallclock-eval-cost | 3 |
| [`residual-adaptive-resampling`](../ontology/techniques/residual-adaptive-resampling.md) | 잔차 큰 점은 남기고 나머지는 새로 뽑는 R3 콜로케이션 재표본(개수 고정) | iteration-count, sample-efficiency | 3 |
| [`actor-learner-device-split`](../ontology/techniques/actor-learner-device-split.md) | 장치를 액터용·학습자용으로 나누고 스레드로 동시 실행(Sebulba) — 수집과 업데이트를 겹쳐 GPU 유휴 제거 | gpu-idle, host-sync, pcie-transfer | 2 |
| [`batch-seqlen-schedule`](../ontology/techniques/batch-seqlen-schedule.md) | 시퀀스 길이 워밍업 — 처음 30% 동안 길이를 선형 증가(8의 배수 유지) | compute-bound, sample-efficiency | 2 |
| [`cached-first-state-autoreset`](../ontology/techniques/cached-first-state-autoreset.md) | 자동 리셋 없는 변형(NoAutoReset)을 따로 제공해 트레이너가 리셋 풀·배치 리셋 전략을 선택 | branch-divergence, wallclock-eval-cost | 2 |
| [`loss-spike-skip-update`](../ontology/techniques/loss-spike-skip-update.md) | 최근 128스텝 손실·기울기 노름 평균+6σ 초과 시 step_factor=0 텐서를 곱해 호스트 동기 없이 갱신 생략 | host-sync, numerical-drift | 2 |
| [`auto-reset-in-worker`](../ontology/techniques/auto-reset-in-worker.md) | 종료된 환경은 다음 send 때 워커 안에서 자동 리셋 | host-sync, python-overhead | 1 |
| [`autoreset-mode-contract`](../ontology/techniques/autoreset-mode-contract.md) | 자동 리셋 시점 계약(NEXT_STEP / SAME_STEP / DISABLED) 명시 | correctness-risk | 1 |
| [`branchless-emit-mask-accumulation`](../ontology/techniques/branchless-emit-mask-accumulation.md) | MultiSteps — k 미니스텝 누적을 Python 분기 없이 emit 마스크 곱·jnp.where 로 상태 선택, 누적 버퍼 dtype 지정, 클로저 회피로 버퍼 재사용 | host-sync, memory-capacity, recompilation | 1 |
| [`causal-time-weighting`](../ontology/techniques/causal-time-weighting.md) | 앞선 시간 구간 누적 잔차로 뒷구간 가중 exp(-ε ΣL_j) (인과 학습) | iteration-count, sample-efficiency | 1 |
| [`chunked-cosim-steps`](../ontology/techniques/chunked-cosim-steps.md) | 외부 시뮬과의 왕복을 K 스텝 묶음으로 줄여 IPC 비용 분할 상환 | host-sync, serialization | 1 |
| [`decimated-rendering`](../ontology/techniques/decimated-rendering.md) | 렌더링은 물리보다 낮은 주기로만 | pcie-transfer, wallclock-eval-cost | 1 |
| [`decoupled-ppo-objective`](../ontology/techniques/decoupled-ppo-objective.md) | 행동 정책·근위 정책·현재 정책을 분리한 PPO 목적(오프폴리시 데이터용) | correctness-risk, sample-efficiency | 1 |
| [`frameskip-substeps`](../ontology/techniques/frameskip-substeps.md) | 에이전트 한 스텝 = 물리 mj_step N 회 후 mj_forward 1회(센서용), N 은 이항분포 표본(기본 결정적 10) | python-overhead, wallclock-eval-cost | 1 |
| [`generation-reuse-steps-per-generation`](../ontology/techniques/generation-reuse-steps-per-generation.md) | 생성 배치를 steps_per_generation×num_iterations 번 재사용(생성 빈도 낮추기) | gpu-idle, sample-efficiency, wallclock-eval-cost | 1 |
| [`gradient-norm-loss-balancing`](../ontology/techniques/gradient-norm-loss-balancing.md) | 조건별 손실의 파라미터 기울기 노름 비율로 손실 가중을 지수 이동 평균 갱신(NTK식) | ill-conditioning, sample-efficiency | 1 |
| [`in-process-elastic-retry`](../ontology/techniques/in-process-elastic-retry.md) | Pathways 가 슬라이스 장애를 알리면 같은 파이썬 프로세스에서 예외를 잡고 마지막 commit 체크포인트로 복구 → XLA 재컴파일 생략 | gpu-idle, recompilation | 1 |
| [`jittered-collocation-sampling`](../ontology/techniques/jittered-collocation-sampling.md) | 매 에폭 등간격·체비쇼프 점에 정규 잡음(기본 간격/4)을 더해 재표본 | sample-efficiency | 1 |
| [`loss-based-selective-backprop`](../ontology/techniques/loss-based-selective-backprop.md) | 선택적 역전파 — 정방향 손실 상위 keep(0.5) 비율 예제만 역전파, 학습 50~90% 구간에만 | compute-bound, sample-efficiency | 1 |
| [`paused-lockstep-multistep`](../ontology/techniques/paused-lockstep-multistep.md) | 시뮬을 일시정지 상태로 두고 RL 스텝마다 WorldControl multi_step N 물리스텝 진행 | correctness-risk, tail-latency | 1 |
| [`per-observable-update-interval`](../ontology/techniques/per-observable-update-interval.md) | 관측별 update_interval·delay·buffer_size 로 하위 스텝 중 필요한 시점에만 관측 계산 | wallclock-eval-cost | 1 |
| [`per-sim-error-isolation`](../ontology/techniques/per-sim-error-isolation.md) | 배치에서 한 시뮬 오류는 그 시뮬만 이전 상태 유지·상태 플래그, 나머지는 계속(오류 trap) | correctness-risk, tail-latency | 1 |
| [`policy-lag-mask`](../ontology/techniques/policy-lag-mask.md) | 오래된 정책 버전 샘플은 valids 마스크로 손실에서 제외 + V-trace 보정 | correctness-risk, sample-efficiency | 1 |
| [`prepare-feedback-split`](../ontology/techniques/prepare-feedback-split.md) | RTI — 선형화·정규화·condense 는 다음 관측 전 준비 단계, 관측 후에는 QP 우변·풀이만 | tail-latency | 1 |
| [`privileged-clean-measurements`](../ontology/techniques/privileged-clean-measurements.md) | 센서 잡음·지연은 DeviceLayer 프로세서에서, 비평가·보상은 처리 전 privileged 스냅샷 사용 | sample-efficiency | 1 |
| [`proximal-logp-version-interpolation`](../ontology/techniques/proximal-logp-version-interpolation.md) | 근위 정책 로그확률을 행동·현재 로그확률의 버전 비례 로그선형 보간으로 근사(순전파 1회 제거) | compute-bound, wallclock-eval-cost | 1 |
| [`recoverable-hot-reload-loop`](../ontology/techniques/recoverable-hot-reload-loop.md) | 오류를 삼키고 프레임을 건너뛰는 실시간 수정 루프 | developer-time | 1 |
| [`relative-loss-balancing`](../ontology/techniques/relative-loss-balancing.md) | 다항 손실 가중 자동화(ReLoBRaLo·SoftAdapt·LR annealing·증강 라그랑주·PCGrad) | ill-conditioning, iteration-count | 1 |
| [`reset-from-buffer`](../ontology/techniques/reset-from-buffer.md) | 대리 환경 리셋 초기상태를 실제 데이터 버퍼에서 무작위 추출 | sample-efficiency | 1 |
| [`restart-before-spike-skip-batches`](../ontology/techniques/restart-before-spike-skip-batches.md) | 손실 급등 시 약 100 스텝 전 체크포인트로 돌아가 200~500 배치 건너뜀(비트 결정성 전제) | correctness-risk | 1 |
| [`retrospective-best-checkpoint`](../ontology/techniques/retrospective-best-checkpoint.md) | 고정 스텝 수로 끝까지 돌리며 최고 N 개 체크포인트를 유지하고 끝난 뒤 고른다(능동적 조기 종료 불필요) | developer-time, wallclock-eval-cost | 1 |
| [`reuse-linesearch-evaluation`](../ontology/techniques/reuse-linesearch-evaluation.md) | 라인서치 마지막 평가의 (값, 기울기)를 다음 반복 상태로 그대로 사용 | wallclock-eval-cost | 1 |
| [`rl-generation-pause-weight-sync`](../ontology/techniques/rl-generation-pause-weight-sync.md) | RL 학습기용 생성 일시정지·진행 중 요청 중단/재개·가중치 갱신 RPC 제어기 | communication, gpu-idle | 1 |
| [`rollout-length-curriculum`](../ontology/techniques/rollout-length-curriculum.md) | 학습 롤아웃 길이 T 를 선형으로 늘리는 커리큘럼(T → T-max, curriculum-frac 지점에 도달) | numerical-drift, sample-efficiency | 1 |
| [`rtf-zero-unthrottled`](../ontology/techniques/rtf-zero-unthrottled.md) | 실시간 배수 0 이면 스텝 간 대기 없이 최대 속도 | wallclock-eval-cost | 1 |
| [`sim-clock-scaling`](../ontology/techniques/sim-clock-scaling.md) | ClockSpeed 로 시뮬 시계를 벽시계보다 빠르게(ScalableClock), 스텝 시계(SteppableClock)로 고정 dt 진행 | wallclock-eval-cost | 1 |
| [`skip-already-evaluated`](../ontology/techniques/skip-already-evaluated.md) | 이미 평가된 개체는 다시 평가하지 않음 | wallclock-eval-cost | 1 |
| [`skip-recompile-when-unchanged`](../ontology/techniques/skip-recompile-when-unchanged.md) | 모델이 안 바뀌면 에피소드마다 MJCF 재컴파일을 건너뜀(recompile_mjcf_every_episode=False) | wallclock-eval-cost | 1 |
| [`skip-trivial-hooks`](../ontology/techniques/skip-trivial-hooks.md) | 엔티티 훅 중 본문이 비어 있는 함수(바이트코드 비교)는 등록에서 빼 호출 오버헤드 제거 | python-overhead | 1 |
| [`snapshot-reset`](../ontology/techniques/snapshot-reset.md) | 부분 리셋을 고정 주소 bool 버퍼(torch↔warp 공유)에 마스크를 써넣고 캡처된 reset graph 재생 | host-sync, launch-overhead | 1 |
| [`sparse-teacher-logit-distillation`](../ontology/techniques/sparse-teacher-logit-distillation.md) | 증류 시 토큰당 교사 로짓 256개만 교사 확률로 샘플 | communication, memory-capacity | 1 |
| [`staggered-episode-start`](../ontology/techniques/staggered-episode-start.md) | 에피소드 시작 시각을 최대 256 스텝 엇갈려 리셋이 한꺼번에 몰리지 않게 | load-imbalance, sample-efficiency | 1 |
| [`steppable-clock-lockstep`](../ontology/techniques/steppable-clock-lockstep.md) | 실시간 클록과 외부 스텝 클록(ContinueForNBaseSteps·ContinueUntilSimTime)을 분리해 학습 측이 시간을 소유 | host-sync, wallclock-eval-cost | 1 |
| [`streaming-minibatch-rl-train`](../ontology/techniques/streaming-minibatch-rl-train.md) | 궤적이 미니배치만큼 모이면 즉시 forward_backward — 전체 배치 대기 없이 샘플링과 학습을 한 반복 안에서 겹침 | gpu-idle, tail-latency | 1 |
| [`subepisode-reference-precompute`](../ontology/techniques/subepisode-reference-precompute.md) | 기준 신호를 하위 에피소드 길이만큼 한꺼번에 생성해 두고 스텝마다 인덱스로 읽음 | python-overhead | 1 |
| [`substep-processor-pipeline`](../ontology/techniques/substep-processor-pipeline.md) | 지연·잡음·드롭아웃을 하위 스텝 주파수의 명령/측정 처리기로 배치 텐서에서 적용(도메인 랜덤화를 GPU 에서) | preprocessing-cost, python-overhead | 1 |
| [`timeout-bootstrap`](../ontology/techniques/timeout-bootstrap.md) | TimeLimit 절단 시 terminal_observation 의 가치로 보상 부트스트랩 | correctness-risk, sample-efficiency | 1 |
| [`train-inference-mismatch-is-correction`](../ontology/techniques/train-inference-mismatch-is-correction.md) | 롤아웃 엔진과 학습 엔진의 로그확률 차이를 절단·마스크 중요도 비율로 보정(TIS/MIS) | correctness-risk, numerical-drift | 1 |
| [`unchecked-fast-path-ops`](../ontology/techniques/unchecked-fast-path-ops.md) | 검사 있는 공개 API와 검사 없는 fast_* 핫패스 함수를 분리 | python-overhead | 1 |
| [`vecnormalize-stats-persist`](../ontology/techniques/vecnormalize-stats-persist.md) | VecNormalize 관측·보상 정규화 통계를 저장·재로드(평가·재개 일관성) | correctness-risk | 1 |
| [`vectorized-goal-reward-relabel`](../ontology/techniques/vectorized-goal-reward-relabel.md) | 보상 함수를 (달성 목표, 원하는 목표) 순수 함수로 외부화 — 배치 재라벨링 | python-overhead, sample-efficiency | 1 |

## data-pipeline

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`persistent-disk-result-cache`](../ontology/techniques/persistent-disk-result-cache.md) | 튜닝 결과(작업 해시→최선 스케줄 trace)를 JSON DB 에 쌓아 재컴파일 시 재사용 | developer-time, preprocessing-cost, recompilation, wallclock-eval-cost | 5 |
| [`pinned-host-staging`](../ontology/techniques/pinned-host-staging.md) | 체크포인트 가중치를 재사용 핀 메모리에 상주(제자리 unpin 지원) | dataloader-stall, gpu-idle, host-sync, pcie-transfer, preprocessing-cost | 5 |
| [`zero-copy-framework-interop`](../ontology/techniques/zero-copy-framework-interop.md) | 위임 실행 시 프레임워크 텐서 포인터를 백엔드 external 값으로 그대로 넘기고 형상만 재전파 | memory-roundtrip, pcie-transfer, preprocessing-cost, python-overhead, serialization | 5 |
| [`step-checkpoint-restart`](../ontology/techniques/step-checkpoint-restart.md) | 시뮬 상태(블록·이벤트)를 JSON+npz 체크포인트로 저장·복원 | developer-time, wallclock-eval-cost | 4 |
| [`in-memory-replica-recovery`](../ontology/techniques/in-memory-replica-recovery.md) | 새로 합류·복구하는 그룹이 디스크 체크포인트 대신 살아 있는 피어에게서 HTTP/ProcessGroup 으로 상태를 직접 받음(별도 recovery 스트림) | gpu-idle, network-bandwidth, serialization, straggler, wallclock-eval-cost | 3 |
| [`bfd-sequence-packing`](../ontology/techniques/bfd-sequence-packing.md) | 멀티팩 — 여러 시퀀스를 한 행에 이어붙이고 cu_seqlens 로 FA 에 경계 전달(FA 없으면 4D 마스크) | activation-memory, compute-bound | 2 |
| [`checkpointable-loader-state`](../ontology/techniques/checkpointable-loader-state.md) | 반복자가 get_state/set_state 를 가지며 워커 프로세스에도 상태를 전달해 결정론적 재개 | correctness-risk | 2 |
| [`content-hash-build-cache`](../ontology/techniques/content-hash-build-cache.md) | 입력 콘텐츠 해시(+타입·속성)로 빌드 키를 만들어 산출물이 완전하면 재빌드 생략 | developer-time, wallclock-eval-cost | 2 |
| [`shared-memory-index-passing`](../ontology/techniques/shared-memory-index-passing.md) | 워커와 부모가 공유 메모리 TensorDict 버퍼를 공유하고 파이프로는 명령만 | memory-roundtrip, serialization | 2 |
| [`async-retry-exponential-backoff`](../ontology/techniques/async-retry-exponential-backoff.md) | 재시도 가능한 오류만 지수 백오프로 재시도 | tail-latency | 1 |
| [`batched-paged-ingestion`](../ontology/techniques/batched-paged-ingestion.md) | 페이지 토큰 단위 배치 수집 + 배치 내 중복 제거 후 일괄 쓰기 | serialization | 1 |
| [`binary-format-io`](../ontology/techniques/binary-format-io.md) | 필드를 이진(tobytes)으로 쓰기, 압축 선택 | serialization | 1 |
| [`block-shuffle-cache-limit`](../ontology/techniques/block-shuffle-cache-limit.md) | 샤드 표본을 block_size 범위 안에서만 흩뜨리는 블록 셔플로 동시에 필요한 샤드 수(캐시 하한)를 제한 | dataloader-stall, memory-capacity, network-bandwidth | 1 |
| [`bounded-prefetch-pump`](../ontology/techniques/bounded-prefetch-pump.md) | 전용 디스패처 스레드가 세마포어(depth) 배압으로 최대 N개 샘플만 미리 적재, FIFO 로 전달, 예외는 큐로 전파 | dataloader-stall, gpu-idle, memory-capacity | 1 |
| [`changed-only-sync`](../ontology/techniques/changed-only-sync.md) | 물리 엔진이 보고한 변경 링크만 ECM 에 반영(없으면 전수 비교) | algorithmic-complexity, memory-bandwidth | 1 |
| [`checkpoint-restart-optimizer`](../ontology/techniques/checkpoint-restart-optimizer.md) | 매 배치 평가 결과 pickle 저장 → 이전 결과로 재시작 | wallclock-eval-cost | 1 |
| [`chunk-and-slab-io`](../ontology/techniques/chunk-and-slab-io.md) | 큰 텐서는 512MB 청크로 쪼개 병렬 I/O(랭크당 동시성 16), 작은 텐서는 128MB 슬랩으로 묶어 I/O 횟수 감소 | latency-bound, postprocessing-cost | 1 |
| [`chunked-resumable-archive`](../ontology/techniques/chunked-resumable-archive.md) | 대량 롤아웃 결과를 청크 단위로 압축 저장, 체크섬 매니페스트로 재개·복구 | correctness-risk, serialization | 1 |
| [`control-data-plane-split`](../ontology/techniques/control-data-plane-split.md) | 마스터는 객체 위치(복제본 기술자)만 정하고 바이트는 클라이언트끼리 등록 버퍼 간 직접 전송 — 중앙 서버가 데이터 경로에 없음 | network-bandwidth, serialization | 1 |
| [`craq-read-any-replication`](../ontology/techniques/craq-read-any-replication.md) | 체인 복제(CRAQ) — 쓰기는 머리에서 꼬리로, 읽기는 체인의 모든 복제본에 분산해 읽기 대역을 복제 수만큼 쓴다 | load-imbalance, network-bandwidth | 1 |
| [`dependency-versioned-result-cache`](../ontology/techniques/dependency-versioned-result-cache.md) | 파라미터 그룹별 단조 버전(Watched)과 선언적 의존성(@mode) + 값 해시 디스크 캐시로 무관한 변경 시 재해석 생략 | preprocessing-cost, wallclock-eval-cost | 1 |
| [`deterministic-shuffle-permutation`](../ontology/techniques/deterministic-shuffle-permutation.md) | 의사난수 순열(_prp, Feistel류)로 인덱스→샘플을 계산해 셔플 버퍼 없이 결정적·즉시 재개 가능한 랜덤 접근 | correctness-risk, memory-capacity | 1 |
| [`direct-io-gds-chunking`](../ontology/techniques/direct-io-gds-chunking.md) | GDS(GPUDirect Storage) 읽기 조각 2MB, O_DIRECT 정렬 4KB 를 2의 거듭제곱으로 조정 | dataloader-stall, pcie-transfer | 1 |
| [`eager-npz-weight-preload`](../ontology/techniques/eager-npz-weight-preload.md) | 추론 지연 제거를 위해 모듈 임포트 시 모든 대리모델 가중치(.npz)와 분포 통계를 메모리에 사전 적재 | latency-bound, serialization | 1 |
| [`elastic-deterministic-shuffle`](../ontology/techniques/elastic-deterministic-shuffle.md) | 정준 노드(canonical nodes) 기준 결정론적 전역 순서 — 실제 노드·GPU 수가 바뀌어도 같은 표본 순서·재개 | correctness-risk, dataloader-stall | 1 |
| [`expiring-token-cache`](../ontology/techniques/expiring-token-cache.md) | 만료 시각 기반 토큰 캐시(필요 시간 여유 포함) | wallclock-eval-cost | 1 |
| [`failed-run-artifact-cleanup`](../ontology/techniques/failed-run-artifact-cleanup.md) | 실패한 실행의 큰 필드 파일은 지우고 로그·수렴 기록만 보존 | memory-capacity | 1 |
| [`fast-sandbox-crun-tmpfs`](../ontology/techniques/fast-sandbox-crun-tmpfs.md) | 코드 보상 샌드박스를 crun·미리 만든 cgroup·tmpfs 오버레이로 기동 0.04s | wallclock-eval-cost | 1 |
| [`fingerprint-metrics-cache`](../ontology/techniques/fingerprint-metrics-cache.md) | 설정·경로를 정규화한 SHA-256 지문으로 벤치 지표 디스크 캐시·무효화 | wallclock-eval-cost | 1 |
| [`freshest-state-first`](../ontology/techniques/freshest-state-first.md) | 링크가 밀리면 상태 메시지는 최신 사본만 먼저 보내고 오래된 것은 버림(+mavlinkX 압축, RADIO_STATUS 흐름제어) | network-bandwidth, tail-latency | 1 |
| [`gpu-entropy-coding-compression`](../ontology/techniques/gpu-entropy-coding-compression.md) | KV 를 양자화 기호로 바꾼 뒤 (층, 채널) 별 CDF 로 GPU 산술 부호화해 저장·전송량 축소(CacheGen) | memory-capacity, network-bandwidth | 1 |
| [`gpu-segment-tree-per`](../ontology/techniques/gpu-segment-tree-per.md) | 우선순위 리플레이 합/최소 세그먼트 트리를 CUDA 로 — 질의·하한 탐색은 질의당 스레드, 갱신은 레벨별 커널 | host-sync, pcie-transfer | 1 |
| [`hash-delta-sync`](../ontology/techniques/hash-delta-sync.md) | 경로+해시 목록 비교로 추가·삭제·이동만 담은 델타 계산 | communication, serialization | 1 |
| [`hostmem-ckpt-then-hdfs-broadcast-restore`](../ontology/techniques/hostmem-ckpt-then-hdfs-broadcast-restore.md) | 체크포인트를 호스트 메모리로 수 초에 덤프 후 HDFS 로 비동기, 복구는 DP 그룹당 한 워커만 읽고 broadcast | host-sync, network-bandwidth | 1 |
| [`in-memory-restart-and-breakpoint-persist`](../ontology/techniques/in-memory-restart-and-breakpoint-persist.md) | 학습 프로세스 장애 시 에이전트가 공유 메모리 체크포인트를 긴급 영속화, 재시작 프로세스는 디스크 대신 메모리에서 적재 | straggler, wallclock-eval-cost | 1 |
| [`incremental-remote-cache`](../ontology/techniques/incremental-remote-cache.md) | RDB 저장소 래퍼가 '마지막 완료 id 이후 + 미완료 id 집합'만 증분 조회해 캐시 | lock-contention, python-overhead, serialization | 1 |
| [`lazy-columnar-query`](../ontology/techniques/lazy-columnar-query.md) | LazyFrame 로 필터·열 선택을 계획으로 쌓고 요청 시 한 번 collect | memory-capacity, python-overhead | 1 |
| [`length-bucketed-batching`](../ontology/techniques/length-bucketed-batching.md) | 배치의 몇 배 크기 버킷 안에서만 길이 정렬해 패딩 줄이기 | compute-bound, dataloader-stall | 1 |
| [`load-time-resharding`](../ontology/techniques/load-time-resharding.md) | 병렬성과 무관한 텐서 조각 메타데이터로 저장, 로드 시 새 병렬 설정에 맞춰 자동 리샤딩 | developer-time | 1 |
| [`logical-physical-batch-dispatch`](../ontology/techniques/logical-physical-batch-dispatch.md) | 호스트별 논리 입력 피드와 전역 물리 배치를 분리해(InputDispatcher) 일부 호스트만 데이터를 읽고 나머지는 패딩, 모양만 변환 | dataloader-stall, preprocessing-cost | 1 |
| [`lookahead-batch-nonblocking-h2d`](../ontology/techniques/lookahead-batch-nonblocking-h2d.md) | DataLoaderShard 가 한 배치 앞서 next() 를 부르고 현재 배치는 non_blocking 으로 GPU 에 보내 H2D 와 다음 배치 읽기를 겹침 | dataloader-stall, gpu-idle, pcie-transfer | 1 |
| [`low-discrepancy-collocation`](../ontology/techniques/low-discrepancy-collocation.md) | Hammersley·Sobol·Halton·LHS 저불일치 샘플로 콜로케이션 | sample-efficiency | 1 |
| [`lowrate-index-hires-cache`](../ontology/techniques/lowrate-index-hires-cache.md) | 10 Hz 트랙을 기본 타임라인으로 저장하고 전체 해상도는 필요할 때 비행별 일회용 캐시 DB 로 재파싱 | memory-capacity, serialization | 1 |
| [`manifest-sampling-without-replacement`](../ontology/techniques/manifest-sampling-without-replacement.md) | manifest 기반으로 샤드를 비복원 샘플링해 체크포인트 단위로 정확한 토큰 수 진행 | correctness-risk, dataloader-stall | 1 |
| [`memoize-static-data-load`](../ontology/techniques/memoize-static-data-load.md) | 정적 패키지 데이터 파싱을 메모이즈 | serialization | 1 |
| [`minibatch-fitness-full-hof`](../ontology/techniques/minibatch-fitness-full-hof.md) | 개체군 비교는 미니배치로, 명예의 전당(HoF) 순위는 전체 데이터로 | wallclock-eval-cost | 1 |
| [`multi-disk-mirror-read`](../ontology/techniques/multi-disk-mirror-read.md) | 두 번째 NVMe 사본에서 병렬 읽기 | memory-bandwidth | 1 |
| [`neat-packing-segment-ids`](../ontology/techniques/neat-packing-segment-ids.md) | 패킹 행의 attention_mask 에 샘플 번호(1,2,3..)를 넣고 cu_seqlens 로 바꿔 샘플 간 주의 차단 | compute-bound, correctness-risk | 1 |
| [`numpy-inference-no-framework`](../ontology/techniques/numpy-inference-no-framework.md) | 학습은 PyTorch, 추론은 npz 가중치 + 순수 NumPy(의존성 제거) | developer-time, python-overhead | 1 |
| [`ocdbt-aggregated-checkpoint-files`](../ontology/techniques/ocdbt-aggregated-checkpoint-files.md) | 배치 쓰기를 하나의 버전으로 묶어 작은 객체 수천 개 대신 큰 데이터 파일+B+트리 인덱스로 | network-bandwidth, serialization | 1 |
| [`offline-artifact-disk-cache`](../ontology/techniques/offline-artifact-disk-cache.md) | 대리모델 학습 데이터를 pickle 로 디스크 캐시 | wallclock-eval-cost | 1 |
| [`opportunistic-direct-io`](../ontology/techniques/opportunistic-direct-io.md) | 파일 구간 중 페이지 정렬된 가운데만 O_DIRECT 로 읽고 앞뒤 비정렬 부분은 버퍼드 I/O, 버퍼 비정렬이면 정렬 바운스 버퍼 경유 | cache-miss, memory-roundtrip | 1 |
| [`page-aware-quasi-random-order`](../ontology/techniques/page-aware-quasi-random-order.md) | 데이터 파일 페이지 몇 개만 버퍼에 두고 그 안에서 무작위 추출하는 준무작위 순서(무작위 접근 I/O 제거) | dataloader-stall, memory-capacity | 1 |
| [`persistent-shared-eval-store`](../ontology/techniques/persistent-shared-eval-store.md) | SQLite(WAL) 영속 캐시로 프로세스 간 공유·재시작 이어하기, Manager DictProxy 공유 | communication, wallclock-eval-cost | 1 |
| [`pinned-ring-async-h2d`](../ontology/techniques/pinned-ring-async-h2d.md) | 페이지 고정 호스트 슬롯 16개 링 + 슬롯별 이벤트로 배치 H2D를 진짜 비동기 DMA로 | dataloader-stall, gpu-idle, host-sync, pcie-transfer | 1 |
| [`preallocated-decimated-logging`](../ontology/techniques/preallocated-decimated-logging.md) | 시뮬레이션 전 로그 버퍼 사전 할당 및 간격 축소 기록 | memory-bandwidth, memory-capacity | 1 |
| [`rank0-dispatch-broadcast-batch`](../ontology/techniques/rank0-dispatch-broadcast-batch.md) | DataLoaderDispatcher — rank0 만 데이터셋을 읽고 num_processes 배치를 이어붙여 구조를 broadcast_object_list 로 알린 뒤 텐서를 broadcast·분할 | dataloader-stall, preprocessing-cost | 1 |
| [`rendezvous-zero-copy`](../ontology/techniques/rendezvous-zero-copy.md) | eager 임계값 위로는 RTS/RTR 핸드셰이크 후 원격 GET/PUT 제로카피, 같은 주소 공간이면 직접 포인터 복사 | memory-bandwidth, memory-roundtrip | 1 |
| [`restart-from-population-folder`](../ontology/techniques/restart-from-population-folder.md) | 평가마다 폴더·CSV 기록, 재시작 파일에서 최적 개체로 재개 | wallclock-eval-cost | 1 |
| [`resumable-append-log`](../ontology/techniques/resumable-append-log.md) | 몬테카를로 입출력을 행 단위 로그로 쓰고 완료 인덱스를 읽어 중단 지점부터 이어 실행 | wallclock-eval-cost | 1 |
| [`sharded-interleaved-input-pipeline`](../ontology/techniques/sharded-interleaved-input-pipeline.md) | 파일 샤드를 프로세스별로 나누고(interleave·병렬 map·병렬 batch, AUTOTUNE) 배치 축을 [장치수, 장치당] 으로 | dataloader-stall, gpu-idle, preprocessing-cost | 1 |
| [`sharded-sequential-io`](../ontology/techniques/sharded-sequential-io.md) | 작은 파일 다수를 큰 tar 샤드로 묶어 순차 읽기만 하게 하고 샤드를 노드·워커에 islice 로 분배 | dataloader-stall, latency-bound | 1 |
| [`shared-weights-version-poll`](../ontology/techniques/shared-weights-version-poll.md) | 공유 메모리 정책 버전 번호만 폴링해 바뀔 때만 가중치 복사 | host-sync, pcie-transfer | 1 |
| [`shm-checkpoint-async-persist`](../ontology/techniques/shm-checkpoint-async-persist.md) | GPU 상태를 피클 없이 연속 공유 메모리 버퍼로 바이트 복사하고, 별도 런처(에이전트) 프로세스가 비동기 영속화 | host-sync, postprocessing-cost, serialization | 1 |
| [`size-balanced-write-buckets`](../ontology/techniques/size-balanced-write-buckets.md) | 텐서 쓰기 항목을 크기 내림차순 탐욕(LPT)으로 쓰기 스레드·파일에 균형 분배 | load-imbalance, straggler | 1 |
| [`sliding-window-dataset`](../ontology/techniques/sliding-window-dataset.md) | 시계열을 (batch, seq, window, dim) 창으로 미리 펼치고 녹화 경계를 넘지 않게 | dataloader-stall | 1 |
| [`sqlite-wal-incremental-vacuum`](../ontology/techniques/sqlite-wal-incremental-vacuum.md) | SQLite WAL + synchronous NORMAL + 작은 청크 incremental_vacuum 백그라운드 회수 | serialization, tail-latency | 1 |
| [`streaming-shuffle-buffer`](../ontology/techniques/streaming-shuffle-buffer.md) | 샤드 순서 셔플 + 고정 크기 버퍼에서 무작위로 꺼내는 스트리밍 셔플(시작 시 initial 만 채우고 바로 출력) | dataloader-stall, memory-capacity | 1 |
| [`streaming-trace-parse`](../ontology/techniques/streaming-trace-parse.md) | 대형 JSON 트레이스를 C 백엔드 스트리밍 파서(ijson yajl2_c)와 랭크별 다중 프로세스로 읽기 | memory-capacity, serialization | 1 |
| [`usrbio-shared-ring-zero-copy-io`](../ontology/techniques/usrbio-shared-ring-zero-copy-io.md) | FUSE 경로는 메타 연산만, 데이터는 사용자-데몬 공유 메모리 Iov(IB 등록) + 공유 링 Ior 로 io_uring 처럼 일괄 제출(io_depth)하는 제로카피 비동기 I/O | dataloader-stall, lock-contention, memory-roundtrip | 1 |
| [`versioned-shared-job-cache`](../ontology/techniques/versioned-shared-job-cache.md) | 동일 요청 작업 공유 + 입력 메타데이터로 버전 매긴 제한 LRU 캐시 + 동시 실행 상한 | wallclock-eval-cost | 1 |
| [`zmq-ipc-req-rep-bridge`](../ontology/techniques/zmq-ipc-req-rep-bridge.md) | 컨테이너-파이썬 간 ZMQ REQ/REP 를 IPC 소켓으로, 지연 응답 상관 처리 | communication, serialization | 1 |

## codegen

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`codegen-from-model`](../ontology/techniques/codegen-from-model.md) | 운동방정식(쿼터니언 기구학) 기호 유도 → CSE 생성 코드 | algorithmic-complexity, correctness-risk, developer-time, instruction-throughput, memory-capacity, python-overhead, register-pressure, wallclock-eval-cost | 17 |
| [`nvrtc-runtime-cache`](../ontology/techniques/nvrtc-runtime-cache.md) | 통신 커널을 런타임 JIT(DeepJIT) 컴파일 + 디스크 캐시, 스필·로컬메모리 있는 커널 거부 옵션 | developer-time, recompilation, register-pressure | 6 |
| [`model-codegen-compiled-solver`](../ontology/techniques/model-codegen-compiled-solver.md) | acados 생성 C 솔버로 MPC 실행 | correctness-risk, instruction-throughput, python-overhead, wallclock-eval-cost | 4 |
| [`template-dsl-backends`](../ontology/techniques/template-dsl-backends.md) | 템플릿 DSL 한 소스에서 백엔드별 커널 생성 | algorithmic-complexity, developer-time, register-pressure | 4 |
| [`build-mode-optimization-flags`](../ontology/techniques/build-mode-optimization-flags.md) | 생성 C 코드를 Debug 대신 Release(Ninja+clang)로 빌드 | developer-time, instruction-throughput | 3 |
| [`cse-symbolic-codegen`](../ontology/techniques/cse-symbolic-codegen.md) | 함수 생성 시 공통 부분식 제거(cse 옵션, N log N) 후 평가·코드 생성 | algorithmic-complexity, instruction-throughput | 3 |
| [`runtime-jit-asm-kernel`](../ontology/techniques/runtime-jit-asm-kernel.md) | asmjit 로 행/열 레지스터 블록(rowRegs×colRegs) GEMM 커널과 임베딩 조회 커널을 형태·prefetch 거리·가중치 유무별로 생성 | instruction-throughput, launch-overhead, register-pressure | 3 |
| [`algorithm-schedule-separation`](../ontology/techniques/algorithm-schedule-separation.md) | 알고리즘(proc)과 스케줄 변환을 분리해 변환 함수를 차례로 적용(repeat, sched_seq) | compute-bound, correctness-risk, developer-time | 2 |
| [`generated-simd-kernel`](../ontology/techniques/generated-simd-kernel.md) | xngen 템플릿(.c.in/.S.in) 에서 MR×NR·ld64/ld128·acc2/acc4 변형을 대량 생성, 벤치로 고름 | compute-bound, developer-time, instruction-throughput | 2 |
| [`rule-based-schedule-fallback`](../ontology/techniques/rule-based-schedule-fallback.md) | 튜닝 없이 연산 유형(matmul·gemv·reduction·elementwise)별 손으로 고른 스케줄 규칙을 적용, 튜닝은 선택 | developer-time, low-occupancy, register-pressure, tensor-core-underuse, wallclock-eval-cost | 2 |
| [`ad-tape-codegen-compiled-lib`](../ontology/techniques/ad-tape-codegen-compiled-lib.md) | CppAD 테이프를 C 소스로 생성해 -Ofast 컴파일한 동적 라이브러리로 평가 | algorithmic-complexity, python-overhead | 1 |
| [`autotune-runtime-feedback`](../ontology/techniques/autotune-runtime-feedback.md) | 자동 튜닝 후보 생성기에 직전 후보의 실측 시간·레지스터·스필을 되먹임 | low-occupancy, register-pressure | 1 |
| [`compiled-hotspot-with-python-fallback`](../ontology/techniques/compiled-hotspot-with-python-fallback.md) | 핫 함수는 Cython(C++) 판과 순수 파이썬 판을 같은 이름표로 등록, 자동 선택 | python-overhead | 1 |
| [`constant-folding-functions`](../ontology/techniques/constant-folding-functions.md) | XML 함수 트리에서 상수 인자 연산을 로드 시 상수로 치환 + 값 캐시 | wallclock-eval-cost | 1 |
| [`constant-matrix-autotune`](../ontology/techniques/constant-matrix-autotune.md) | 상수 연산자 행렬을 코드에 박은 matmul 후보 실측 자동 튜닝(피드백형) | memory-bandwidth, register-pressure | 1 |
| [`cuda-device-rust-nvptx-link`](../ontology/techniques/cuda-device-rust-nvptx-link.md) | 실험적 cuda-device: no_std Rust 장치 함수를 rustc --target=nvptx64-nvidia-cuda 로 PTX→ptxas cubin, nvcc 커널 래퍼와 --device-link 로 cubin 생성(런치 파라미터는 앱이 유지) | developer-time | 1 |
| [`cython-unchecked-indexing`](../ontology/techniques/cython-unchecked-indexing.md) | Cython 경계검사·음수인덱스·0나눗셈 검사 끄기 + C++ vector | python-overhead | 1 |
| [`dag-scheduled-codelet-generator`](../ontology/techniques/dag-scheduled-codelet-generator.md) | genfft — 고정 크기 DFT 를 식 DAG 로 만들고 대수 단순화·CSE(해시 기반)·DAG 재귀 분할 스케줄링으로 레지스터 친화적 직선 코드 생성 | instruction-throughput, register-pressure | 1 |
| [`daveml-to-code`](../ontology/techniques/daveml-to-code.md) | DAVE-ML 공력 데이터·식을 파이썬 모듈로 변환(표는 ndsplines 보간) | correctness-risk, developer-time | 1 |
| [`executor-priority-dispatch`](../ontology/techniques/executor-priority-dispatch.md) | trace 의 각 연산을 실행기 목록 우선순위대로 청구(전용 커널 실행기 먼저, 남은 것은 융합 실행기, 마지막은 항상 실행기) | developer-time, memory-roundtrip | 1 |
| [`expression-dag-to-flat-tape`](../ontology/techniques/expression-dag-to-flat-tape.md) | 식 DAG(아레나, u32 id, 자식<부모 불변식)를 고정 크기 명령 테이프 + 단일 스크래치 버퍼 + 상수 풀로 낮춰 인터프리트 | memory-bandwidth, python-overhead | 1 |
| [`fusion-superoptimizer-search`](../ontology/techniques/fusion-superoptimizer-search.md) | 커널·블록·스레드 3단계 그래프(μGraph)를 열거해 수학적으로 동등한 융합 커널을 탐색, 확률적 등가 검사로 검증 | developer-time, memory-roundtrip | 1 |
| [`generator-safety-checks`](../ontology/techniques/generator-safety-checks.md) | 정적 sparse LU 펼침 + 잔차 검사, 생성 코드 해시 변경 시 최엄격 검사 복귀 | correctness-risk | 1 |
| [`graph-to-c-static-workspace`](../ontology/techniques/graph-to-c-static-workspace.md) | 그래프에서 C 생성 — arg/res/work 구조체 사전 할당, malloc 없음 | memory-capacity, python-overhead | 1 |
| [`native-c-abi-kernels-numpy-reference`](../ontology/techniques/native-c-abi-kernels-numpy-reference.md) | NumPy 구현을 정의로, C 커널을 가속기로 — 버전 붙은 C ABI·ctypes 로딩·컴파일러 없으면 참조로 후퇴 | python-overhead | 1 |
| [`selective-op-build`](../ontology/techniques/selective-op-build.md) | 모델에서 뽑은 연산자 목록으로 필요한 커널만 등록·링크(바이너리 축소) | developer-time, memory-capacity | 1 |
| [`shape-range-kernel-dispatch`](../ontology/techniques/shape-range-kernel-dispatch.md) | 대칭 변수(배치) 범위별로 다른 스케줄(배치 2·4 GEMV, 그 이상 Matmul)을 생성해 커널 안 스레드 불변 If 로 분기 | low-occupancy, tensor-core-underuse | 1 |
| [`symbolic-prior-model-casadi`](../ontology/techniques/symbolic-prior-model-casadi.md) | CasADi 기호 모델에서 연속·이산 동역학, 야코비안, 비용 헤시안을 함수로 생성 | developer-time, wallclock-eval-cost | 1 |
| [`template-source-codegen-exec`](../ontology/techniques/template-source-codegen-exec.md) | 인덱스 템플릿 제약을 한 번 파이썬 소스(for 루프 + linear_indices.append)로 생성·exec 해 모든 인덱스에 재사용 | algorithmic-complexity, python-overhead | 1 |

## linear-algebra

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`factor-apply-split`](../ontology/techniques/factor-apply-split.md) | 헤시안 분해 캐시(블록 희소 슈퍼노달)를 순전파·기울기에서 공유 | algorithmic-complexity, compute-bound, wallclock-eval-cost | 10 |
| [`randomized-svd-subspace-iteration`](../ontology/techniques/randomized-svd-subspace-iteration.md) | 오버샘플링 + 거듭제곱 반복 q회의 병렬 무작위 SVD로 r개 모드만 계산 | algorithmic-complexity, memory-capacity | 5 |
| [`riccati-structure`](../ontology/techniques/riccati-structure.md) | 일반화 Riccati 역방향 재귀로 OCP KKT 계 풀이(등식 제약은 단계별 LU 랭크 분해로 다음 단계에 전달) | algorithmic-complexity, ill-conditioning | 5 |
| [`jacobian-reuse-heuristic`](../ontology/techniques/jacobian-reuse-heuristic.md) | 수정 뉴턴(JacobianReuse)으로 잔차 감소율·수명·크기 임계값에 따라 야코비안과 LU 분해를 적응 재사용 | algorithmic-complexity, iteration-count, wallclock-eval-cost | 4 |
| [`matrix-free-newton-krylov`](../ontology/techniques/matrix-free-newton-krylov.md) | 어셈블러 행렬-벡터 곱으로 행렬 없는 연산자 | algorithmic-complexity, memory-capacity | 3 |
| [`partial-condensing`](../ontology/techniques/partial-condensing.md) | 지평선 N 을 N2 블록으로 묶어 블록 크기와 단계 수 균형 | algorithmic-complexity | 2 |
| [`small-block-elementwise`](../ontology/techniques/small-block-elementwise.md) | 블록 크기 ≤8 이면 배치 GEMM 대신 브로드캐스트 원소곱+합(XLA 융합) | launch-overhead, memory-bandwidth, tensor-core-underuse | 2 |
| [`sparsity-pattern-from-mesh`](../ontology/techniques/sparsity-pattern-from-mesh.md) | 메시 이웃 관계로 Jacobian 희소 패턴을 직접 만들어 jac_prototype 으로 전달 | algorithmic-complexity, memory-capacity | 2 |
| [`triplet-then-sparse`](../ontology/techniques/triplet-then-sparse.md) | 요소 루프에서 COO 삼중항 배열을 최대 크기로 사전할당 후 sparse() 한 번 | algorithmic-complexity, memory-bandwidth, memory-roundtrip, python-overhead | 2 |
| [`warm-started-eigenbasis-power-iteration`](../ontology/techniques/warm-started-eigenbasis-power-iteration.md) | 이전 고유벡터로 QR 알고리즘 웜스타트, 비대각 노름 기준 이미 충분하면 건너뜀 | algorithmic-complexity, compute-bound | 2 |
| [`approximate-jacobian-preconditioner`](../ontology/techniques/approximate-jacobian-preconditioner.md) | 근사(저차) 야코비안 dRdWTPC 로 ASM+ILU(k) 전처리, GMRES | ill-conditioning, iteration-count, memory-capacity | 1 |
| [`approximate-minimum-degree-ordering`](../ontology/techniques/approximate-minimum-degree-ordering.md) | 블록 그래프에 블록 크기 가중 근사 최소 차수(AMD) 소거 순서, 몫 그래프로 fill 을 명시적으로 만들지 않음 | algorithmic-complexity, memory-capacity | 1 |
| [`batched-block-diagonal-solve`](../ontology/techniques/batched-block-diagonal-solve.md) | 독립 소형 계 다수를 블록대각 CSR 로 모아 cuSOLVER 배치 QR(기호 분석 1회 재사용) | launch-overhead, low-occupancy | 1 |
| [`batched-input-gemm-recurrence`](../ontology/techniques/batched-input-gemm-recurrence.md) | 선형 재귀 x[k+1]=A x[k]+B u[k] 에서 B·u 전체를 GEMM 한 번으로 먼저 계산 | launch-overhead, memory-roundtrip | 1 |
| [`block-tridiag-iterative-refinement`](../ontology/techniques/block-tridiag-iterative-refinement.md) | condensed 블록 삼중대각 해에 잔차 기반 반복 정제 | ill-conditioning, numerical-drift | 1 |
| [`colored-iterative-ilu-level-trsv`](../ontology/techniques/colored-iterative-ilu-level-trsv.md) | ILU 분해는 의존 그래프 색칠 + 여러 번 스윕(반복 수렴), 삼각 풀이는 레벨 스케줄(1회 정확)로 GPU 병렬화 | algorithmic-complexity, launch-overhead | 1 |
| [`dense-lu-cusolver`](../ontology/techniques/dense-lu-cusolver.md) | 조밀 영향행렬 LU 를 cuSOLVER getrf/getrs 로(작업버퍼 1회 할당) | algorithmic-complexity | 1 |
| [`fill-reducing-reordering`](../ontology/techniques/fill-reducing-reordering.md) | 분해 전 AMD/ND/RCM 재번호로 fill-in·대역폭 축소 | algorithmic-complexity, memory-capacity | 1 |
| [`geometric-multigrid-preconditioner`](../ontology/techniques/geometric-multigrid-preconditioner.md) | 옥트리 기하 멀티그리드(Chebyshev-블록 Jacobi 평활) PCG | algorithmic-complexity, iteration-count | 1 |
| [`gp-predictive-precompute`](../ontology/techniques/gp-predictive-precompute.md) | GP 예측에 필요한 분해(Cholesky 등)를 학습 직후 한 번 precompute 하고 jit 으로 고정, 획득함수 평가 수만 번에 재사용 | algorithmic-complexity, recompilation | 1 |
| [`hessenberg-shifted-solve`](../ontology/techniques/hessenberg-shifted-solve.md) | A 를 Hessenberg 로 한 번 분해, 주파수마다 (A-wI)\B 를 Givens 로 O(n²) 풀이 | algorithmic-complexity | 1 |
| [`incremental-cholesky-update`](../ontology/techniques/incremental-cholesky-update.md) | 피벗 하나씩 추가하며 L 과 L^-1 을 블록 rank-1 갱신(실패 시 전체 재계산) | algorithmic-complexity | 1 |
| [`jacobi-preconditioner`](../ontology/techniques/jacobi-preconditioner.md) | 대각 역수(0 은 1 로) Jacobi 전처리 — 조립 경로는 diags, 행렬 없는 경로는 원소곱 | ill-conditioning, iteration-count | 1 |
| [`lazy-eigendecomposition`](../ontology/techniques/lazy-eigendecomposition.md) | O(n^3) 고유분해를 몇 세대에 한 번만 | algorithmic-complexity | 1 |
| [`lu-symbolic-reuse`](../ontology/techniques/lu-symbolic-reuse.md) | 희소 LU의 기호 분석을 재사용(lu! reuse_symbolic=true), 구조가 바뀌면 처음부터 재분해 | algorithmic-complexity | 1 |
| [`matrix-free-amg-transfer`](../ontology/techniques/matrix-free-amg-transfer.md) | AMG V-cycle 에서 전이 연산자 P/R 을 만들지 않고 응집별 축소/방송(1/sqrt(w)), 거친 A 만 Int32 CSR 로 | memory-bandwidth, memory-capacity | 1 |
| [`matrix-free-preconditioned-gmres`](../ontology/techniques/matrix-free-preconditioned-gmres.md) | 영향행렬을 만들지 않고 상호작용 목록으로 곱 계산 + 블록(MATCON)/Jacobi 전처리 GMRES, 느슨한 잔차 감소(0.1) | iteration-count, memory-capacity | 1 |
| [`multi-rhs-single-factorization`](../ontology/techniques/multi-rhs-single-factorization.md) | 호장법의 두 우변을 한 번의 백슬래시로 같이 풀기 | algorithmic-complexity | 1 |
| [`nested-order-qr-reuse`](../ontology/techniques/nested-order-qr-reuse.md) | 관측행렬을 QR 한 번 분해, 모든 차수 n 은 R[:n,:n] 앞블록으로 풀기 | algorithmic-complexity | 1 |
| [`offline-operator-precompute`](../ontology/techniques/offline-operator-precompute.md) | 분해(QR/LU)와 평가 행렬을 초기화 때 미리 계산, 매 스텝은 적용만 | wallclock-eval-cost | 1 |
| [`parallel-cyclic-reduction`](../ontology/techniques/parallel-cyclic-reduction.md) | 라인 암시적 블록 3중대각 전처리를 Thomas 대신 순환 축소로 | algorithmic-complexity, low-occupancy | 1 |
| [`partial-eigensolve-subset`](../ontology/techniques/partial-eigensolve-subset.md) | 필요한 모드만 부분 고유해(subset_by_index/value) | algorithmic-complexity | 1 |
| [`prior-regularized-reconstruction`](../ontology/techniques/prior-regularized-reconstruction.md) | 특이값 사전분포 + 잡음으로 정칙화한 복원 | ill-conditioning | 1 |
| [`r-only-qr-compression`](../ontology/techniques/r-only-qr-compression.md) | 긴 데이터 Hankel 을 R 인자만 계산(mode="r")해 압축 | algorithmic-complexity, memory-capacity | 1 |
| [`randomized-svd-auto-switch`](../ontology/techniques/randomized-svd-auto-switch.md) | 복잡도 추정으로 무작위 SVD 를 자동 선택 | algorithmic-complexity | 1 |
| [`register-tiled-cholesky`](../ontology/techniques/register-tiled-cholesky.md) | 레인 16/32개 레지스터 타일로 블록 left-looking Cholesky, 공유메모리에 하삼각만 압축 저장 | latency-bound, memory-capacity, register-pressure | 1 |
| [`schur-complement-parallel-solve`](../ontology/techniques/schur-complement-parallel-solve.md) | 프로세서 내부 자유도를 지우고 경계 Schur 보수만 전역으로 푸는 병렬 직접 풀이·다중격자 | algorithmic-complexity, communication | 1 |
| [`single-block-lp-solver-in-smem`](../ontology/techniques/single-block-lp-solver-in-smem.md) | 작은 LP(제약 NC, 변수 NV가 컴파일 상수)를 스레드블록 하나의 공유메모리에 올려 아핀 스케일링 내부점법 고정 5회 + cuSolverDx posv·cuBLASDx GEMM 으로 푼다 | host-sync, latency-bound, launch-overhead | 1 |
| [`symbolic-numeric-split`](../ontology/techniques/symbolic-numeric-split.md) | 희소 곱·분해의 기호 단계(패턴) 1회, 수치 단계만 반복 | algorithmic-complexity, memory-roundtrip | 1 |
| [`time-parallel-condensing`](../ontology/techniques/time-parallel-condensing.md) | 시간 구간별 병렬 condensing 후 블록 삼중대각 시스템 LDL | algorithmic-complexity, load-imbalance | 1 |

## differentiation

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`jacobian-coloring`](../ontology/techniques/jacobian-coloring.md) | 희소성 추적(SparseConnectivityTracer) + 그래프 색칠로 야코비안·헤시안을 적은 방향 미분 수로 계산 | algorithmic-complexity, memory-capacity, wallclock-eval-cost | 10 |
| [`complex-step-derivative`](../ontology/techniques/complex-step-derivative.md) | 스칼라 입력만 복소스텝 편미분, 나머지는 해석적 | developer-time, numerical-drift | 3 |
| [`dual-backend-dispatch`](../ontology/techniques/dual-backend-dispatch.md) | 스캔 구현 선택: Pallas / associative / 선형 네이티브 | algorithmic-complexity, developer-time, python-overhead | 2 |
| [`forward-mode-dual-ad`](../ontology/techniques/forward-mode-dual-ad.md) | 헤더 전용 전진 모드 이중수 자동미분 | developer-time | 2 |
| [`implicit-function-ad`](../ontology/techniques/implicit-function-ad.md) | 안쪽 풀이를 미분 가능한 연산자(Callback)로 감싸 해 위치에서 야코비안·헤시안 제공 | memory-capacity, wallclock-eval-cost | 2 |
| [`symbolic-jacobian-codegen`](../ontology/techniques/symbolic-jacobian-codegen.md) | 심볼릭 해석 야코비안 + 희소 패턴을 코드로 생성(tearing 그래프에서 패턴 직접) | algorithmic-complexity, correctness-risk, wallclock-eval-cost | 2 |
| [`type-generic-ad-friendly-rhs`](../ontology/techniques/type-generic-ad-friendly-rhs.md) | 적분기 스크래치와 모델 실행기를 스칼라 타입 T로 제네릭화해 ForwardDiff.Dual로 정확 야코비안·선형화 계산 | developer-time, numerical-drift, wallclock-eval-cost | 2 |
| [`ad-constraint-jacobians`](../ontology/techniques/ad-constraint-jacobians.md) | 다물체 구속조건 야코비안을 JAX jacfwd/jacrev 로 자동 생성 | correctness-risk, developer-time | 1 |
| [`ad-response-sensitivity`](../ontology/techniques/ad-response-sensitivity.md) | 응답 전체를 JAX AD 로 미분, 유한차분과 대조 검증 | wallclock-eval-cost | 1 |
| [`analytic-jacobian-for-stiff-solver`](../ontology/techniques/analytic-jacobian-for-stiff-solver.md) | 모터·부하가 해석적 야코비안을 제공하면 자동으로 암시적(LSODA/Radau/BDF) 솔버에 전달 | ill-conditioning, iteration-count | 1 |
| [`analytical-rbd-derivatives`](../ontology/techniques/analytical-rbd-derivatives.md) | 동역학 알고리즘의 해석적 미분(RNEA/ABA/접촉 동역학 미분, 2차 미분) | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`autodiff-objective-gradient`](../ontology/techniques/autodiff-objective-gradient.md) | 추정기 분산을 torch autograd 로 미분해 SLSQP 에 jac 제공 | iteration-count | 1 |
| [`bitvector-sparsity-propagation`](../ontology/techniques/bitvector-sparsity-propagation.md) | 64비트 정수 하나에 방향 64개를 실어 의존성(희소성) 전파, 큰 문제는 거친 블록부터 세분 | algorithmic-complexity | 1 |
| [`branch-free-ad-environment`](../ontology/techniques/branch-free-ad-environment.md) | 스칼라 템플릿 기반 분기 없는(branch-free) 대기·중력·좌표 변환 모델로 AD·EKF 테이프 재녹화 최소화 | branch-divergence, recompilation | 1 |
| [`cached-sparse-total-jacobian`](../ontology/techniques/cached-sparse-total-jacobian.md) | 점 집합별 희소 Jacobian(JT)을 캐시하고 설계변수 바뀔 때만 무효화, 여러 목적의 역전파를 행렬곱 한 번에 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`const-jacobian-entry-folding`](../ontology/techniques/const-jacobian-entry-folding.md) | (t, y, ẏ, 입력)과 무관함이 증명된 야코비안 원소는 컴파일 때 상수로 접어 매 평가에서 제외 | algorithmic-complexity | 1 |
| [`constant-linear-jacobian-declare`](../ontology/techniques/constant-linear-jacobian-declare.md) | 출력이 입력에 선형인 컴포넌트는 야코비안 (XᵀX)⁻¹Xᵀ 를 setup 때 상수 val 로 한 번 선언, compute_partials 생략 | wallclock-eval-cost | 1 |
| [`derivative-skip-interpolation`](../ontology/techniques/derivative-skip-interpolation.md) | 유한차분 동역학 미분을 skip 간격 시점에서만 계산(병렬)하고 사이는 선형 보간 | wallclock-eval-cost | 1 |
| [`differentiable-energy-to-force`](../ontology/techniques/differentiable-energy-to-force.md) | 에너지 함수만 쓰고 힘은 jax.grad 로 자동 생성 | correctness-risk, developer-time | 1 |
| [`dual-backend-autograd`](../ontology/techniques/dual-backend-autograd.md) | NumPy/PyTorch 이중 백엔드(Backend 프로토콜)로 같은 코드에 autograd 보존 | developer-time | 1 |
| [`dual-shadow-linearize`](../ontology/techniques/dual-shadow-linearize.md) | ForwardDiff 이중수 원소 타입 그림자 객체를 캐시해 야코비안(선형화) | developer-time | 1 |
| [`fd-linearization-state-space`](../ontology/techniques/fd-linearization-state-space.md) | 트림점에서 전진 차분(epsilon 0.01) 야코비안으로 선형 A/B/C/D 행렬 생성 | developer-time | 1 |
| [`forward-mode-jacobian-few-params`](../ontology/techniques/forward-mode-jacobian-few-params.md) | 파라미터 수가 적고 출력이 많은 잔차는 jacfwd(순방향)로 정확한 Jacobian | numerical-drift, wallclock-eval-cost | 1 |
| [`forward-reverse-mode-selection`](../ontology/techniques/forward-reverse-mode-selection.md) | 좁은 행은 순방향 접선, 넓은 야코비안 행은 역방향(adjoint, SSA 테이프)으로 조립 | algorithmic-complexity | 1 |
| [`fused-energy-gradient-single-pass`](../ontology/techniques/fused-energy-gradient-single-pass.md) | 제곱거리로 에너지와 기울기를 한 번에(sqrt 제거) | algorithmic-complexity, memory-roundtrip | 1 |
| [`gauss-newton-forward-exact-adjoint`](../ontology/techniques/gauss-newton-forward-exact-adjoint.md) | 전방 뉴턴은 Gauss-Newton 접선, 수반(adjoint)은 정확 접선 | algorithmic-complexity | 1 |
| [`gpu-kernel-ad-enzyme`](../ontology/techniques/gpu-kernel-ad-enzyme.md) | GPU 커널 자체를 Enzyme autodiff_deferred 로 역방향 미분(커널 단위 AD) | developer-time, memory-capacity | 1 |
| [`graph-adjoint-linear-solve`](../ontology/techniques/graph-adjoint-linear-solve.md) | 전역 K U = F를 그래프의 solve_linear 노드로 두고 역모드(adjoint)로 설계변수 기울기 | algorithmic-complexity | 1 |
| [`hvp-forward-cache`](../ontology/techniques/hvp-forward-cache.md) | make_hvp — 같은 점에서 여러 헤시안-벡터곱을 순방향 추적 1회로 재사용 | wallclock-eval-cost | 1 |
| [`implicit-adjoint-component`](../ontology/techniques/implicit-adjoint-component.md) | 선형계를 암시적 컴포넌트로 두고 adjoint 로 미분 | algorithmic-complexity, memory-capacity | 1 |
| [`implicit-diff-reuse-factorization`](../ontology/techniques/implicit-diff-reuse-factorization.md) | AutoDiff 입력은 double 로 풀고 음함수 정리로 기울기 — 헤시안 분해 재사용 | algorithmic-complexity, compute-bound | 1 |
| [`implicit-fixed-point-vjp`](../ontology/techniques/implicit-fixed-point-vjp.md) | 고정점 반복을 원시연산으로 등록, 역방향은 adjoint 고정점 반복(전개 저장 없음) | activation-memory, iteration-count | 1 |
| [`jacobian-free-adjoint-vjp`](../ontology/techniques/jacobian-free-adjoint-vjp.md) | 역방향 AD 테이프로 [dR/dW]^T·v 를 행렬 없이 계산(MatShell) | algorithmic-complexity, memory-capacity | 1 |
| [`jax-jvp-vjp-in-mdo-component`](../ontology/techniques/jax-jvp-vjp-in-mdo-component.md) | OpenMDAO 컴포넌트의 행렬 없는 편미분을 JAX jvp/vjp로 제공(compute_jacvec_product) | algorithmic-complexity, developer-time | 1 |
| [`lazy-cached-jacobian`](../ontology/techniques/lazy-cached-jacobian.md) | 필요한 J[i,j] 만 계산하고 (출력,입력) 쌍별로 재사용 | memory-capacity, wallclock-eval-cost | 1 |
| [`local-ad-sparse-assembly`](../ontology/techniques/local-ad-sparse-assembly.md) | 노드·엣지 국소 물리 함수를 순방향 AD(작은 Dual)로 미분해 전역 희소 Jacobian에 덧셈 조립 | algorithmic-complexity, developer-time | 1 |
| [`odeint-adjoint-augmented`](../ontology/techniques/odeint-adjoint-augmented.md) | odeint 를 원시연산으로, 기울기는 [y, vjp_y, vjp_t, vjp_args] 확장 상태를 역방향 적분 | activation-memory | 1 |
| [`parallel-fd-gradient`](../ontology/techniques/parallel-fd-gradient.md) | 유한차분·복소스텝 기울기를 설계변수 라운드로빈으로 MPI 분할 | wallclock-eval-cost | 1 |
| [`parametric-ad-tape-reuse`](../ontology/techniques/parametric-ad-tape-reuse.md) | CppAD 동적 파라미터(new_dynamic)로 암시적 RK 스테이지 AD 테이프를 스텝 간 캐시하고 분기 변화 시 자동 재녹화 | recompilation, wallclock-eval-cost | 1 |
| [`record-replay-adjoint`](../ontology/techniques/record-replay-adjoint.md) | 적응 스텝 dt 기록 후 고정 길이 scan 재생으로 역전파 | algorithmic-complexity, memory-capacity | 1 |
| [`relevance-pruning`](../ontology/techniques/relevance-pruning.md) | 현재 미분 시드(설계변수→응답)와 무관한 시스템·변수를 그래프 도달성으로 판정해 선형 풀이에서 생략, 결과 캐시 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`shared-kernels-capture-and-ad`](../ontology/techniques/shared-kernels-capture-and-ad.md) | 같은 Warp 커널을 CUDA Graph 경로와 역방향 AD(BPTT) 경로가 공용, 버퍼는 인자로 | developer-time | 1 |
| [`single-sweep-vector-forward-jacobian`](../ontology/techniques/single-sweep-vector-forward-jacobian.md) | CppAD 다중 방향 단일 스윕 Forward(1, n, I)로 n번 반복 대신 1회 테이프 순회로 밀집 야코비안 계산 | memory-bandwidth, wallclock-eval-cost | 1 |
| [`smooth-log-concentration-gating`](../ontology/techniques/smooth-log-concentration-gating.md) | 미량 화학종 하드 절단을 오버플로 없는 시그모이드 게이트와 해석적 로그 극한 미분으로 대체해 미분 가능한 평형 해석 지원 | correctness-risk, ill-conditioning | 1 |
| [`sobolev-jvp-loss`](../ontology/techniques/sobolev-jvp-loss.md) | 출력 민감도(도함수) 데이터를 무작위 방향 JVP 로 맞추는 Sobolev 손실 | sample-efficiency | 1 |
| [`solution-sensitivity-reuse`](../ontology/techniques/solution-sensitivity-reuse.md) | 수렴한 Jacobian을 재사용해 dN/dT, dN/dp 해석 감도를 추가 비용 없이 계산 | wallclock-eval-cost | 1 |
| [`sparse-ad-mode-selection`](../ontology/techniques/sparse-ad-mode-selection.md) | 희소 자동미분 + 전진/역방향 자동 선택 | algorithmic-complexity | 1 |
| [`sweeping-gradient-adjoint`](../ontology/techniques/sweeping-gradient-adjoint.md) | 이벤트 있는 ODE 의 스위핑 기울기법(역방향 adjoint 를 순방향 해 보간으로) | memory-capacity, wallclock-eval-cost | 1 |
| [`tangent-sensitivity-defect-correction`](../ontology/techniques/tangent-sensitivity-defect-correction.md) | 수렴해의 파라미터 미분을 접선 모드로 — 파라미터당 선형 풀이 1회, 솔버 자신의 Newton 선형화를 근사역으로 쓰는 결함 보정 | algorithmic-complexity, ill-conditioning | 1 |
| [`zero-coordinate-shift-ad`](../ontology/techniques/zero-coordinate-shift-ad.md) | ZCS — 좌표마다 미분하지 않고 스칼라 이동 z 하나에 대해 미분해 DeepONet 도함수 비용 절감 | activation-memory, wallclock-eval-cost | 1 |

## model-reduction

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`neural-surrogate-solver-replacement`](../ontology/techniques/neural-surrogate-solver-replacement.md) | 반복 풀이(XFoil 점성-비점성 결합)를 작은 MLP 로 대체, 결과 보장·C∞ 연속 | iteration-count, tail-latency, wallclock-eval-cost | 3 |
| [`dyna-sparse-surrogate-env`](../ontology/techniques/dyna-sparse-surrogate-env.md) | 실제 환경 데이터로 SINDy 동역학·보상 모델을 주기적으로 재적합하고 정책은 대리 환경에서 학습(Dyna) | sample-efficiency, wallclock-eval-cost | 2 |
| [`active-subspace-reduction`](../ontology/techniques/active-subspace-reduction.md) | 기울기 공분산 고유분해로 능동 부분공간을 찾아 입력 차원 축소 | algorithmic-complexity, sample-efficiency | 1 |
| [`analytical-first-denoise-step`](../ontology/techniques/analytical-first-denoise-step.md) | 가장 시끄러운 첫 스텝은 망 평가 없이 스케줄러 공식으로(eps≈x_T) | algorithmic-complexity | 1 |
| [`differentiable-predictive-control`](../ontology/techniques/differentiable-predictive-control.md) | 제약 MPC 를 정책망 + 미분가능 모델 롤아웃 + 벌점 손실로 오프라인 학습(DPC) | tail-latency, wallclock-eval-cost | 1 |
| [`dmd-linear-surrogate`](../ontology/techniques/dmd-linear-surrogate.md) | 시뮬 데이터에서 DMD 행렬(x' ≈ A[x;u]) 을 의사역행렬로 적합해 선형 대리모델로 대체 | wallclock-eval-cost | 1 |
| [`empirical-interpolation-restricted-op`](../ontology/techniques/empirical-interpolation-restricted-op.md) | EI-Greedy/DEIM 보간점에서만 비선형 연산자를 제한 평가 | algorithmic-complexity | 1 |
| [`encode-once-decode-many`](../ontology/techniques/encode-once-decode-many.md) | 템플릿 이미지를 한 번 인코딩해 물체 모델을 만들고 이후 질의마다 디코더만 실행 | wallclock-eval-cost | 1 |
| [`energy-truncation-rank`](../ontology/techniques/energy-truncation-rank.md) | 특이값 잔차 비율(r<1)이나 고정 개수(r≥1)로 절단 랭크 자동 결정 | memory-capacity | 1 |
| [`fine-grained-shared-experts`](../ontology/techniques/fine-grained-shared-experts.md) | 전문가를 잘게 쪼개 활성 조합 수를 늘리고, 공통 지식은 항상 켜지는 공유 전문가로 분리 | compute-bound | 1 |
| [`finite-state-inflow-rom`](../ontology/techniques/finite-state-inflow-rom.md) | 유한상태 동적 유입(Huang–Peters)으로 후류 계산을 소수 상태 ODE 로 대체 | algorithmic-complexity | 1 |
| [`first-block-residual-cache`](../ontology/techniques/first-block-residual-cache.md) | 반복 스텝 사이 첫 블록 출력 잔차의 상대 변화가 임계값 미만이면 나머지 블록 계산을 건너뛰고 캐시한 잔차를 더함 | compute-bound, wallclock-eval-cost | 1 |
| [`first-order-actuator-filter`](../ontology/techniques/first-order-actuator-filter.md) | 액추에이터를 0.9·이전 + 0.1·명령 1차 필터로 단순화 | wallclock-eval-cost | 1 |
| [`hashed-ngram-embedding-lookup`](../ontology/techniques/hashed-ngram-embedding-lookup.md) | n-gram 토큰을 층별 곱수와 XOR 로 섞어 헤드마다 다른 소수로 mod 한 해시 주소로 임베딩 조회 — 계산 대신 O(1) 메모리 룩업 | compute-bound | 1 |
| [`hierarchical-approximate-pod`](../ontology/techniques/hierarchical-approximate-pod.md) | HAPOD - 트리 구조로 스냅샷을 나눠 POD 를 병렬·점진 압축 | algorithmic-complexity, memory-capacity | 1 |
| [`hypersolver-residual-correction`](../ontology/techniques/hypersolver-residual-correction.md) | 큰 스텝 수치 적분기의 국소 오차를 h^(p+1)로 정규화해 작은 신경망이 학습·보정(hypersolver) | iteration-count, wallclock-eval-cost | 1 |
| [`inference-step-count-reduction`](../ontology/techniques/inference-step-count-reduction.md) | 학습 100 스텝, 추론은 num_inference_steps/timesteps 로 줄이거나 다른 스케줄러(DPM-Solver 등)로 교체 | algorithmic-complexity | 1 |
| [`intrinsic-modal-nonlinear-rom`](../ontology/techniques/intrinsic-modal-nonlinear-rom.md) | 선형 FE(K,M) 모드로 투영한 고유(속도·변형률) 좌표 비선형 ODE — 2차 결합 텐서 사전계산 | algorithmic-complexity | 1 |
| [`kpls-reduced-kriging`](../ontology/techniques/kpls-reduced-kriging.md) | KPLS(부분최소제곱)로 크리깅 하이퍼파라미터 차원 축소 | algorithmic-complexity | 1 |
| [`krylov-moment-matching-rom`](../ontology/techniques/krylov-moment-matching-rom.md) | Arnoldi(일방·쌍대·유리·MIMO)로 보간점 모멘트 매칭 ROM, 불안정 시 r-1 재시작 | algorithmic-complexity | 1 |
| [`latent-space-generative-design`](../ontology/techniques/latent-space-generative-design.md) | 형상을 저차원 잠재(오토디코더)로 압축한 뒤 그 공간에서 확산 샘플링 — 설계공간 탐색 비용 축소 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`learned-pressure-operator`](../ontology/techniques/learned-pressure-operator.md) | 압력 포아송 풀이를 신경 연산자로 대체(실행 중 솔버 교체 가능) | iteration-count, wallclock-eval-cost | 1 |
| [`learned-table-surrogate-mlp`](../ontology/techniques/learned-table-surrogate-mlp.md) | 공력 계수 룩업 테이블(약 44개)을 작은 ReLU MLP 로 근사해 배치 GEMM 으로 평가 | branch-divergence, uncoalesced-access | 1 |
| [`low-rank-squared-smith-balancing`](../ontology/techniques/low-rank-squared-smith-balancing.md) | 저랭크 제곱 Smith 반복 + SVD 절단으로 그라미안 계산, 균형 절단 ROM | algorithmic-complexity, memory-capacity | 1 |
| [`modal-substructure-reduction`](../ontology/techniques/modal-substructure-reduction.md) | Guyan·Craig-Bampton·모드 절단으로 자유도 축소 | algorithmic-complexity, memory-capacity | 1 |
| [`neural-surrogate-batch-eval`](../ontology/techniques/neural-surrogate-batch-eval.md) | NeuralFoil 대리모델에 (alpha, Re, n_crit, xtr) 배열을 브로드캐스트 평탄화해 일괄 호출하고 UIUC .dat 파싱을 lru_cache로 메모이제이션 | preprocessing-cost, wallclock-eval-cost | 1 |
| [`offline-grid-surrogate`](../ontology/techniques/offline-grid-surrogate.md) | 비싼 해석을 격자에서 미리 돌려 보간 대리모델로 대체 | wallclock-eval-cost | 1 |
| [`offline-online-projection`](../ontology/techniques/offline-online-projection.md) | 파라미터 아핀 분해 연산자를 기저에 미리 투영(오프라인)해 온라인은 작은 밀집 계산만 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`pls-projected-kriging`](../ontology/techniques/pls-projected-kriging.md) | KPLS — PLS 주성분 몇 개로 상관 길이 하이퍼파라미터 수를 d→n_comp 로 축소 | algorithmic-complexity, iteration-count | 1 |
| [`pod-interpolation-rom`](../ontology/techniques/pod-interpolation-rom.md) | 스냅숏 POD + 계수 보간(RBF/GPR/ANN)으로 비침투 대리모델 | wallclock-eval-cost | 1 |
| [`pod-observation-compression`](../ontology/techniques/pod-observation-compression.md) | 고차원 센서 관측을 POD(SVD) 몇 모드(설정 2개)로 투영해 대리 동역학·정책 입력으로 | algorithmic-complexity, sample-efficiency | 1 |
| [`pod-projected-assembly`](../ontology/techniques/pod-projected-assembly.md) | POD 기저로 φᵀA 를 행 블록 배치로 직접 누적하고(전체 A 저장 없음) φᵀAφ 축소계를 푼 뒤 μ=φμ_r 로 복원 | algorithmic-complexity, memory-capacity | 1 |
| [`polynomial-chaos-surrogate`](../ontology/techniques/polynomial-chaos-surrogate.md) | 고비용 해석 대신 PCE 대리모델 - 샘플 응답에 직교 다항식 기저를 최소제곱으로 맞춰 평균(0차 계수)·분산·Sobol 지수를 계수에서 바로 계산 | sample-efficiency, wallclock-eval-cost | 1 |
| [`precomputed-aic-linear-correction`](../ontology/techniques/precomputed-aic-linear-correction.md) | VLM 영향계수 행렬(AIC)을 초기화 때 한 번 계산하고 옆미끄럼은 ±1° 차분 보정량을 선형 가산 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`pseudo-lidar-analytic`](../ontology/techniques/pseudo-lidar-analytic.md) | 레이캐스트 대신 물체 위치로 각도 빈에 '가까움' 값을 해석적으로 채우는 의사 라이다(기본), 자연 라이다(mj_ray)는 선택 | wallclock-eval-cost | 1 |
| [`quasi-steady-lowpass-rom`](../ontology/techniques/quasi-steady-lowpass-rom.md) | 비정상 동역학을 정상 해 + 1차 저역통과(지수 가중)로 대체 | compute-bound, iteration-count | 1 |
| [`reasoning-trace-distillation`](../ontology/techniques/reasoning-trace-distillation.md) | 큰 RL 모델이 만든 추론 데이터로 소형 모델을 SFT — 소형 모델에 RL 을 직접 하는 것보다 낫다 | sample-efficiency, wallclock-eval-cost | 1 |
| [`region-atlas-lowrank-table`](../ontology/techniques/region-atlas-lowrank-table.md) | 정의역을 해석적 경계로 영역 분할 후 영역별 표를 저랭크 SVD(r=20) + 모드별 3차 Hermite로 압축, 특이 패치만 원 모델로 | cache-miss, memory-capacity, wallclock-eval-cost | 1 |
| [`residual-riesz-error-estimate`](../ontology/techniques/residual-riesz-error-estimate.md) | 잔차를 축소 공간에 투영한 오프라인 오차추정(ResidualReductor) | wallclock-eval-cost | 1 |
| [`sparse-gp-inducing-points`](../ontology/techniques/sparse-gp-inducing-points.md) | 유도점(FITC/VFE) 희소 GP 로 O(n^3)→O(n m^2) | algorithmic-complexity, memory-capacity | 1 |
| [`sparse-policy-distillation`](../ontology/techniques/sparse-policy-distillation.md) | 학습된 신경망 정책을 희소 다항식 정책으로 증류(해석 가능·저비용 추론) | compute-bound | 1 |
| [`stepwise-term-selection`](../ontology/techniques/stepwise-term-selection.md) | 단계적 회귀·후진 제거(alpha_out 0.15)·최적 부분집합으로 PCE 항 수를 줄여 과적합·샘플 수 감소 | sample-efficiency | 1 |
| [`stochastic-reduced-order-model`](../ontology/techniques/stochastic-reduced-order-model.md) | 소수 가중 표본(SROM)으로 확률분포 근사, 모멘트·CDF·상관 오차 최소화 | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-fidelity-ladder`](../ontology/techniques/surrogate-fidelity-ladder.md) | 바람장 모델을 W0~W3 충실도 사다리로 두고 단계별로 검증 | wallclock-eval-cost | 1 |
| [`swappable-physics-fidelity`](../ontology/techniques/swappable-physics-fidelity.md) | 같은 장면에서 물리 백엔드(fast_physics·JSBSim·MATLAB·nonphysics·Unreal)를 설정으로 교체 | wallclock-eval-cost | 1 |
| [`symbolic-distillation-layer-replacement`](../ontology/techniques/symbolic-distillation-layer-replacement.md) | 학습된 블록의 입출력을 forward hook 으로 잡아 PySR 로 출력 차원별 수식을 찾고, sympy lambdify("torch") 함수로 블록 forward 를 교체 | compute-bound, launch-overhead | 1 |
| [`symmetry-averaged-inference`](../ontology/techniques/symmetry-averaged-inference.md) | 거울 대칭 입력을 함께 추론해 평균 — 불변량을 구조적으로 강제 | correctness-risk, sample-efficiency | 1 |
| [`system-id-from-flight-logs`](../ontology/techniques/system-id-from-flight-logs.md) | 비행 로그 최소제곱으로 단순화 동역학 계수 식별 | correctness-risk | 1 |
| [`variable-fidelity-switch`](../ontology/techniques/variable-fidelity-switch.md) | 같은 모델을 준정상(저충실도)~비정상 rVPM(고충실도)로 전환 | wallclock-eval-cost | 1 |
| [`viterna-post-stall-extrapolation`](../ontology/techniques/viterna-post-stall-extrapolation.md) | Viterna 방법으로 실속 이후 큰 받음각 계수 외삽 | correctness-risk | 1 |

## measurement

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`measure-warmup-batch-sync`](../ontology/techniques/measure-warmup-batch-sync.md) | 컴파일 시간 따로 출력 후 block_until_ready 를 건 timeit.repeat 로 측정 | host-sync, measurement-error | 21 |
| [`ci-perf-gate`](../ontology/techniques/ci-perf-gate.md) | 핫패스 함수 중앙값 시간을 넉넉한 상한(기대치 약 40배)으로 cargo test 에서 단언 | algorithmic-complexity, correctness-risk, measurement-error | 14 |
| [`bench-record-provenance`](../ontology/techniques/bench-record-provenance.md) | 프로파일 작업 id·도구 버전(litert, qairt)·NPU 층 수·피크 메모리 범위를 결과와 함께 저장 | correctness-risk, measurement-error | 12 |
| [`interleaved-ab-measurement`](../ontology/techniques/interleaved-ab-measurement.md) | 변형을 별도 프로세스로 교대 실행해 중앙값 비교 | measurement-error, thread-oversubscription | 11 |
| [`matched-accuracy-benchmark`](../ontology/techniques/matched-accuracy-benchmark.md) | 출판된 수치 기준값(Schäfer–Turek 등)과 비교하는 별도 벤치 스위트 | correctness-risk, measurement-error, sample-efficiency | 8 |
| [`mfu-accounting`](../ontology/techniques/mfu-accounting.md) | estimate_mfu — PaLM 식 6N + 12LHQT FLOPs/토큰, A100 bf16 312 TFLOPS 대비 | measurement-error | 4 |
| [`result-changing-opt-gate`](../ontology/techniques/result-changing-opt-gate.md) | 최적화를 결과 보존형(graph·sync 제거·디버그 끔)과 결과 변경형(하위스텝·반복·충돌 빈도·형상 단순화)으로 나누고 후자는 수렴시킨 기준 run 과 지표로 검사 | correctness-risk, measurement-error | 4 |
| [`l2-flush-before-timing`](../ontology/techniques/l2-flush-before-timing.md) | 후보 커널 측정 전 장치 캐시를 무효화(invalidate_caches)해 L2 에 데이터가 남아 생기는 낙관적 측정 방지 | cache-miss, measurement-error | 3 |
| [`report-health-with-speed`](../ontology/techniques/report-health-with-speed.md) | 터지거나 접촉을 버린 run 은 빨라 보인다 — NaN·inf 0, 버퍼 넘침 0, 정확도 허용범위를 함께 확인 | correctness-risk, measurement-error | 3 |
| [`setup-warmup-outside-timer`](../ontology/techniques/setup-warmup-outside-timer.md) | 체크포인트 로드·런타임 초기화·컴파일·워밍업은 측정 밖, 대신 setup_wall_time_seconds 로 따로 보고, 정밀도·배치·워밍업 수·소프트웨어 버전 선언 | measurement-error, preprocessing-cost, recompilation | 3 |
| [`optimization-barrier-asm`](../ontology/techniques/optimization-barrier-asm.md) | 빈 인라인 asm에 값을 입력/입출력 피연산자로 걸어 컴파일러의 결과 제거·상수 전파를 막음 | measurement-error | 2 |
| [`pin-threads-same-core-type`](../ontology/techniques/pin-threads-same-core-type.md) | 병렬 벤치는 같은 코어 종류(P/E)에, 코어당 스레드 1개로 고정 | load-imbalance, measurement-error | 2 |
| [`thread-count-scaling-sweep`](../ontology/techniques/thread-count-scaling-sweep.md) | 성능 테스트가 스레드 1..가상 코어 수 전부를 자동으로 돌려 steps/s 를 CSV 로 — 확장성 곡선 | load-imbalance, measurement-error, thread-oversubscription | 2 |
| [`achievable-peak-measurement`](../ontology/techniques/achievable-peak-measurement.md) | 이론 피크 대신 실측 달성 가능 행렬곱 TFLOPS(MAMF)·지속 TFLOPS(MSMF)를 MFU의 분모로 | measurement-error, tensor-core-underuse | 1 |
| [`adaptive-iteration-count`](../ontology/techniques/adaptive-iteration-count.md) | 직전 실행 시간으로 min_time×1.4를 채울 반복 수를 예측, 짧으면 10배씩 키움 | measurement-error, wallclock-eval-cost | 1 |
| [`allocated-device-seconds-incl-idle`](../ontology/techniques/allocated-device-seconds-incl-idle.md) | 장치-초는 측정 구간 안 실제 할당 장치 시간을 합산(유휴 할당 포함), 피크×시간 아님, 동시성·유휴 구간·재시도 설명 | gpu-idle, measurement-error | 1 |
| [`background-telemetry-sampler`](../ontology/techniques/background-telemetry-sampler.md) | 측정 루프와 별도 스레드에서 전력·클록을 20ms마다 샘플해 각 반복을 클록에 귀속(반복별 동기화 없이) | gpu-idle, measurement-error | 1 |
| [`blocking-kernel-launch-queue`](../ontology/techniques/blocking-kernel-launch-queue.md) | 매핑된 호스트 플래그를 도는 1스레드 블로킹 커널로 스트림을 막고 측정 대상 런치를 쌓은 뒤 해제 | launch-overhead, measurement-error | 1 |
| [`bootstrap-change-detection`](../ontology/techniques/bootstrap-change-detection.md) | 이전 기준과의 차이를 부트스트랩 t-검정(p<0.05)과 상대 변화 신뢰구간이 잡음 문턱(±1%) 밖인지로 판정 | measurement-error | 1 |
| [`bus-bandwidth-metric`](../ontology/techniques/bus-bandwidth-metric.md) | 집합 통신 시간을 연산별 계수 2(n-1)/n 등으로 보정한 버스 대역폭으로 보고해 하드웨어 상한과 직접 비교 | communication, measurement-error | 1 |
| [`clear-memory-between-benchmarks`](../ontology/techniques/clear-memory-between-benchmarks.md) | 벤치 사이 gc + torch.cuda.empty_cache + ipc_collect + wp.synchronize, 프로세스 분리 실행 | measurement-error, memory-capacity | 1 |
| [`commit-pinned-bench-options`](../ontology/techniques/commit-pinned-bench-options.md) | 커밋 타임스탬프별로 옵션을 바꿔 과거 릴리스와 같은 장면을 재현하는 벤치 | measurement-error | 1 |
| [`complete-case-throughput-protocol`](../ontology/techniques/complete-case-throughput-protocol.md) | 헤드라인 = 완전 케이스 수 / 캠페인 벽시계, 타이머는 전처리·H2D 전에 시작해 정규화·특징·모든 청크·역변환·결과 호스트 반환·동기화까지 포함 | measurement-error, postprocessing-cost, preprocessing-cost | 1 |
| [`counter-multiplex-vs-rerun`](../ontology/techniques/counter-multiplex-vs-rerun.md) | 카운터가 모자라면 그룹을 쪼개 다중화(오차 감수)하거나, 재현 가능한 작업이면 다중화 없이 여러 번 재실행 | measurement-error | 1 |
| [`crossing-cost-split`](../ontology/techniques/crossing-cost-split.md) | bench 가 함수별로 원본 ns, 이식본 단독(port_ns), 경계 횡단(crossing_ns)을 나눠 '느린 이식 vs 비싼 횡단'을 구분하고 판정(ship/keep/speed up/port bigger) | launch-overhead, measurement-error | 1 |
| [`differential-flamegraph`](../ontology/techniques/differential-flamegraph.md) | 전후 두 접힌 스택을 합쳐 증감을 색으로 보이는 차분 플레임 그래프(총 샘플 정규화) | measurement-error | 1 |
| [`dof-normalized-perf-index`](../ontology/techniques/dof-normalized-perf-index.md) | 자유도·RHS 호출 수로 정규화한 성능 지표(time/DOF/RHS, PID) | measurement-error | 1 |
| [`exact-count-budget-guard`](../ontology/techniques/exact-count-budget-guard.md) | 잡음 많은 시간 대신 결정적 카운트(할당 수 등) 예산을 회귀 판정 기준으로 | measurement-error | 1 |
| [`frozen-holdout-sizes`](../ontology/techniques/frozen-holdout-sizes.md) | 튜닝 전에 보류 문제 크기 6개를 고정하고, 튜닝이 끝난 뒤에만 측정해 과적합 여부를 확인 | measurement-error | 1 |
| [`goodput-badput-accounting`](../ontology/techniques/goodput-badput-accounting.md) | 총 시간 중 생산적 학습 비율(goodput)과 초기화·데이터·체크포인트·중단 손실(badput) 분해, 이상 스텝 시간 편차 기록 | measurement-error, postprocessing-cost | 1 |
| [`gpu-context-warmup`](../ontology/techniques/gpu-context-warmup.md) | 랭크별 GPU 선택(rank % gpu_per_node) + 작은 matmul·QR·SVD로 CUDA 컨텍스트 예열 | launch-overhead, measurement-error | 1 |
| [`gpu-cpu-clock-regression`](../ontology/techniques/gpu-cpu-clock-regression.md) | GPU 타임스탬프를 CPU 시계로 바꿀 때 증분 선형 회귀(Deming) 보정 | measurement-error | 1 |
| [`gpu-partition-mode-sweep`](../ontology/techniques/gpu-partition-mode-sweep.md) | GPU 파티션 모드(SPX/CPX, NPS)별 처리량 실측 후 단일/다중 GPU 다르게 선택 | communication, low-occupancy | 1 |
| [`harness-overhead-calibration`](../ontology/techniques/harness-overhead-calibration.md) | 빈 명령을 50회 실행해 셸 생성 시간을 재고 모든 측정에서 뺌 | measurement-error | 1 |
| [`hot-batch-size-prediction`](../ontology/techniques/hot-batch-size-prediction.md) | 핫 측정은 목표 시간에 맞게 배치 반복 수를 예측·증가시켜 타이머 해상도 문제 제거 | launch-overhead, measurement-error | 1 |
| [`instruction-count-ci-benchmark`](../ontology/techniques/instruction-count-ci-benchmark.md) | CI 벤치를 시간 대신 CPU 명령어 수(CodSpeed 시뮬레이션, --jobs 자식 프로세스 포함)로 측정해 러너와 무관하게 만들고, 시스템 호출이 중요한 콜드스타트만 벽시계로 따로 측정 | measurement-error | 1 |
| [`jittered-sampling-interval`](../ontology/techniques/jittered-sampling-interval.md) | 샘플 간격을 지수 분포로 흔들어 주기적 작업과의 에일리어싱 방지, 목표 시각 누적으로 드리프트 보정 | measurement-error | 1 |
| [`linear-sampling-slope-estimate`](../ontology/techniques/linear-sampling-slope-estimate.md) | 샘플마다 반복 수를 d,2d,..,nd로 늘려 시간-반복수 직선 기울기로 1회 비용 추정(상수 오버헤드 제거) | measurement-error | 1 |
| [`live-scoped-perf-graph`](../ontology/techniques/live-scoped-perf-graph.md) | 범위 타이머 그래프 + 오래 걸리는 구간(5 s 넘음)을 실행 중 바로 출력 | developer-time | 1 |
| [`machine-noise-control`](../ontology/techniques/machine-noise-control.md) | 터보 끄기·SMT 끄기·isolcpus·C-state·GPU 응용 클록 고정을 점검/설정하고 스로틀 사유를 기록 | measurement-error | 1 |
| [`malloc-counting-benchmark`](../ontology/techniques/malloc-counting-benchmark.md) | google-benchmark MemoryManager 를 glibc mallinfo2 로 구현해 벤치마다 할당 횟수·바이트 보고 | memory-roundtrip | 1 |
| [`measured-tuning-constants`](../ontology/techniques/measured-tuning-constants.md) | 작업 분할 상수를 실측으로 정하고 근거(기계·모델·차이%)를 문서에 남김 | load-imbalance, memory-bandwidth | 1 |
| [`memory-access-count-scoring`](../ontology/techniques/memory-access-count-scoring.md) | 시뮬레이터로 스레드당 전역·공유 메모리 읽기/쓰기 횟수를 세어 상한과 비교 | developer-time, memory-bandwidth | 1 |
| [`mesh-independence-sweep`](../ontology/techniques/mesh-independence-sweep.md) | coarse→medium→fine 자동 재실행, 인접 Cd 차이 2% 이내면 더 거친 격자를 신뢰 | wallclock-eval-cost | 1 |
| [`microbench-calibrated-machine-model`](../ontology/techniques/microbench-calibrated-machine-model.md) | ibench/asmbench 마이크로벤치 실측으로 명령어 처리량·지연 DB를 채우고 PMEvo 결과 가져오기 | measurement-error | 1 |
| [`model-size-ladder`](../ontology/techniques/model-size-ladder.md) | 크기 8단계 모델로 정확도-속도 절충 선택 | wallclock-eval-cost | 1 |
| [`n-trial-mean-accuracy-benchmark`](../ontology/techniques/n-trial-mean-accuracy-benchmark.md) | 목표 정확도는 n=200 실행 평균으로 주장, 코드 전체를 로그와 함께 저장 | measurement-error | 1 |
| [`negative-result-ledger`](../ontology/techniques/negative-result-ledger.md) | 실패 원장(기각 이유 + 재개 조건) 유지 | developer-time | 1 |
| [`noise-convergence-stopping`](../ontology/techniques/noise-convergence-stopping.md) | 상대 표준편차 0.5% 또는 잡음 안정화(창 64)·엔트로피 기울기 수렴 시 샘플링 종료 | measurement-error, wallclock-eval-cost | 1 |
| [`noise-source-warnings`](../ontology/techniques/noise-source-warnings.md) | CPU 주파수 거버너·ASLR·SMT 상태를 검사해 잡음 경고, ASLR 끄고 재실행 보조 | measurement-error | 1 |
| [`opt-merge-requires-benchmark`](../ontology/techniques/opt-merge-requires-benchmark.md) | 최적화 커널은 측정 가능한 벤치 개선을 문서로 보여야 병합, 참조 커널은 일부러 단순 유지 | correctness-risk, developer-time | 1 |
| [`pacing-lag-report`](../ontology/techniques/pacing-lag-report.md) | 실시간 페이싱 루프가 매 스텝 목표 대비 지연을 기록하고 지켰는지(honoured) 보고·사이드카에 기록 | measurement-error, tail-latency | 1 |
| [`per-call-speed-enable-guard`](../ontology/techniques/per-call-speed-enable-guard.md) | verify 가 호출당 시간을 재고 Rust 가 느리면 enable 거부(--force 만 우회) | launch-overhead | 1 |
| [`performance-profile-aggregate`](../ontology/techniques/performance-profile-aggregate.md) | 워크로드별 목표 도달 시간을 최고 제출 대비 비율 τ 로 정규화해 누적분포 ρ(τ) 면적으로 순위 | measurement-error | 1 |
| [`pin-gain-with-test`](../ontology/techniques/pin-gain-with-test.md) | 성능 개선은 전후 수치로 증명하고 고정 가능한 수치(상한·인코딩 횟수·캡)는 코드 옆 테스트로 박기 | measurement-error | 1 |
| [`profiler-warmup-active-window`](../ontology/techniques/profiler-warmup-active-window.md) | 워밍업 구간(시간·이터) 뒤 짧은 활성 창만 기록, 시작 이터 반올림으로 랭크 정렬 | measurement-error, memory-capacity | 1 |
| [`randomized-env-offset`](../ontology/techniques/randomized-env-offset.md) | 실행마다 0~4096바이트 무작위 환경변수를 넣어 스택 정렬·메모리 배치 편향을 평균화 | measurement-error | 1 |
| [`record-replay-telemetry`](../ontology/techniques/record-replay-telemetry.md) | 텔레메트리 기록·재생·비교(diff/compare/report) | measurement-error | 1 |
| [`repetition-aggregate-stats`](../ontology/techniques/repetition-aggregate-stats.md) | 반복 실행(repetitions)의 평균·중앙값·표준편차·변동계수를 집계하고 집계값만 보고 옵션 | measurement-error | 1 |
| [`robust-outlier-warning`](../ontology/techniques/robust-outlier-warning.md) | 수정 Z점수(1.4826·MAD 기준 10배) 이상치와 첫 실행이 유난히 느린 경우를 감지해 워밍업·캐시 준비를 권고 | measurement-error, tail-latency | 1 |
| [`scheduling-only-autotune`](../ontology/techniques/scheduling-only-autotune.md) | 품질 무관 스케줄링 손잡이만 결정론적 재생으로 자동 튜닝 | developer-time, measurement-error | 1 |
| [`scoped-timing-profile-first`](../ontology/techniques/scoped-timing-profile-first.md) | 시간 범위를 시작(임포트·빌드·컴파일)·워밍 스텝·그래프 리플레이·렌더·전송·메모리로 나누고, 프로파일로 근거를 본 뒤에만 변경을 고르며, 한 번에 하나(결합 설정은 제한 스윕), 전후 반복으로 분산 추정 | developer-time, measurement-error | 1 |
| [`significance-tested-perf-compare`](../ontology/techniques/significance-tested-perf-compare.md) | 성능 비교에서 두 표본 평균 차를 z 검정(95%, 1.645)으로 유의성 판정, 실행 전 gc.collect 2회, git sha·diff·플랫폼 기록 | measurement-error | 1 |
| [`soak-memory-cap-test`](../ontology/techniques/soak-memory-cap-test.md) | 장시간 소크 실행에서 10초마다 RSS·스레드·FD를 CSV 기록, 상한 초과 시 종료코드 2 | memory-capacity | 1 |
| [`speedup-benchmark-script`](../ontology/techniques/speedup-benchmark-script.md) | 시뮬시간/벽시계 배속·스텝시간·처리량을 반복 평균±표준편차로 출력 | measurement-error | 1 |
| [`staticcheck-model-vs-measurement`](../ontology/techniques/staticcheck-model-vs-measurement.md) | 같은 커널을 모델 예측과 실측 벤치(likwid perfctr)로 함께 돌려 모델 오차 확인 | measurement-error | 1 |
| [`structured-run-event-log`](../ontology/techniques/structured-run-event-log.md) | INIT_START·RUN_START·EVAL_ACCURACY·RUN_STOP을 samples_count와 함께 표준 키로 기록 | developer-time, measurement-error | 1 |
| [`sustained-bandwidth-ceiling`](../ontology/techniques/sustained-bandwidth-ceiling.md) | 캐시 4배 이상 배열·첫 반복 제외·최선 시간으로 지속 메모리 대역폭 천장을 정의(바이트는 커널별 2·2·3·3 배열) | measurement-error, memory-bandwidth | 1 |
| [`sync-wallclock-latency`](../ontology/techniques/sync-wallclock-latency.md) | 매 반복 앞뒤 cuda.synchronize + time_ns로 지연 측정, 워밍업 라운드 제외 | host-sync, measurement-error | 1 |
| [`system-state-pinning-for-bench`](../ontology/techniques/system-state-pinning-for-bench.md) | 실행마다 페이지 캐시 비우기·GPU 클록 고정·토폴로지 기록 후 NEXP회 반복 | measurement-error | 1 |
| [`tail-latency-budget-report`](../ontology/techniques/tail-latency-budget-report.md) | 제어 주기 예산 대비 평균·중앙·p95·최대 풀이 시간과 비정상 상태 수를 함께 보고 | measurement-error, tail-latency | 1 |
| [`throttle-aware-sample-discard`](../ontology/techniques/throttle-aware-sample-discard.md) | SM 클록이 기본 클록 대비 임계 아래면 샘플 버리고 회복 대기(지수 증가) | measurement-error | 1 |
| [`time-to-target-untimed-eval`](../ontology/techniques/time-to-target-untimed-eval.md) | 목표 도달 시간 측정 — 스텝마다 cuda.synchronize 후 시각(DDP 는 랭크 간 시각 동기), 평가는 eval_period 마다 시간 밖, prepare_for_eval 은 시간 안 | measurement-error, postprocessing-cost | 1 |
| [`tsc-timestamp-calibrated`](../ontology/techniques/tsc-timestamp-calibrated.md) | 불변 TSC(rdtsc/cntvct)를 직접 읽고 시작 시 벽시계로 배율·최소 해상도 보정 | measurement-error | 1 |
| [`tukey-outlier-classification`](../ontology/techniques/tukey-outlier-classification.md) | 사분위 울타리(1.5·3 IQR)로 이상치를 경미/심각으로 분류해 보고 | measurement-error, tail-latency | 1 |
| [`zero-cost-opt-in-timing-wrapper`](../ontology/techniques/zero-cost-opt-in-timing-wrapper.md) | 함수 계측 래퍼가 환경변수(QUARTO_REPORT_PERFORMANCE_METRICS) 없으면 원래 함수를 그대로 반환 - 계측 꺼짐 시 오버헤드 0, 켜면 함수별 Stats 누적 | measurement-error, python-overhead | 1 |

## verification

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`reference-parity-test`](../ontology/techniques/reference-parity-test.md) | 참조 백엔드(MATLAB)와 고속 실행 백엔드(Simulink) 간 58개 연속·이산 신호 전체 동등성 검증 | correctness-risk, measurement-error | 17 |
| [`bit-determinism-test`](../ontology/techniques/bit-determinism-test.md) | 어느 체크포인트에서 재시작해도 비트 단위 동일 재현 | correctness-risk | 6 |
| [`allocation-budget-test`](../ontology/techniques/allocation-budget-test.md) | 핫루프 스텝·청크 워크·이벤트 워크의 힙 할당량 0 바이트를 테스트 스위트에서 직접 단언 | correctness-risk, memory-bandwidth, memory-roundtrip, tail-latency | 4 |
| [`cpu-build-of-gpu-source`](../ontology/techniques/cpu-build-of-gpu-source.md) | 같은 커널을 CPU(LLVM x64/arm64) 백엔드로 실행 | correctness-risk, developer-time | 3 |
| [`deterministic-reduction`](../ontology/techniques/deterministic-reduction.md) | 축약 순서를 모든 rank·배치에서 고정해 비트 동일 결과 보장 | correctness-risk, numerical-drift | 3 |
| [`bagged-ensemble-validation`](../ontology/techniques/bagged-ensemble-validation.md) | 부트스트랩 SINDy 앙상블(20개) + 검증 데이터 MSE 로 발산 멤버 제외, 평균/중앙값/무작위 계수 선택 | correctness-risk, sample-efficiency | 2 |
| [`batch-invariant-kernels`](../ontology/techniques/batch-invariant-kernels.md) | 배치 불변 커널 — 축소 순서가 배치 크기에 따라 바뀌지 않도록 split-K/stream-K 금지, 한 가지 타일 설정(bf16 128x128x64, GROUP_M 8, 3단, 8워프)을 모든 모양에 고정 | correctness-risk, numerical-drift | 2 |
| [`complex-step-derivative-check`](../ontology/techniques/complex-step-derivative-check.md) | 복소 스텝 빌드(TacsScalar=complex)로 기계 정밀도 미분 검증 | correctness-risk | 2 |
| [`counter-based-rng`](../ontology/techniques/counter-based-rng.md) | 카운터 기반 Philox/Threefry 난수(키+카운터, 상태 저장 없음) | correctness-risk, memory-bandwidth | 2 |
| [`held-out-replay-cases`](../ontology/techniques/held-out-replay-cases.md) | 기록 호출의 5번째마다(k%5==4) 에이전트에게 숨기고 verify 때만 재생, 실패 시 값은 '(held out) f(…)' 로 가림 | correctness-risk | 2 |
| [`negative-verification`](../ontology/techniques/negative-verification.md) | selftest — 일부러 틀린 이식 17종(no-op, 항상 예외, 기록값 표, 원본 호출, cases 포함 등)을 심어 diff/gate 가 각각 거부하는지 확인 | correctness-risk | 2 |
| [`parity-assert-before-bench`](../ontology/techniques/parity-assert-before-bench.md) | 속도 비교 전 컴파일판·GPU판이 일반판과 출력·기울기가 같은지 assert | correctness-risk | 2 |
| [`peak-relative-tolerance`](../ontology/techniques/peak-relative-tolerance.md) | 원소별 비교 대신 기대 신호 피크 대비 상대 오차 허용 | correctness-risk, numerical-drift | 2 |
| [`recorded-call-replay-parity`](../ontology/techniques/recorded-call-replay-parity.md) | 원본을 생성 입력+실제 호출로 돌려 결과·예외·변경된 인자·stdout 을 cases.jsonl 로 기록하고 이식본에 재생해 대조 | correctness-risk | 2 |
| [`reversible-marked-block-swap`](../ontology/techniques/reversible-marked-block-swap.md) | 원본 모듈 끝에 표시 블록을 덧붙여 함수를 교체, disable 은 바이트 단위 원복(BOM 보존), FAST_ANYTHING_DISABLE=1 로 1회 원본 실행 | developer-time | 2 |
| [`agent-rules-file`](../ontology/techniques/agent-rules-file.md) | 사용자 교정을 rust/RULES.md 에 한 문장 규칙으로 쌓아 모든 에이전트 프롬프트에 포함, 정체(stall) 감지 시 멈추고 사용자에게 질문 | correctness-risk, developer-time | 1 |
| [`ambiguity-fallback-exact-path`](../ontology/techniques/ambiguity-fallback-exact-path.md) | 반올림이 결과를 바꿀 수 있는 애매한 경우(스침·끝점·동거리)만 느린 단일 센서 경로로 — 배치 결과는 비트 동일 보장 | correctness-risk | 1 |
| [`anti-cheat-port-checks`](../ontology/techniques/anti-cheat-port-checks.md) | 기록값 하드코딩·원본 실행·다른 프로그램 실행·기록 파일 읽기·테스트/assert 감소·unwrap/panic·과대 줄 수를 gate 에서 거부 | correctness-risk, developer-time | 1 |
| [`atomic-order-nondeterminism-budget`](../ontology/techniques/atomic-order-nondeterminism-budget.md) | GPU atomicAdd 순서 차이는 ~1e-15 로 허용, 비트 일치는 별도 빌드 옵션 | correctness-risk | 1 |
| [`bagging-ensemble-sparse-regression`](../ontology/techniques/bagging-ensemble-sparse-regression.md) | 데이터 배깅·라이브러리 앙상블로 희소 모델 강건화 | correctness-risk | 1 |
| [`beat-baseline-perf-test`](../ontology/techniques/beat-baseline-perf-test.md) | 성능 회귀 테스트 = 감싼 기준 알고리즘보다 큰 여유로 더 좋아야 통과 | correctness-risk, measurement-error | 1 |
| [`bit-accurate-python-golden-model`](../ontology/techniques/bit-accurate-python-golden-model.md) | RTL 고정소수점 연산을 파이썬 정수로 그대로 흉내 낸 비트 정확 참조 모델로 공동 시뮬레이션 | correctness-risk | 1 |
| [`bitwise-deterministic-rl`](../ontology/techniques/bitwise-deterministic-rl.md) | 결정적 추론(SGLang)+Megatron 결정 모드+NCCL Ring·cuBLAS 작업공간 고정으로 RL 실험 비트 재현 | correctness-risk | 1 |
| [`bootstrap-uncertainty-ranges`](../ontology/techniques/bootstrap-uncertainty-ranges.md) | 부트스트랩으로 고유값·부분공간 거리 신뢰 구간 | correctness-risk | 1 |
| [`check-out-of-bound-debug`](../ontology/techniques/check-out-of-bound-debug.md) | 디버그 모드에서 컴파일러가 모든 전역 인덱스에 범위 검사 삽입 | correctness-risk | 1 |
| [`commit-bisection-regression`](../ontology/techniques/commit-bisection-regression.md) | 야간 A/B에서 지표 변화가 7%를 넘으면 두 커밋 사이를 이분 탐색해 성능 회귀 커밋 특정 | correctness-risk, developer-time | 1 |
| [`compile-time-conformance-check`](../ontology/techniques/compile-time-conformance-check.md) | 포트·상태 스키마 및 타입 적합성 검사를 @generated 코드 생성 시점에 결정해 정상 경로 비용 0화 | correctness-risk, instruction-throughput | 1 |
| [`coord-check-verification`](../ontology/techniques/coord-check-verification.md) | coord check — 폭을 바꿔가며 몇 스텝 학습 후 층별 활성값 평균 크기(l1)가 폭에 무관한지 그려 매개변수화 버그 검출 | correctness-risk | 1 |
| [`dataset-checksum-verify`](../ontology/techniques/dataset-checksum-verify.md) | 데이터셋 내려받기 후 md5/sha256 체크섬으로 입력 동일성 검증 | correctness-risk | 1 |
| [`derivative-check-utility`](../ontology/techniques/derivative-check-utility.md) | 사용자 기울기·Hessian 을 유한차분과 대조하는 유틸 | correctness-risk | 1 |
| [`deterministic-atomics-scatter-sort`](../ontology/techniques/deterministic-atomics-scatter-sort.md) | 부동소수 원자 누적은 scatter-sort-reduce로, 카운터 할당 원자는 기록→정렬→scan→실행 2패스로 바꿔 실행마다 비트 동일 | correctness-risk, numerical-drift | 1 |
| [`deterministic-ordered-merge`](../ontology/techniques/deterministic-ordered-merge.md) | 병렬 결과를 모델 순서로 조립하고 추적 로그도 캡처했다가 순서대로 재생해 직렬 결과와 비트 동일 | correctness-risk | 1 |
| [`deterministic-per-particle-rng`](../ontology/techniques/deterministic-per-particle-rng.md) | 병렬 영역에서 입자별 결정론적 난수 생성기(기본 시드 파생) | correctness-risk | 1 |
| [`differential-fuzzing`](../ontology/techniques/differential-fuzzing.md) | 새 시드로 원본과 이식본을 동시에 돌려 기록이 놓친 불일치를 찾고 --keep 으로 케이스에 추가 | correctness-risk | 1 |
| [`doc-snippet-regression-test`](../ontology/techniques/doc-snippet-regression-test.md) | 문서(스킬 참고자료) 코드 블록을 AST로 추출해 CPU 가짜 객체로 회귀 테스트 | correctness-risk | 1 |
| [`domain-gated-fast-path`](../ontology/techniques/domain-gated-fast-path.md) | 범용 참조 구현 하나 + 정확한 타입·dtype·크기 영역에서만 켜지는 고속 경로, 영역 밖이면 자동 폴백, 공개 API 불변 | correctness-risk, developer-time | 1 |
| [`dual-backend-env-switch`](../ontology/techniques/dual-backend-env-switch.md) | numpy/순수 파이썬 배열 백엔드를 환경변수로 강제 선택해 양쪽 모두 테스트 | correctness-risk | 1 |
| [`early-stopping-replay-audit`](../ontology/techniques/early-stopping-replay-audit.md) | 과거 실험 데이터를 재생해 '최고 시행이 조기 종료됐을지'와 절감량을 사전 추정 | correctness-risk, wallclock-eval-cost | 1 |
| [`equivalent-param-remap-hook`](../ontology/techniques/equivalent-param-remap-hook.md) | 최적화 모듈이 원본 가중치를 그대로 받도록 state_dict 로드 훅으로 파라미터 변환 | correctness-risk | 1 |
| [`exact-op-precision-consistency`](../ontology/techniques/exact-op-precision-consistency.md) | 같은 결정을 내리는 연산들은 같은 정밀도(fp32)로 통일, 근사 top-k 대신 정확 top-k — 약간의 효율 손해 감수 | correctness-risk | 1 |
| [`fd-step-size-ladder`](../ontology/techniques/fd-step-size-ladder.md) | 유한차분 민감도의 스텝 크기를 사다리로 스캔해 선택하고 근거 파일로 저장 | correctness-risk, numerical-drift | 1 |
| [`file-end-marker-sync`](../ontology/techniques/file-end-marker-sync.md) | 외부 프로그램이 쓴 파일을 크기 안정 + 끝 표식 둘 다로 완료 판정 | correctness-risk | 1 |
| [`float-relative-tolerance-parity`](../ontology/techniques/float-relative-tolerance-parity.md) | 부동소수는 \|e-a\| <= tol*max(\|e\|,\|a\|,1) 로만 느슨하게, 1e-6 초과는 명시 허가, 정수·문자열·3 vs 3.0 은 정확히 | correctness-risk, numerical-drift | 1 |
| [`forbid-cuda-sync-guard`](../ontology/techniques/forbid-cuda-sync-guard.md) | 핫 경로를 forbid_cuda_sync() 스코프로 감싸 torch.cuda.set_sync_debug_mode('error') — 숨은 호스트 동기화를 즉시 예외로(스레드별 스택 중재로 중첩·교차 안전) | host-sync | 1 |
| [`formal-verification-cdc`](../ontology/techniques/formal-verification-cdc.md) | SymbiYosys 형식 검증으로 클록 도메인 교차·제어 FSM 속성 증명 | correctness-risk | 1 |
| [`formally-verified-profiler-core`](../ontology/techniques/formally-verified-profiler-core.md) | 샘플러·귀속 로직을 Lean으로 형식 증명하고 추출 코드와 대조 | correctness-risk | 1 |
| [`graph-address-census`](../ontology/techniques/graph-address-census.md) | CUDA Graph가 구운 모든 텐서의 data_ptr·shape를 리셋 전후로 조사해 재바인딩(p.data=...)을 단언으로 차단 | correctness-risk | 1 |
| [`harmonic-mean-nan-guard`](../ontology/techniques/harmonic-mean-nan-guard.md) | 이웃 둘 다 k=0 일 때 조화평균 0/0 NaN 을 조립 직후 nan_to_num 으로 0 처리 | correctness-risk | 1 |
| [`held-out-workload-variants`](../ontology/techniques/held-out-workload-variants.md) | 제출 후 무작위로 뽑는 숨은 워크로드 변형(구조·정규화 변경)으로 기준 과적합 튜닝 방지 | correctness-risk | 1 |
| [`hotloop-dead-compute-removal`](../ontology/techniques/hotloop-dead-compute-removal.md) | 핫 루프에서 쓰이지 않는 계산을 지우고 결과가 바뀌지 않는지 계약 테스트 | correctness-risk | 1 |
| [`independent-oracle-tests`](../ontology/techniques/independent-oracle-tests.md) | 90 개 부품을 해석해(69)·독립 커널 FreeCAD(21)와 부피·면적·무게중심·bbox(상대 1e-3)·Hausdorff 거리로 대조 | correctness-risk | 1 |
| [`index-derived-seeding`](../ontology/techniques/index-derived-seeding.md) | 시뮬 i 의 난수 시드를 (스터디 시드, 인덱스)에서 유도해 직렬·병렬·워커 수와 무관하게 같은 입력 | correctness-risk | 1 |
| [`known-failures-ratchet`](../ontology/techniques/known-failures-ratchet.md) | known-failures.txt 에 넣은 케이스가 통과하기 시작하면 gate 실패(줄 삭제 요구) — 목록은 줄기만 함 | correctness-risk | 1 |
| [`large-paired-result-audit`](../ontology/techniques/large-paired-result-audit.md) | 최적화 전후 결과를 17,372쌍(34,744회 호출) 독립 감사로 확인. 수렴 손실 없음, 외부 반복 수 변화 없음, 목적값 최대 차이 0.0 | correctness-risk | 1 |
| [`local-rng-streams`](../ontology/techniques/local-rng-streams.md) | 전역 RNG 대신 호출마다 지역 생성기 | correctness-risk | 1 |
| [`no-silent-skip-bench`](../ontology/techniques/no-silent-skip-bench.md) | 필요한 장치가 없거나 설정 실패 시 벤치·테스트가 통과로 둔갑하지 않게 | measurement-error | 1 |
| [`ood-confidence-mahalanobis`](../ontology/techniques/ood-confidence-mahalanobis.md) | 학습 입력분포 마할라노비스 거리로 신뢰도 출력 보정 | correctness-risk | 1 |
| [`physics-divergence-guard`](../ontology/techniques/physics-divergence-guard.md) | MuJoCo 경고(발산)를 예외로 바꾸고 리셋 실패 시 재시도 | correctness-risk | 1 |
| [`reduction-order-nondeterminism`](../ontology/techniques/reduction-order-nondeterminism.md) | 부동소수 덧셈 순서·atomicAdd로 축약 결과가 달라짐을 보여 결정성·정밀도 정책을 정하기 | correctness-risk, numerical-drift | 1 |
| [`reference-convergence-points`](../ontology/techniques/reference-convergence-points.md) | 배치 크기별 다중 시드 기준 수렴점(RCP) 로그로 제출 수렴 속도의 정상 범위 판정 | correctness-risk, sample-efficiency | 1 |
| [`sdc-deterministic-replay-checksum`](../ontology/techniques/sdc-deterministic-replay-checksum.md) | 지표가 수상한 스텝을 결정적으로 즉시 재실행하고 장치별 중간 체크섬을 비교해 조용한 데이터 손상(SDC) 장치를 몇 분 안에 특정 | correctness-risk | 1 |
| [`seeded-bit-reproducible-stochastic`](../ontology/techniques/seeded-bit-reproducible-stochastic.md) | 모든 확률적 진입점에 seed, 고정 seed 면 비트 재현 | correctness-risk, measurement-error | 1 |
| [`shadow-dual-run`](../ontology/techniques/shadow-dual-run.md) | 원본과 이식본을 나란히 돌려 원본 결과를 반환하고 불일치만 저널에 기록(MODE=old\|shadow\|new, 단위별 킬 스위치) | correctness-risk | 1 |
| [`source-fingerprint-staleness`](../ontology/techniques/source-fingerprint-staleness.md) | 기록 시점 원본 소스 해시(sha256)를 state.json 에 두고 바뀌면 stale 경고·enable/check 실패 | correctness-risk | 1 |
| [`static-batch1-shape-constraint`](../ontology/techniques/static-batch1-shape-constraint.md) | NPU 컴파일은 배치 1·정적 형상만 — 내보낼 때 더미 입력 배치 1로 고정하고 입력 이름 일치 확인 | correctness-risk, developer-time | 1 |
| [`true-on-policy-bitwise-sampler`](../ontology/techniques/true-on-policy-bitwise-sampler.md) | 샘플러와 학습기를 비트 동일하게 만들어 샘플-학습 로그확률 KL 을 0 으로(중요도 보정 불필요) | correctness-risk, sample-efficiency | 1 |
| [`unpaced-lockstep-seed-batch`](../ontology/techniques/unpaced-lockstep-seed-batch.md) | 몬테카를로는 페이싱 끄고(--rtf 0) 락스텝으로 돌려 결과를 시드만의 함수로, 시드 하나로 센서·난류 전부 파생 | correctness-risk, wallclock-eval-cost | 1 |
| [`validation-case-folder`](../ontology/techniques/validation-case-folder.md) | validation/cases 마다 case.json·numerical.json·reference.json(출처·허용오차·격자 레벨), 솔버는 케이스를 모름 | correctness-risk | 1 |
| [`weekly-validator-node-quarantine`](../ontology/techniques/weekly-validator-node-quarantine.md) | 주간 자동 검증기(메모리 테스트, GEMM 스트레스, 노드 내 allreduce 대역)로 불량 노드를 스케줄에서 제외 + 5분 주기 체크포인트 | correctness-risk, straggler | 1 |

## algo-selection

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`alpha-beta-cost-model-select`](../ontology/techniques/alpha-beta-cost-model-select.md) | 프로토콜 후보마다 성능 함수(지연+크기/대역폭)를 추정해 크기 구간별로 최적 프로토콜 선택 | communication, latency-bound, network-bandwidth | 3 |
| [`backend-partition-delegation`](../ontology/techniques/backend-partition-delegation.md) | 하드웨어 가속기 집합(CPU/GPU/NPU)만 지정하면 런타임이 위임·디스패치 자동 선택 | compute-bound, developer-time, postprocessing-cost | 3 |
| [`problem-class-algorithm-dispatch`](../ontology/techniques/problem-class-algorithm-dispatch.md) | 문제 유형(목적 수, 이산/연속)별 알고리즘 적용표 | algorithmic-complexity, developer-time, sample-efficiency | 3 |
| [`backend-priority-dispatch`](../ontology/techniques/backend-priority-dispatch.md) | 입력 조건(dtype·헤드 차원·바이어스·장치)을 각 백엔드가 not_supported_reasons 로 검사하고 우선순위 목록 첫 통과 백엔드 선택 | developer-time, tensor-core-underuse | 2 |
| [`cheap-model-budget-matching`](../ontology/techniques/cheap-model-budget-matching.md) | 예산에 맞춰 대리모델 종류 선택(작은 예산=RBF, 비싼 평가=Kriging) | algorithmic-complexity, wallclock-eval-cost | 2 |
| [`chunkwise-parallel-recurrence`](../ontology/techniques/chunkwise-parallel-recurrence.md) | 청크(BT) 마다 상태 h[BK,BV] 를 FP32 레지스터에 두고 h ← decay·h + K^T V 를 tl.dot 으로, 청크 경계 h 만 저장(BS 간격) | activation-memory, iteration-count, memory-roundtrip, tensor-core-underuse | 2 |
| [`coarse-probe-then-dense`](../ontology/techniques/coarse-probe-then-dense.md) | 받음각 1° 거친 스캔 후 최대점 주변만 0.25° 세밀 스캔 | algorithmic-complexity, wallclock-eval-cost | 2 |
| [`adaptive-mesh-refinement`](../ontology/techniques/adaptive-mesh-refinement.md) | 필요한 곳만 정밀화하는 적응 격자 | algorithmic-complexity, memory-capacity | 1 |
| [`algo-selection-optimize-vs-rootfind`](../ontology/techniques/algo-selection-optimize-vs-rootfind.md) | 정방계면 fsolve, 아니면 SLSQP 로 임무 풀이 선택 | iteration-count | 1 |
| [`algo-variant-per-size`](../ontology/techniques/algo-variant-per-size.md) | 메시지 크기·토폴로지별로 all-pair 패킷 / NVLS / rsag 파이프라인 / zero-copy 변형 커널을 따로 둠 | communication, latency-bound | 1 |
| [`associative-scan-linear-recurrence`](../ontology/techniques/associative-scan-linear-recurrence.md) | 선형 순환을 (a,b)∘(a',b') = (a'a, a'b + b') 결합 연산의 블록 병렬 스캔으로(cub::BlockScan WARP_SCANS) | iteration-count, latency-bound | 1 |
| [`batch-size-kernel-switch`](../ontology/techniques/batch-size-kernel-switch.md) | 배치가 작으면 압축 가중치에서 바로 matvec, 크면(학습·프리필) 한 번 역양자화 후 cuBLAS matmul 로 런타임 자동 전환 | compute-bound, memory-bandwidth | 1 |
| [`comm-steps-bytes-table`](../ontology/techniques/comm-steps-bytes-table.md) | 알고리즘마다 "통신 단계 수"와 "회선 위 바이트"를 표로 두고 망 특성(지연/대역폭)에 맞춰 선택 | communication, latency-bound | 1 |
| [`conv-algorithm-variants`](../ontology/techniques/conv-algorithm-variants.md) | 같은 층에 여러 구현(6중 루프, im2col+GEMM nn/nt/tn/tt, 채널 블록 직접, 간접 GEMM, Winograd F(2,2,3,3))을 두고 versions로 선택 | cache-miss, compute-bound | 1 |
| [`cpu-default-small-models`](../ontology/techniques/cpu-default-small-models.md) | 작은 모델은 CPU 가 가장 빠르다며 장치 기본값을 CPU 로(NNODELY_DEVICE=gpu 로 전환) | launch-overhead, pcie-transfer | 1 |
| [`cpu-for-small-mlp-policy`](../ontology/techniques/cpu-for-small-mlp-policy.md) | MLP 정책 온폴리시 학습은 CPU 권장(GPU 사용 시 경고) | launch-overhead, low-occupancy, pcie-transfer | 1 |
| [`delegate-to-native-library`](../ontology/techniques/delegate-to-native-library.md) | 비지배 정렬·하이퍼볼륨을 C 라이브러리(moocore)에 위임, 한도 밖만 자체 구현 | algorithmic-complexity, python-overhead | 1 |
| [`dense-output-root-search`](../ontology/techniques/dense-output-root-search.md) | 재적분 없이 조밀 출력 보간 위에서 1차원 최소화(Brent) | wallclock-eval-cost | 1 |
| [`edge-hash-adjacency`](../ontology/techniques/edge-hash-adjacency.md) | 정점 쌍 해시(KA·a+KB·b)로 인접 관계 O(N) 구성 | algorithmic-complexity | 1 |
| [`encoder-auto-selection-timeboxed`](../ontology/techniques/encoder-auto-selection-timeboxed.md) | 후보 인코딩을 시간 상한 안에서 시험해 최적 인코더 자동 선택 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`fast-multipole-interaction`](../ontology/techniques/fast-multipole-interaction.md) | N체 입자 상호작용을 FMM(p=4, ncrit=50, θ=0.4)으로 O(N) | algorithmic-complexity | 1 |
| [`fast-vs-complete-analyzer`](../ontology/techniques/fast-vs-complete-analyzer.md) | 정확한 분석기와 빠른 근사 분석기 두 가지(크기에 따라 선택) | algorithmic-complexity | 1 |
| [`fsal-reuse`](../ontology/techniques/fsal-reuse.md) | FSAL(마지막 단계 f를 다음 스텝 첫 단계로 재사용) | wallclock-eval-cost | 1 |
| [`golden-section-1d`](../ontology/techniques/golden-section-1d.md) | 1차원 황금분할 탐색 | iteration-count | 1 |
| [`gp-hedge-portfolio`](../ontology/techniques/gp-hedge-portfolio.md) | 여러 획득함수를 softmax 이득으로 고르는 포트폴리오 | sample-efficiency | 1 |
| [`grid-conv-for-irregular-tpu`](../ontology/techniques/grid-conv-for-irregular-tpu.md) | TPU에서는 입자를 복셀 칸(칸당 1개, 중심 오프셋 저장)에 넣고 이웃 변위를 (분리) 합성곱으로 계산 | tensor-core-underuse, uncoalesced-access | 1 |
| [`gumbel-sequential-halving-search`](../ontology/techniques/gumbel-sequential-halving-search.md) | 루트에서 Gumbel-top-k 후보를 뽑고 sequential halving 으로 시뮬레이션 배분 → 시뮬레이션 수가 적어도 정책 개선 | sample-efficiency, wallclock-eval-cost | 1 |
| [`halving-doubling-allreduce`](../ontology/techniques/halving-doubling-allreduce.md) | 재귀적 벡터 절반·거리 두 배(reduce-scatter) + 역순 all-gather 로 2·lg(P) 단계만에 all-reduce | communication, latency-bound | 1 |
| [`harmonic-balance-periodic`](../ontology/techniques/harmonic-balance-periodic.md) | 주기 정상 응답을 시간 전진 대신 조화균형(푸리에 계수)으로 풀이 | iteration-count | 1 |
| [`ipopt-options-tuning`](../ontology/techniques/ipopt-options-tuning.md) | IPOPT adaptive mu + fast_step_computation, 선택적 CasADi jit·expand | iteration-count, python-overhead | 1 |
| [`layernorm-pqn-no-replay`](../ontology/techniques/layernorm-pqn-no-replay.md) | 리플레이 버퍼·타깃망 없이 LayerNorm + Q(λ) + 다수 병렬 env 로 안정화한 PQN | memory-capacity, sample-efficiency | 1 |
| [`linear-state-space-exact-sim`](../ontology/techniques/linear-state-space-exact-sim.md) | 선형 구조계를 상태공간으로 바꿔 lsim(이산 정확해)로 적분 | iteration-count | 1 |
| [`mass-matrix-form-selection`](../ontology/techniques/mass-matrix-form-selection.md) | 전체 우변/전체 질량행렬/최소 질량행렬 세 형태 자동 판별, 수치 solve 는 numpy/scipy/사용자 함수 | algorithmic-complexity | 1 |
| [`mixed-integer-de-then-polish`](../ontology/techniques/mixed-integer-de-then-polish.md) | 혼합 정수 공간은 시드 넣은 차분진화 후 연속 변수만 국소 다듬기 | iteration-count | 1 |
| [`model-subset-selection`](../ontology/techniques/model-subset-selection.md) | 모델 부분집합 전수 탐색으로 최소 분산 조합 선택 | sample-efficiency | 1 |
| [`on-policy-distillation-cheaper-than-rl`](../ontology/techniques/on-policy-distillation-cheaper-than-rl.md) | 작은 모델은 RL 대신 큰 모델로부터 on-policy 증류 | sample-efficiency, wallclock-eval-cost | 1 |
| [`order-vs-stepsize-tradeoff`](../ontology/techniques/order-vs-stepsize-tradeoff.md) | 작업량=f 평가 수로 보고, 허용오차에서 h 를 최대로 하는 차수 선택(실무 3~9차) | iteration-count, wallclock-eval-cost | 1 |
| [`paired-explicit-rk`](../ontology/techniques/paired-explicit-rk.md) | 안정성 다항식 최적화로 만든 PERK(쌍 명시 RK) 다중률 적분 | iteration-count | 1 |
| [`pivoted-qr-greedy-selection`](../ontology/techniques/pivoted-qr-greedy-selection.md) | 열 피벗 QR 한 번으로 센서(행) 순위를 탐욕 선택 | algorithmic-complexity | 1 |
| [`point-octree-neighbor-query`](../ontology/techniques/point-octree-neighbor-query.md) | 점 옥트리로 삽입 후보 근접 거리 검사 | algorithmic-complexity | 1 |
| [`polyalgorithm-warm-retain`](../ontology/techniques/polyalgorithm-warm-retain.md) | 정적 튜플 폴리아고리즘 사다리로 고속 준뉴턴→강건 신뢰영역 순 에스컬레이션 및 성공 알고리즘 기억(retain_best) | iteration-count, wallclock-eval-cost | 1 |
| [`prune-then-einsum-contraction`](../ontology/techniques/prune-then-einsum-contraction.md) | 질의 전 무관 노드(barren)·증거 축소로 모델을 잘라낸 뒤, 변수 소거를 einsum 축약으로 바꿔 opt_einsum 탐욕 경로로 계산 | algorithmic-complexity, python-overhead | 1 |
| [`scalar-residual-bracketed-root`](../ontology/techniques/scalar-residual-bracketed-root.md) | 연립 유도계수 반복 대신 유입각 φ 1변수 잔차로 재정식화, 사분면 순서대로 괄호 찾고 Brent로 근 찾기(수렴 보장) | branch-divergence, correctness-risk, iteration-count | 1 |
| [`semicoarsening`](../ontology/techniques/semicoarsening.md) | 축마다 따로 반감하는 다중격자 조대화. 얇은 판도 면내 계층을 유지하고 벽돌 셀의 KE 를 다시 적분 | ill-conditioning, iteration-count | 1 |
| [`sequential-thresholded-least-squares`](../ontology/techniques/sequential-thresholded-least-squares.md) | 릿지 회귀 → 작은 계수 0 → 남은 열만 재회귀, 지지집합이 안 바뀌면 종료 | algorithmic-complexity, iteration-count | 1 |
| [`sorted-vocab-prefix-sharing`](../ontology/techniques/sorted-vocab-prefix-sharing.md) | 어휘를 사전순 정렬해 이전 토큰과의 최장 공통 접두사(LCP)만큼 파서 상태를 유지하고 다른 부분만 롤백·재매칭 | algorithmic-complexity, preprocessing-cost | 1 |
| [`spectral-poisson-fft`](../ontology/techniques/spectral-poisson-fft.md) | 주기/디리클레/노이만 경계에 FFT·DCT·DST로 포아송 직접 풀이 | algorithmic-complexity, iteration-count | 1 |
| [`strassen-cost-gated-recursion`](../ontology/techniques/strassen-cost-gated-recursion.md) | 메모리 읽기·쓰기 비용 모델로 이득일 때만 Strassen 한 단계 재귀 | compute-bound, memory-bandwidth | 1 |
| [`stratified-resampling`](../ontology/techniques/stratified-resampling.md) | 층화 재표집 | sample-efficiency | 1 |
| [`threshold-filter-radix-topk`](../ontology/techniques/threshold-filter-radix-topk.md) | 임계 T 이하는 버리고 초과만 후보 버퍼에 append, 버퍼가 k+B2 를 넘으면 radix select 로 k 개로 줄이고 T 갱신 — 입력은 정확히 한 번 연속 블록으로 읽고 추가 계산 기대값 O(k log(N/k)); 블록 순서를 무작위로 해 최악 입력 방지 | algorithmic-complexity, memory-bandwidth | 1 |
| [`two-stage-gradient-then-simplex`](../ontology/techniques/two-stage-gradient-then-simplex.md) | SLSQP(기울기) 후 그 해에서 Nelder-Mead(벌점) 다듬기 | ill-conditioning, iteration-count | 1 |
| [`winograd-tile-selection`](../ontology/techniques/winograd-tile-selection.md) | 채널 수·옵션에 따라 Winograd F(2,3)/F(4,3)/F(6,3)·im2col-GEMM·직접 합성곱 선택 | compute-bound, numerical-drift | 1 |

## problem-structure

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`decision-variable-scaling`](../ontology/techniques/decision-variable-scaling.md) | 파라미터를 초기값 크기로 나눈 무차원 공간에서 최적화(diff_step·경계도 같은 공간) | ill-conditioning, iteration-count | 4 |
| [`analytic-sparse-partials`](../ontology/techniques/analytic-sparse-partials.md) | 희소 편미분 패턴(rows/cols) 사전 선언 + 중복 인덱스 제거 | algorithmic-complexity, memory-capacity, wallclock-eval-cost | 2 |
| [`pem-kalman-residual-sysid`](../ontology/techniques/pem-kalman-residual-sysid.md) | 칼만 필터 혁신을 잔차로 쓰는 예측오차법(PEM) | iteration-count, numerical-drift, sample-efficiency | 2 |
| [`symmetry-in-kernel`](../ontology/techniques/symmetry-in-kernel.md) | 지면 효과·대칭을 거울 위치 평가로 처리(대칭 패널을 만들지 않음) | algorithmic-complexity, memory-capacity | 2 |
| [`active-set-species-pruning`](../ontology/techniques/active-set-species-pruning.md) | 몰분율이 임계(-log tolMoles) 아래인 미량종을 반복 중 계에서 제거해 행렬 축소 | algorithmic-complexity, ill-conditioning | 1 |
| [`acv-multifidelity-allocation`](../ontology/techniques/acv-multifidelity-allocation.md) | 근사 제어변량(ACV)·MLMC·MFMC — 모델 비용·공분산으로 고/저충실도 표본 수를 예산 하 분산 최소화로 배분 | sample-efficiency, wallclock-eval-cost | 1 |
| [`agglomerated-multipole-interaction`](../ontology/techniques/agglomerated-multipole-interaction.md) | 격자 응집 계층을 내려가며 충분히 먼 루프는 거친 레벨 하나로 영향 계산(AGMP) | algorithmic-complexity | 1 |
| [`algebraic-invariant-instead-of-search`](../ontology/techniques/algebraic-invariant-instead-of-search.md) | 바둑 활로(단수) 판정을 BFS 대신 '의사 활로 수·인덱스 합·인덱스 제곱합' 불변량 등식으로 | algorithmic-complexity, branch-divergence, iteration-count | 1 |
| [`biobjective-sorted-sweep`](../ontology/techniques/biobjective-sorted-sweep.md) | 2목적은 사전식 정렬 후 두 번째 목적 최소값 스윕으로 전선 배정 | algorithmic-complexity | 1 |
| [`block-triangular-decomposition`](../ontology/techniques/block-triangular-decomposition.md) | Dulmage-Mendelsohn·블록 삼각화로 방정식계를 강연결 성분으로 나눠 작은 블록부터 순차 풀이 | algorithmic-complexity, ill-conditioning | 1 |
| [`cholesky-gls-likelihood`](../ontology/techniques/cholesky-gls-likelihood.md) | 상관행렬 촐레스키 한 번 + 삼각 풀이·경제형 QR 로 축약 우도 계산, 조건수 검사 | algorithmic-complexity, ill-conditioning | 1 |
| [`compact-basis-design-space`](../ontology/techniques/compact-basis-design-space.md) | 전방 탐색으로 고른 소수 기준형상 가중합으로 설계공간 차원 축소 | iteration-count, sample-efficiency | 1 |
| [`compliance-regularization`](../ontology/techniques/compliance-regularization.md) | 강체 구속(질량 없는 막대)을 강성 있는 컴플라이언스로 바꿔 DAE 특이성 회피 | correctness-risk, ill-conditioning | 1 |
| [`compute-where-active`](../ontology/techniques/compute-where-active.md) | 와도가 있는 곳에만 계산 요소(라그랑주 입자) 배치 | algorithmic-complexity, memory-capacity | 1 |
| [`constant-kkt-prefactor`](../ontology/techniques/constant-kkt-prefactor.md) | KKT 행렬이 설계변수와 무관하면 설정 시 한 번 역행렬, 이후 matvec 한 번으로 내부 문제 풀이(뉴턴 0회) | algorithmic-complexity, iteration-count | 1 |
| [`decoupled-two-stage-trim`](../ontology/techniques/decoupled-two-stage-trim.md) | 종축 힘·모멘트 2x2 CppAD 뉴턴(1단계)과 추력 1D 이분 탐색(2단계)으로 트림 문제를 차원 분해 | ill-conditioning, iteration-count | 1 |
| [`dependency-tracked-cache`](../ontology/techniques/dependency-tracked-cache.md) | 계산 결과마다 out_of_date 플래그·serial 번호, 상류 변경 시 하류만 무효화(지연 재계산) | algorithmic-complexity | 1 |
| [`discrete-kernel-transform`](../ontology/techniques/discrete-kernel-transform.md) | 정수·범주 변수를 커널 안에서 반올림·원핫 변환 | sample-efficiency | 1 |
| [`equation-oriented-simultaneous-solve`](../ontology/techniques/equation-oriented-simultaneous-solve.md) | 중첩 반복 대신 방정식 전체 동시 풀이 | iteration-count, wallclock-eval-cost | 1 |
| [`error-indicator-adaptive-refinement`](../ontology/techniques/error-indicator-adaptive-refinement.md) | 유동 지표 × 셀 길이(V^(1/3))로 세분화 대상 선택 — 계산 자원을 필요한 곳에만 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`exact-hessian-injection-qp`](../ontology/techniques/exact-hessian-injection-qp.md) | 이차 목적·선형 제약이면 라그랑주 헤시안=2W를 직접 넣어 AD 스윕 없이 뉴턴 1회 수렴 | algorithmic-complexity, iteration-count | 1 |
| [`explicit-equality-flags`](../ontology/techniques/explicit-equality-flags.md) | 제약마다 등식 여부 리스트를 솔버에 넘겨 구조 감지 돕기 | developer-time | 1 |
| [`goal-oriented-adjoint-adaptation`](../ontology/techniques/goal-oriented-adjoint-adaptation.md) | 수반(adjoint) 기반 목표 지향 메시 적응(관심 출력 오차에 기여하는 곳만 세분화) | algorithmic-complexity | 1 |
| [`grammar-prior-action-masking`](../ontology/techniques/grammar-prior-action-masking.md) | 물리 단위·길이·중첩·관계 사전을 행동 확률 마스크로 적용해 무효 후보 생성 차단 | sample-efficiency, wallclock-eval-cost | 1 |
| [`greedy-balanced-bin-packing`](../ontology/techniques/greedy-balanced-bin-packing.md) | 무게 내림차순 정렬 후 '아직 자리가 남은 가장 가벼운 팩'에 넣는 개수 고정 탐욕 포장(LPT)으로 그룹→노드, 복제본→GPU 배치 | communication, load-imbalance | 1 |
| [`hard-constraint-reparam`](../ontology/techniques/hard-constraint-reparam.md) | 초기·경계조건을 출력 재매개화(u0 + (1-e^{-(t-t0)})·N)로 정확히 만족시켜 조건 손실 제거 | ill-conditioning, sample-efficiency | 1 |
| [`hierarchical-x-correction-imputation`](../ontology/techniques/hierarchical-x-correction-imputation.md) | 계층 설계벡터를 유효값으로 보정하고 비활성 변수 대체해 중복 평가 제거 | wallclock-eval-cost | 1 |
| [`hoist-geometry-invariant-aic`](../ontology/techniques/hoist-geometry-invariant-aic.md) | 형상이 고정이면 영향계수 행렬(AIC)을 조건 축에서 한 번만 계산하고, 우변만 조건마다 matvec | algorithmic-complexity, memory-capacity | 1 |
| [`imputation-ratio-encoding-metric`](../ontology/techniques/imputation-ratio-encoding-metric.md) | 설계벡터 낭비율(imputation ratio)·거리 상관으로 인코딩 품질 채점 | iteration-count, sample-efficiency | 1 |
| [`incremental-distance-update`](../ontology/techniques/incremental-distance-update.md) | 지역 탐색에서 바뀐 좌표만으로 거리 행렬 증분 갱신 | algorithmic-complexity | 1 |
| [`integer-epsilon-strict-bound`](../ontology/techniques/integer-epsilon-strict-bound.md) | 정수 목적의 강부등식을 ε=1 로 바꾸고 nadir+1 로 상한 | correctness-risk | 1 |
| [`kinematic-tree-sparsity`](../ontology/techniques/kinematic-tree-sparsity.md) | 운동학 트리 희소성(부모 배열·서브트리 크기)으로 관성행렬 분해·곱 비용 축소 | algorithmic-complexity | 1 |
| [`kronecker-ssm-factorisation`](../ontology/techniques/kronecker-ssm-factorisation.md) | 상태공간 공분산을 isotropic(스칼라×공유 행렬)·blockdiag(차원별 블록 vmap)·matfree 로 분해 | algorithmic-complexity, memory-capacity | 1 |
| [`ks-constraint-aggregation`](../ontology/techniques/ks-constraint-aggregation.md) | 다수 제약을 오버플로 안전 Kreisselmeier-Steinhauser 매끄러운 최대로 집계 | algorithmic-complexity, ill-conditioning | 1 |
| [`large-island-split-batching`](../ontology/techniques/large-island-split-batching.md) | 큰 섬의 제약을 물체를 공유하지 않는 split(색)들로 나누고, 원자 64비트 상태(split\|iteration\|item)를 fetch_add(배치 크기)로 받아 여러 스레드가 같은 섬을 반복 | algorithmic-complexity, load-imbalance, lock-contention | 1 |
| [`linear-constraint-separation`](../ontology/techniques/linear-constraint-separation.md) | 선형 제약을 사용자 함수에서 빼고 상수 야코비안으로 | wallclock-eval-cost | 1 |
| [`linear-problem-matrix-operator`](../ontology/techniques/linear-problem-matrix-operator.md) | 선형 PDE 는 du/dt=Au+b 를 미리 조립해 MatrixOperator 로(우변 함수 호출 제거) | algorithmic-complexity, python-overhead | 1 |
| [`mass-splitting-reference-count`](../ontology/techniques/mass-splitting-reference-count.md) | 물체가 활성 슬랩 몇 개에 참여하는지 비트맵 popc 로 세어 질량을 나눠(Jacobi식 평균) 병렬 갱신 | correctness-risk, iteration-count | 1 |
| [`min-discrete-dt-as-max-step`](../ontology/techniques/min-discrete-dt-as-max-step.md) | 이산 하위시스템 최소 dt 를 연속 적분기의 max_step 으로 | correctness-risk | 1 |
| [`minimum-snap-linear-solve`](../ontology/techniques/minimum-snap-linear-solve.md) | 구간 다항식(8계수) 경계조건을 선형계 A c = b 하나로 모아 최소 제곱으로 풀이 | algorithmic-complexity | 1 |
| [`minvo-hull-spline-constraints`](../ontology/techniques/minvo-hull-spline-constraints.md) | B-spline 제어점을 MINVO 기저로 바꿔 속도·가속도 제약을 볼록 껍질 꼭짓점 몇 개로 표현 | algorithmic-complexity | 1 |
| [`mirror-symmetry-panel-halving`](../ontology/techniques/mirror-symmetry-panel-halving.md) | X-Z 평면 대칭 경상(symmetric=True)으로 종축 해석 시 패널 수를 절반으로 줄여 AIC 조립 4배·LU 분해 8배 절감 | algorithmic-complexity, memory-capacity | 1 |
| [`multifidelity-sample-allocation`](../ontology/techniques/multifidelity-sample-allocation.md) | 모델 비용·상관으로 충실도별 표본 수를 최적 배분(MFMC 닫힌 꼴) | sample-efficiency, wallclock-eval-cost | 1 |
| [`num-nodes-diagonal-partials`](../ontology/techniques/num-nodes-diagonal-partials.md) | ODE 컴포넌트를 num_nodes 축으로 벡터화하고 부분미분을 rows=cols=arange(nn) 대각 희소로 선언 | algorithmic-complexity, python-overhead | 1 |
| [`partition-of-unity-localization`](../ontology/techniques/partition-of-unity-localization.md) | 전역 RBF 보간을 겹치는 지역 클러스터로 분할(분할단위) 후 가중 합성 | algorithmic-complexity, memory-capacity | 1 |
| [`patch-whitening-init`](../ontology/techniques/patch-whitening-init.md) | 첫 conv 를 훈련 이미지 패치 공분산의 고유분해로 초기화(±고유벡터/√λ)하고 가중치 고정 | sample-efficiency | 1 |
| [`per-island-parallel-solve`](../ontology/techniques/per-island-parallel-solve.md) | 접촉으로 연결된 섬(island)을 찾아 섬별로 제약 풀이를 스레드풀에 분배 | algorithmic-complexity, load-imbalance | 1 |
| [`pseudospectral-mission-discretization`](../ontology/techniques/pseudospectral-mission-discretization.md) | 체비쇼프 미분·적분 행렬로 구간 전체를 대수 방정식화 | algorithmic-complexity, iteration-count | 1 |
| [`qr-reorthonormalized-lyapunov`](../ontology/techniques/qr-reorthonormalized-lyapunov.md) | 접선 공간을 매 스텝 QR 로 재직교화하고 R 대각 로그 누적(리아푸노프 스펙트럼) | numerical-drift | 1 |
| [`recovery-traffic-spread-chain-placement`](../ontology/techniques/recovery-traffic-spread-chain-placement.md) | 체인 테이블을 균형 불완전 블록 설계(BIBD)로 짜 SSD 하나가 죽어도 그 읽기 트래픽이 나머지 모든 SSD에 1/(n-1)씩 퍼지게(정수계획으로 풂) | load-imbalance, straggler | 1 |
| [`reduced-element-space-newton`](../ontology/techniques/reduced-element-space-newton.md) | 기체 화학종 변수를 해석적으로 소거해 뉴턴 선형계 크기를 화학종 수(수백~2000+)에서 원소·활성 응축상 수(수~십수 개)로 축소하고 사전 할당 행렬 버퍼를 인플레이스 재사용 | algorithmic-complexity, memory-capacity | 1 |
| [`replicate-global-parameter-per-stage`](../ontology/techniques/replicate-global-parameter-per-stage.md) | 전역 변수(최종 시간 T)를 단계마다 복제하고 T_{k+1}=T_k 등식으로 묶기 | algorithmic-complexity | 1 |
| [`run-length-dedup-compute`](../ontology/techniques/run-length-dedup-compute.md) | 같은 필드점이 긴 연속 구간으로 반복되면 구간별로 한 번 계산 후 확장(4096 광선 이상, 평균 구간 64 이상) | algorithmic-complexity | 1 |
| [`scc-block-nonlinear-solve`](../ontology/techniques/scc-block-nonlinear-solve.md) | 비선형계를 강연결성분(SCC) 블록으로 쪼개 순차 풀이 | algorithmic-complexity, ill-conditioning | 1 |
| [`semilinear-split-codegen`](../ontology/techniques/semilinear-split-codegen.md) | RHS 를 선형 A·x + 2차 xᵀBx + 나머지 C 로 분해해 IMEX/분할 적분기에 넘김 | algorithmic-complexity | 1 |
| [`separable-fft-tridiagonal-poisson`](../ontology/techniques/separable-fft-tridiagonal-poisson.md) | 분리 가능한 Poisson 연산자를 수평 FFT + 수직 3중대각(Thomas, lax.scan)으로 직접 풀이 | ill-conditioning, iteration-count | 1 |
| [`separable-lowrank-covariance`](../ontology/techniques/separable-lowrank-covariance.md) | 대각(sep-CMA)·저랭크(VD/VkD) 공분산으로 선형 시간 | algorithmic-complexity, memory-capacity | 1 |
| [`sequential-variable-split`](../ontology/techniques/sequential-variable-split.md) | 표본 위치는 무작위 시험, 확률 가중만 최적화(순차) vs 공동 최적화 선택 | iteration-count | 1 |
| [`smooth-surrogate-functions`](../ontology/techniques/smooth-surrogate-functions.md) | max/min/abs 를 hardness 조절 softmax 류로 매끈하게 | ill-conditioning, iteration-count | 1 |
| [`sparse-jacobian-wrt`](../ontology/techniques/sparse-jacobian-wrt.md) | 제약별 의존 변수(wrt)와 고정 희소 패턴으로 야코비안 조립 | algorithmic-complexity, memory-capacity | 1 |
| [`sparse-partials-kron`](../ontology/techniques/sparse-partials-kron.md) | 미분 행렬 D 와 상태 크기 단위행렬의 크로네커 곱으로 결함(defect) 희소 Jacobian 상수 선언 | algorithmic-complexity, memory-capacity | 1 |
| [`sparse-variational-ode-compaction`](../ontology/techniques/sparse-variational-ode-compaction.md) | 상태천이행렬 Φ·B_d·C_d 의 구조적 비영 원소만 변분 방정식에 넣어 적분 | algorithmic-complexity, memory-bandwidth | 1 |
| [`spline-policy-parameterization`](../ontology/techniques/spline-policy-parameterization.md) | 제어열을 스플라인 knot(num_spline_points)으로 매개화해 탐색 차원 축소 | algorithmic-complexity, sample-efficiency | 1 |
| [`stagewise-variable-ordering-for-structure-detection`](../ontology/techniques/stagewise-variable-ordering-for-structure-detection.md) | 결정변수를 단계 순서(X_k, T_k, U_k)로 끼워 넣어 OCP 블록 구조를 자동 감지시키기 | algorithmic-complexity | 1 |
| [`steady-state-gain-precompute`](../ontology/techniques/steady-state-gain-precompute.md) | 정상상태 칼만 이득을 DARE로 한 번 풀어 고정 이득으로 사용 | algorithmic-complexity | 1 |
| [`structural-tearing-alias-elimination`](../ontology/techniques/structural-tearing-alias-elimination.md) | 구조 변환(별칭 제거·tearing·지표 축소)으로 미지수 수를 줄인 뒤 코드 생성 | algorithmic-complexity, iteration-count | 1 |
| [`structure-exploiting-gpu-modeler`](../ontology/techniques/structure-exploiting-gpu-modeler.md) | 반복되는 지지점 구조를 ExaModels 로 넘겨 모델·AD 시간 단축, MadNLPGPU 로 GPU 풀이 | python-overhead, wallclock-eval-cost | 1 |
| [`svd-identifiability-truncation`](../ontology/techniques/svd-identifiability-truncation.md) | Jacobian SVD 로 조건수·약식별 방향을 찾아 공분산을 잘라내고 경고 | correctness-risk, ill-conditioning | 1 |
| [`symbolic-lu-inlined`](../ontology/techniques/symbolic-lu-inlined.md) | 질량행렬 선형계 M x = F 를 기호 LU 로 풀어 C 코드에 펼침(매 스텝 수치 solve 제거) | algorithmic-complexity, python-overhead | 1 |
| [`symmetric-pair-flux-halving`](../ontology/techniques/symmetric-pair-flux-halving.md) | 대칭 2점 플럭스로 절반만 계산 + 대각 생략 | compute-bound | 1 |
| [`time-resolution-quantization`](../ontology/techniques/time-resolution-quantization.md) | 미래 자원 지도를 60 s 해상도로 양자화 | algorithmic-complexity | 1 |
| [`tlsq-denoising`](../ontology/techniques/tlsq-denoising.md) | 전체 최소제곱(TLSQ) 투영으로 잡음 편향 제거 | numerical-drift | 1 |
| [`tridiagonal-state-parametrization`](../ontology/techniques/tridiagonal-state-parametrization.md) | A 를 삼중대각(modal) 형태로 파라미터화해 변수 수 축소 | algorithmic-complexity, ill-conditioning | 1 |
| [`union-by-min-label`](../ontology/techniques/union-by-min-label.md) | 돌을 놓을 때 인접 아군 체인 id 들을 최소 id 로 한 번에 재라벨(증분 union) — 매 스텝 연결 성분 재계산 없음 | algorithmic-complexity, branch-divergence | 1 |
| [`unit-rhs-superposition`](../ontology/techniques/unit-rhs-superposition.md) | 단위 우변 6개만 풀고 비행 조건마다 선형 결합 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`weak-form-integration-by-parts`](../ontology/techniques/weak-form-integration-by-parts.md) | 시험함수 적분+부분적분으로 미분을 시험함수에 옮겨 잡음 데이터 미분 회피 | numerical-drift, sample-efficiency | 1 |

## gradient-based

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`adam-then-bfgs-polyalgorithm`](../ontology/techniques/adam-then-bfgs-polyalgorithm.md) | 결정론적 손실이면 Adam으로 거칠게 → BFGS로 마무리하는 폴리알고리즘 | ill-conditioning, iteration-count | 2 |
| [`adaptive-penalty-update`](../ontology/techniques/adaptive-penalty-update.md) | 벌점·로그/역 장벽(relaxed barrier) 손실로 제약을 미분 가능한 항으로 | correctness-risk, ill-conditioning, iteration-count | 2 |
| [`adjoint-gradient`](../ontology/techniques/adjoint-gradient.md) | 이산 adjoint 로 형상·운용 변수 기울기, 복소 단계 결과와 대조 | algorithmic-complexity, wallclock-eval-cost | 2 |
| [`analytic-gradient-for-scipy`](../ontology/techniques/analytic-gradient-for-scipy.md) | SSE 목적함수의 해석 기울기를 scipy minimize 에 제공 | iteration-count | 1 |
| [`batched-lbfgs-free-constants`](../ontology/techniques/batched-lbfgs-free-constants.md) | 후보 식의 자유 상수를 torch L-BFGS 소수 스텝·초저 허용오차로 맞춤 | iteration-count, wallclock-eval-cost | 1 |
| [`constant-opt-probability`](../ontology/techniques/constant-opt-probability.md) | 상수 최적화(BFGS, 8회, 재시작 2)를 매 반복이 아니라 확률 0.14 로만 | iteration-count, wallclock-eval-cost | 1 |
| [`gradient-guided-sampling`](../ontology/techniques/gradient-guided-sampling.md) | 확산 역과정 매 스텝 x0 예측에 제약 에너지 기울기를 적용(분류기 없는 재학습 불필요 조건화) | sample-efficiency | 1 |
| [`inplace-newton-fd-jacobian`](../ontology/techniques/inplace-newton-fd-jacobian.md) | 제자리 FD 야코비안 + LAPACK getrf!/getrs! + 백트래킹 뉴턴 | iteration-count | 1 |
| [`lm-unconstrained-first-qp-fallback`](../ontology/techniques/lm-unconstrained-first-qp-fallback.md) | LM 스텝은 촐레스키 무제약 먼저, 경계 위반 때만 웜스타트 QP | iteration-count, wallclock-eval-cost | 1 |
| [`multi-round-lbfgs-resample`](../ontology/techniques/multi-round-lbfgs-resample.md) | L-BFGS 예산을 여러 라운드로 쪼개 라운드마다 배치 재표집·이력 초기화 | iteration-count, memory-capacity | 1 |
| [`multistart-acq-optimization`](../ontology/techniques/multistart-acq-optimization.md) | 무작위 대량 표본 → 상위 시드에서 L-BFGS-B 다중 시작 | algorithmic-complexity, iteration-count | 1 |
| [`multistart-constant-fit`](../ontology/techniques/multistart-constant-fit.md) | 상수 최적화를 원래 값 1회 + 무작위 재시작 여러 번, 최고 점수 채택 | ill-conditioning, iteration-count | 1 |
| [`nonmonotone-linesearch`](../ontology/techniques/nonmonotone-linesearch.md) | 이동평균 기준 비단조 Armijo 선탐색 + 필터 선탐색 | iteration-count | 1 |
| [`nystrom-pcg-newton`](../ontology/techniques/nystrom-pcg-newton.md) | NNCG — 랜덤 Nyström 근사 헤시안 전처리 CG 로 뉴턴 방향 + Armijo 선탐색 | ill-conditioning, iteration-count | 1 |
| [`panoc-lbfgs-forward-backward`](../ontology/techniques/panoc-lbfgs-forward-backward.md) | 사영이 쉬운 제약 위에서 전진-후진 고정점 잔차에 L-BFGS 방향 + 선탐색(PANOC) | iteration-count | 1 |
| [`parallel-linesearch-rollouts`](../ontology/techniques/parallel-linesearch-rollouts.md) | iLQG 라인서치 스텝(로그 간격) 후보를 병렬 피드백 롤아웃으로 동시에 평가해 최선 선택 | iteration-count, wallclock-eval-cost | 1 |
| [`preconditioned-two-loop-center`](../ontology/techniques/preconditioned-two-loop-center.md) | Hessian 대각 전처리는 two-loop 의 중심(H0)에만 적용, 없으면 gamma 스케일 | ill-conditioning, iteration-count | 1 |
| [`reduced-newton-gibbs-minimization`](../ontology/techniques/reduced-newton-gibbs-minimization.md) | Gibbs 최소화를 원소 라그랑주 승수로 축약한 Newton(로그 변수·이완·대칭 linsolve)으로 풀이 | ill-conditioning, iteration-count | 1 |
| [`relative-curvature-guard`](../ontology/techniques/relative-curvature-guard.md) | L-BFGS 쌍 채택을 s·y > eps·\|s\|·\|y\| 상대 기준으로(절대·과격한 cautious 기준 폐기) | iteration-count, numerical-drift | 1 |
| [`scaled-bounded-newton-linesearch`](../ontology/techniques/scaled-bounded-newton-linesearch.md) | 잔차 스케일링·조건수(rcond) 검사·경계 클램핑 백트래킹 선탐색을 결합한 트림 뉴턴 풀이기 | ill-conditioning, iteration-count | 1 |
| [`screen-then-polish-multistart`](../ontology/techniques/screen-then-polish-multistart.md) | 넓게 표본→싼 목적값만으로 선별→상위 몇 개만 기울기 하강 | iteration-count, wallclock-eval-cost | 1 |
| [`self-scaled-quasi-newton`](../ontology/techniques/self-scaled-quasi-newton.md) | 자가 스케일 BFGS/Broyden(SSBFGS·SSBroyden) 밀집 역헤시안 + strong-Wolfe | ill-conditioning, iteration-count | 1 |
| [`smooth-max-min-approximation`](../ontology/techniques/smooth-max-min-approximation.md) | max/min을 매끄러운 근사로 바꿔 기울기 연속 | iteration-count | 1 |
| [`smooth-penalty-mellowmax`](../ontology/techniques/smooth-penalty-mellowmax.md) | 부등식 제약을 mellowmax로 매끄럽게 활성화하는 선형·이차 벌칙 | ill-conditioning | 1 |
| [`split-residual-jacobian-newton`](../ontology/techniques/split-residual-jacobian-newton.md) | 잔차와 야코비안 평가를 분리(SplitResidualJacobian)해 선탐색 기각·수렴 완료 시 야코비안 계산 생략 | wallclock-eval-cost | 1 |
| [`variable-projection-lm`](../ontology/techniques/variable-projection-lm.md) | 변수 투영(VarPro) + Levenberg–Marquardt 로 지수 피팅 | ill-conditioning, iteration-count | 1 |

## gradient-free

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`island-model-parallel-evolution`](../ontology/techniques/island-model-parallel-evolution.md) | 비동기 섬 모델 — 섬마다 독립 진화, 토폴로지 따라 이주(병렬성과 다양성을 동시에) | communication, load-imbalance, wallclock-eval-cost | 2 |
| [`fisher-information-experiment-design`](../ontology/techniques/fisher-information-experiment-design.md) | Fisher 정보 log det(D-최적)·trace(A-최적)를 차분진화로 최대화해 다음 시험 기동 설계 | sample-efficiency, wallclock-eval-cost | 1 |
| [`global-then-local-optimization`](../ontology/techniques/global-then-local-optimization.md) | 전역(DIRECT-L) 탐색 후 국소(BOBYQA) 다듬기 | iteration-count | 1 |
| [`inertia-schedule-profiles`](../ontology/techniques/inertia-schedule-profiles.md) | PSO 관성 계수 감소 일정(quick/exhaustive 프로파일) | iteration-count | 1 |
| [`interleaved-random-configs`](../ontology/techniques/interleaved-random-configs.md) | 대리모델 제안 사이에 무작위 설정을 확률적으로 끼워 넣기 | sample-efficiency | 1 |
| [`mirrored-sampling`](../ontology/techniques/mirrored-sampling.md) | 거울 표본(±z)으로 분산 감소 | sample-efficiency | 1 |
| [`restart-increasing-population`](../ontology/techniques/restart-increasing-population.md) | IPOP/BIPOP 재시작(인구 2배씩) | iteration-count | 1 |
| [`speculative-parallel-eval-cancel`](../ontology/techniques/speculative-parallel-eval-cancel.md) | 후보점 투기적 병렬 평가 + 불필요분 취소 + 값 캐시 | wallclock-eval-cost | 1 |
| [`spsa-single-perturbation-gradient`](../ontology/techniques/spsa-single-perturbation-gradient.md) | 차원과 무관하게 초구 위 무작위 방향 1개로 경사를 추정(평가 2회) | wallclock-eval-cost | 1 |
| [`tempered-smc-annealing`](../ontology/techniques/tempered-smc-annealing.md) | 적응 템퍼링(phi 0→1) SMC 로 우도를 점진 투입 | sample-efficiency | 1 |

## multi-objective

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`ensemble-acq-pareto-batch`](../ontology/techniques/ensemble-acq-pareto-batch.md) | 여러 획득함수를 다목적으로 두고 파레토에서 배치 제안 | wallclock-eval-cost | 1 |
| [`nsga2-dedup-front-cap`](../ontology/techniques/nsga2-dedup-front-cap.md) | NSGA-II 에서 설계벡터 중복 제거 후 정렬 + 1전선 점유 상한(기본 0.5 N_pop)으로 다양성 붕괴 방지 | sample-efficiency | 1 |
| [`nsga2-pareto`](../ontology/techniques/nsga2-pareto.md) | 혼합 이산 아키텍처 설계공간을 NSGA-II로 2목적(질량·고장률) 파레토 탐색 | sample-efficiency, wallclock-eval-cost | 1 |
| [`tolerance-dominance-filter`](../ontology/techniques/tolerance-dominance-filter.md) | atol 기반 지배 판정·정렬로 사실상 같은 해 제거 | correctness-risk, numerical-drift | 1 |

## surrogate-optimization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`candidate-subsampling-acquisition`](../ontology/techniques/candidate-subsampling-acquisition.md) | SMBO 획득함수는 전체 격자 대신 표본 후보(기본 random 1,000,000, max_sample_size)에서만 최대화 | algorithmic-complexity | 1 |
| [`cost-aware-adaptive-refinement`](../ontology/techniques/cost-aware-adaptive-refinement.md) | 희소격자 적응 세분 우선순위 = 잉여(surplus)/점당 비용 | wallclock-eval-cost | 1 |
| [`hidden-constraint-pov`](../ontology/techniques/hidden-constraint-pov.md) | 실패 평가(숨은 제약)를 분류기로 예측해 유효 확률로 획득 제약 | sample-efficiency, wallclock-eval-cost | 1 |
| [`log-scaled-cost-transform`](../ontology/techniques/log-scaled-cost-transform.md) | 비용을 [0,1] 선형 스케일 후 로그 변환해 대리모델 학습 | ill-conditioning | 1 |
| [`multi-fidelity-kriging`](../ontology/techniques/multi-fidelity-kriging.md) | 저충실도 표본 다수 + 고충실도 소수로 자기회귀 다충실도 크리깅(MFK) | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-archive-cap-clustering`](../ontology/techniques/surrogate-archive-cap-clustering.md) | O(n³) 대리모델 적합을 막기 위해 아카이브를 LHS 중심 군집으로 n_max_doe 개만 사용 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`surrogate-assisted-infill`](../ontology/techniques/surrogate-assisted-infill.md) | 진짜 평가 전에 대리모델 위에서 alpha 토너먼트·beta 세대 선행 탐색 | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-inner-generations`](../ontology/techniques/surrogate-inner-generations.md) | 대리 신경망 위에서 여러 세대를 먼저 진화시킨 뒤 실제 평가는 한 번만(NSGA-III ML) | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-rank-gate`](../ontology/techniques/surrogate-rank-gate.md) | 2차 대리모델 + Kendall τ 검사로 실제 평가 수 줄이기(lq-CMA-ES) | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-retrain-amortization`](../ontology/techniques/surrogate-retrain-amortization.md) | 대리모델 재학습을 N개 제안마다 한 번 | algorithmic-complexity | 1 |
| [`weak-greedy-error-estimator`](../ontology/techniques/weak-greedy-error-estimator.md) | 값싼 오차추정기로 훈련 집합 최대 오차 파라미터를 골라 기저 확장 | sample-efficiency, wallclock-eval-cost | 1 |

## hyperparameter-optimization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`space-filling-initial-design`](../ontology/techniques/space-filling-initial-design.md) | 첫 시행은 탐색 공간 중심, 이후 num_seed_trials 까지 준무작위 | sample-efficiency, wallclock-eval-cost | 3 |
| [`constant-liar-batch`](../ontology/techniques/constant-liar-batch.md) | 실행 중(RUNNING) 시행을 나쁜 값으로 간주해 병렬 워커가 같은 근처를 제안하지 않게(기본 켜짐) | sample-efficiency, wallclock-eval-cost | 2 |
| [`tpe-density-ratio-sampling`](../ontology/techniques/tpe-density-ratio-sampling.md) | hyperopt TPE 로 탐색기 하이퍼파라미터 자체를 튜닝하는 스크립트 | developer-time, sample-efficiency, wallclock-eval-cost | 2 |
| [`vmap-over-seeds-hparams`](../ontology/techniques/vmap-over-seeds-hparams.md) | 학습률·γ 등을 pytree_node=True 필드로 두고 seed×하이퍼파라미터 이중 vmap | gpu-idle, low-occupancy, recompilation, wallclock-eval-cost | 2 |
| [`amortize-model-selection`](../ontology/techniques/amortize-model-selection.md) | 모델 선택(교차검증 격자)은 끄거나 k 세대마다만 | wallclock-eval-cost | 1 |
| [`async-successive-halving-pruning`](../ontology/techniques/async-successive-halving-pruning.md) | 비동기 연속 반감(ASHA) — 단계(rung) 도달 시 그때까지 완료된 경쟁자 중 상위 1/η 이면 승격, 아니면 즉시 중단(동기 대기 없음) | gpu-idle, straggler, wallclock-eval-cost | 1 |
| [`batch-size-token-warmup`](../ontology/techniques/batch-size-token-warmup.md) | 배치를 첫 500B 토큰 동안 16M→64M 토큰으로 증가 | sample-efficiency | 1 |
| [`bayesian-autotune-comm-params`](../ontology/techniques/bayesian-autotune-comm-params.md) | 퓨전 임계값(0~64MB)·주기(1~100ms)를 처리량(바이트/초) 중앙값 점수로 베이지안 최적화 | communication, developer-time | 1 |
| [`heartbeat-zombie-trial-recovery`](../ontology/techniques/heartbeat-zombie-trial-recovery.md) | 시행별 heartbeat 스레드 — 끊긴 시행을 FAIL 로 바꿔 재시도·샘플링 왜곡 방지 | correctness-risk | 1 |
| [`latency-gated-model-size-search`](../ontology/techniques/latency-gated-model-size-search.md) | MLP 깊이 먼저·너비 나중 제한 탐색, 1 CPU 스레드 p99<50 ms·max<100 ms 를 통과한 크기만 후보, 보류 시드로 평가 | tail-latency, wallclock-eval-cost | 1 |
| [`learning-curve-percentile-early-stopping`](../ontology/techniques/learning-curve-percentile-early-stopping.md) | 학습곡선 백분위 조기 종료 — min_progression·min_curves 충족 후 같은 진행도에서 하위 p% 시행 중단, patience 창·상위 보호 | gpu-idle, wallclock-eval-cost | 1 |
| [`log-reparam-search-space`](../ontology/techniques/log-reparam-search-space.md) | γ·GAE λ 는 1-γ 를 로그 균등으로, n_steps·batch_size 는 2의 거듭제곱 지수로 탐색 | sample-efficiency | 1 |
| [`lora-lr-scaling-rule`](../ontology/techniques/lora-lr-scaling-rule.md) | LoRA 최적 LR ≈ 전체 미세조정의 10배(적합값 9.8), 모델 간에는 보정표 비율로 이전(transfer_lr) | developer-time, sample-efficiency | 1 |
| [`median-stopping-pruner`](../ontology/techniques/median-stopping-pruner.md) | 같은 스텝의 이전 시행 중간값보다 나쁘면 중단(Median/Percentile), 문제 인스턴스 평균 최적화엔 Wilcoxon 부호순위 검정 프루너 | wallclock-eval-cost | 1 |
| [`multi-fidelity-successive-halving`](../ontology/techniques/multi-fidelity-successive-halving.md) | 연속 반감(SH)·Hyperband로 적은 예산에서 대부분 탈락 | sample-efficiency, wallclock-eval-cost | 1 |
| [`multi-round-increasing-step-tuning`](../ontology/techniques/multi-round-increasing-step-tuning.md) | 계산 제약일 때 라운드1은 실제 길이의 ~10% 짧은 시도로 넓게, 라운드2는 좋은 점 몇 개만 실제 길이로 | wallclock-eval-cost | 1 |
| [`mup-width-hparam-transfer`](../ontology/techniques/mup-width-hparam-transfer.md) | μP — 폭 배수(width_mult)로 행렬 lr 을 1/폭, 출력층 입력을 1/폭, 어텐션 1/d 로 보정해 작은 모델 HPO 결과를 큰 모델에 이식 | developer-time, wallclock-eval-cost | 1 |
| [`optuna-pruned-hpo`](../ontology/techniques/optuna-pruned-hpo.md) | Optuna TPE(multivariate) + Median/SuccessiveHalving 가지치기, 학습 중 주기 평가로 나쁜 시도 조기 중단 | sample-efficiency, wallclock-eval-cost | 1 |
| [`population-based-training`](../ontology/techniques/population-based-training.md) | ray tune PBT 로 Dyna 학습 하이퍼파라미터를 학습 중 탐색 | wallclock-eval-cost | 1 |
| [`quasi-random-exploration-search`](../ontology/techniques/quasi-random-exploration-search.md) | 탐색 단계에선 베이지안 최적화 대신 준무작위(저불일치) 탐색 — 적응성이 없어 병렬·사후 분석·탐색 공간 재정의에 유리 | developer-time, wallclock-eval-cost | 1 |
| [`racing-intensification`](../ontology/techniques/racing-intensification.md) | 경주(racing) — 도전자를 N=1,2,4… 인스턴스/시드로 두 배씩 늘리며 incumbent와 비교 | measurement-error, wallclock-eval-cost | 1 |

## warm-start-continuation

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`solver-warm-start`](../ontology/techniques/solver-warm-start.md) | 장벽 초기값 mu_init 을 낮춰 좋은 초기 추정에서 출발 | iteration-count, tail-latency | 13 |
| [`shifted-warm-start-mpc`](../ontology/techniques/shifted-warm-start-mpc.md) | 이전 해를 한 칸 밀어 다음 MPC 풀이 초기값으로 | iteration-count, sample-efficiency, tail-latency, wallclock-eval-cost | 6 |
| [`warm-start-hpo-from-previous-trials`](../ontology/techniques/warm-start-hpo-from-previous-trials.md) | 이전 연구(study) 데이터로 사전 GP 를 학습하고 현재 연구는 잔차를 학습(전이학습) | sample-efficiency, wallclock-eval-cost | 4 |
| [`multistart-lhs-hyperparam`](../ontology/techniques/multistart-lhs-hyperparam.md) | 하이퍼파라미터 최적화를 LHS 다중 시작(n_start)·실패 시 최고 기록 복귀 | ill-conditioning, iteration-count, sample-efficiency | 2 |
| [`neighbor-solution-warm-start`](../ontology/techniques/neighbor-solution-warm-start.md) | 이전 탐색 데이터(DataFrame)로 캐시·SMBO 학습 데이터를 웜스타트 | iteration-count, sample-efficiency | 2 |
| [`phase-restart-checkpointing`](../ontology/techniques/phase-restart-checkpointing.md) | 케이스를 단계(phase)로 나눠 단계 끝마다 재시작 가능, 정지 파일로 단계 경계에서 안전 중단, 재실행 가능 단계 검사 | wallclock-eval-cost | 2 |
| [`adaptive-step-continuation`](../ontology/techniques/adaptive-step-continuation.md) | 갱신 크기 기반 적응 Δt·파라미터 임베딩(성공 ×1.2, 실패 ×0.5), Newton 감쇠 1.0에서 ×1.2 성장 | ill-conditioning, iteration-count | 1 |
| [`analytic-initial-guess`](../ontology/techniques/analytic-initial-guess.md) | 진공(무항력) 해석해로 초기값 → LM 소수 반복 | iteration-count | 1 |
| [`arc-length-continuation`](../ontology/techniques/arc-length-continuation.md) | 원통형/지라섹 호장 연속법 + 판별식 음수 시 호장 반감 | correctness-risk, iteration-count | 1 |
| [`as-rti-advanced-step`](../ontology/techniques/as-rti-advanced-step.md) | AS-RTI — 예측 상태로 준비 단계에서 레벨 A~D(선형계 재사용~완전 반복)만큼 추가 반복 | iteration-count, tail-latency | 1 |
| [`bagging-warm-start-parallel`](../ontology/techniques/bagging-warm-start-parallel.md) | BOP-DMD 부트스트랩 시도를 초기 해로 warm start, Dask 로 병렬 | iteration-count, wallclock-eval-cost | 1 |
| [`bitwise-key-factor-reuse`](../ontology/techniques/bitwise-key-factor-reuse.md) | QP 헤시안의 패턴과 값을 to_bits 로 완전 비교해 같으면 Cholesky 분해를 재사용하고, 회전 전 역행렬은 호출 간 재사용이 확인된 뒤에만 캐시로 승격 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`coarse-solve-then-refine-restart`](../ontology/techniques/coarse-solve-then-refine-restart.md) | 거친 메시 1차 풀이 → 장(field) 매핑 → 세분화 → 재스냅 후 2차 풀이 | iteration-count, wallclock-eval-cost | 1 |
| [`coarse-to-fine-warm-start`](../ontology/techniques/coarse-to-fine-warm-start.md) | 격자 세분 반복마다 이전 해를 새 격자로 보간해 초기값(재풀이) | iteration-count | 1 |
| [`complexity-continuation-schedule`](../ontology/techniques/complexity-continuation-schedule.md) | 메시 복잡도를 단계별로 고정→점진 전이(2배)하는 연속법 일정 | correctness-risk, iteration-count | 1 |
| [`contact-warm-start`](../ontology/techniques/contact-warm-start.md) | 이전 프레임 접촉 임펄스로 웜스타트 + 바이어스 없는 완화 패스 | iteration-count | 1 |
| [`dynamically-consistent-cold-guess`](../ontology/techniques/dynamically-consistent-cold-guess.md) | 냉시작 추정은 직선 보간보다 '제자리 정지'(동역학적으로 일관된) 궤적 | correctness-risk, iteration-count | 1 |
| [`elliptic-initial-guess`](../ontology/techniques/elliptic-initial-guess.md) | 타원 순환 분포로 초기값 | iteration-count | 1 |
| [`feasibility-driven-multiple-shooting`](../ontology/techniques/feasibility-driven-multiple-shooting.md) | 다중 사격 갭을 남긴 채 시작해 선탐색으로 갭과 비용을 함께 줄이는 FDDP(+ 스레드 수 기반 하이브리드 사격 구간) | ill-conditioning, iteration-count | 1 |
| [`first-step-normalization`](../ontology/techniques/first-step-normalization.md) | 곡률 정보 없는 첫 스텝은 1/\|d\|, 이후는 alpha=1 로 시작 | iteration-count, wallclock-eval-cost | 1 |
| [`freeze-variables-as-parameters`](../ontology/techniques/freeze-variables-as-parameters.md) | 변수 범주 동결을 파라미터로 — 재구성 없이 값만 교체 | developer-time, recompilation | 1 |
| [`history-hotstart-replay`](../ontology/techniques/history-hotstart-replay.md) | 이력 파일로 핫스타트 — 이전 실행의 평가를 순서대로 재생 | wallclock-eval-cost | 1 |
| [`hotstart-coldstart-freshstart-api`](../ontology/techniques/hotstart-coldstart-freshstart-api.md) | 생성 C API 에 hotstart/coldstart/freshstart 세 가지 초기화 경로 | iteration-count | 1 |
| [`incremental-persistent-update`](../ontology/techniques/incremental-persistent-update.md) | 영속 솔버 인터페이스가 추가·삭제·변경된 제약/변수/파라미터만 솔버에 반영(검사 항목별 끄기 옵션) | serialization, wallclock-eval-cost | 1 |
| [`krylov-subspace-recycling`](../ontology/techniques/krylov-subspace-recycling.md) | FGCRODR로 재시작 사이 조화 Ritz 벡터 부분공간을 재활용(deflation) | iteration-count | 1 |
| [`lagged-term-extrapolation`](../ontology/techniques/lagged-term-extrapolation.md) | 과도 해석에서 플럭스·점성 등 지연 항을 CN 이면 이전 두 스텝에서 외삽해 비선형 반복 대신 사용 | iteration-count | 1 |
| [`lhs-initial-guess-screening`](../ontology/techniques/lhs-initial-guess-screening.md) | 라틴 하이퍼큐브 표본 중 잔차가 가장 작은 것을 초기값으로 | correctness-risk, iteration-count | 1 |
| [`load-continuation-step-halving`](../ontology/techniques/load-continuation-step-halving.md) | 하중 계수 σ를 0→1로 올리는 연속법, 수렴 실패 시 스텝 반감·이전 상태 복원, 최소 스텝에서 정지 | correctness-risk, iteration-count | 1 |
| [`miqp-warm-start`](../ontology/techniques/miqp-warm-start.md) | 혼합정수 최적 부분집합 선택(MIOSR)을 이전 계수로 웜스타트 | iteration-count | 1 |
| [`ml-warm-start-solver`](../ontology/techniques/ml-warm-start-solver.md) | ML 대리모델 예측을 포텐셜 유동과 섞어 고충실도 솔버 초기값으로(하이브리드 초기화) | iteration-count | 1 |
| [`nominal-snapshot-fork`](../ontology/techniques/nominal-snapshot-fork.md) | 단계형 실행 - 공칭 시나리오를 한 번 돌리며 고장 주입 시각(ctimes)마다 모델 사본을 저장하고, 각 고장 시나리오는 t=0 이 아니라 해당 시각 사본에서 시작 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`param-sweep-warm-start`](../ontology/techniques/param-sweep-warm-start.md) | 파라미터 스윕에서 직전 해로 다음 풀이 웜스타트(연속법) | iteration-count | 1 |
| [`persistent-backend-parameter-update`](../ontology/techniques/persistent-backend-parameter-update.md) | 재풀이 시 모델·솔버를 재구성하지 않고 MOI.Parameter 값만 갱신(지속 백엔드) | recompilation, wallclock-eval-cost | 1 |
| [`persistent-subproblem-modify-rhs`](../ontology/techniques/persistent-subproblem-modify-rhs.md) | 부분문제 제약을 한 번만 추가하고 우변만 바꿔 재사용 | iteration-count, wallclock-eval-cost | 1 |
| [`physics-informed-initial-guess`](../ontology/techniques/physics-informed-initial-guess.md) | 반복 해법 초기값을 하중 방향 선형 온도 분포 i/(len_x-1) 로(주기 섭동 문제는 0) | iteration-count | 1 |
| [`picard-then-newton`](../ontology/techniques/picard-then-newton.md) | Picard 몇 번 후 Newton 으로 전환 + 완화 계수 스케줄 | ill-conditioning, iteration-count | 1 |
| [`preconditioner-reuse-rebuild-threshold`](../ontology/techniques/preconditioner-reuse-rebuild-threshold.md) | AMG 계층을 재사용하다 반복 수가 문턱을 넘으면 재구축 | algorithmic-complexity, iteration-count | 1 |
| [`quasi-newton-coupling-reuse`](../ontology/techniques/quasi-newton-coupling-reuse.md) | 고정점 결합 반복을 IQN-ILS 준뉴턴 + 과거 시간창 열 재사용 + QR 필터로 가속 | ill-conditioning, iteration-count | 1 |
| [`scoped-bitexact-run-memo`](../ontology/techniques/scoped-bitexact-run-memo.md) | 한 편집 해법 범위 안에서만 LM 실행을 읽는 모든 입력(스케치·배치·값·시작점 비트·반복 상한)의 해시로 기억, 최대 512 개, 범위 끝(패닉 포함)에 전부 잊음 | iteration-count, wallclock-eval-cost | 1 |
| [`search-direction-heuristic`](../ontology/techniques/search-direction-heuristic.md) | 운전 조건(Vx, Vy 부호)에 따라 사분면 탐색 순서·괄호 탐색 방향을 바꿔 첫 사분면에서 근을 찾게 함 | iteration-count | 1 |
| [`skip-rebuild-when-unchanged`](../ontology/techniques/skip-rebuild-when-unchanged.md) | 메쉬 불변·위상 유지 스텝은 재구축 생략, 셋업 재사용 | algorithmic-complexity | 1 |
| [`solver-cache-reinit`](../ontology/techniques/solver-cache-reinit.md) | init으로 만든 솔버 캐시를 reinit!(u0, p, 경계)로 재사용해 반복 풀이·웜스타트 | iteration-count, python-overhead | 1 |
| [`subspace-warm-start-pem`](../ontology/techniques/subspace-warm-start-pem.md) | 부분공간 식별(N4SID) 해를 PEM 비선형 최적화 초기값으로 | ill-conditioning, iteration-count | 1 |
| [`time-window-marching`](../ontology/techniques/time-window-marching.md) | 시간 영역을 창으로 나눠 순차 학습, 앞 창 끝 예측을 다음 창 초기조건으로 | ill-conditioning, iteration-count | 1 |
| [`warm-start-center-sample`](../ontology/techniques/warm-start-center-sample.md) | 근접 샘플 병렬 평가 시 중심 샘플 해로 나머지 웜스타트, skip 메커니즘으로 공통 계산 재사용 | iteration-count | 1 |
| [`warm-start-seed-rollback`](../ontology/techniques/warm-start-seed-rollback.md) | EqSolution 워크스페이스와 마지막 수렴 시드(온도·몰수·활성 응축상)를 스윕 간 재사용하고 비수렴 시 안전 시드로 자동 롤백 | iteration-count, wallclock-eval-cost | 1 |
| [`warm-started-continuation-sweep`](../ontology/techniques/warm-started-continuation-sweep.md) | T2 양력계수 스윕에서 직전 수렴 받음각을 초기 추정으로 재사용하고 최초 실패 시 냉시동 재시도 없이 경계 구간만 세분화 | iteration-count, wallclock-eval-cost | 1 |

## convergence-control

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`objective-based-convergence`](../ontology/techniques/objective-based-convergence.md) | 힘 잔차·변위 증분·반복 상한 3중 수렴 판정 | iteration-count, wallclock-eval-cost | 6 |
| [`failed-eval-penalty-value`](../ontology/techniques/failed-eval-penalty-value.md) | 실패·비물리 결과는 목적값 0 으로 처리 | correctness-risk, wallclock-eval-cost | 4 |
| [`anderson-acceleration`](../ontology/techniques/anderson-acceleration.md) | 대수 루프 닫는 연결(ConnectionBooster)에만 Anderson 가속 고정점 반복 | iteration-count | 2 |
| [`layered-termination-criteria`](../ontology/techniques/layered-termination-criteria.md) | 다중 종료 조건(tolfun·tolx·정체·조건수·발산·timeout) | iteration-count, wallclock-eval-cost | 2 |
| [`optimal-hard-threshold-rank`](../ontology/techniques/optimal-hard-threshold-rank.md) | SVHT(Gavish–Donoho)로 SVD 랭크 자동 결정 | algorithmic-complexity | 2 |
| [`pi-step-controller`](../ontology/techniques/pi-step-controller.md) | 시간 클리핑 PI 스텝 크기 제어기(safety 0.95, factor 0.2~10, 지수 0.3/0.4) | iteration-count | 2 |
| [`polar-express-per-iteration-coefficients`](../ontology/techniques/polar-express-per-iteration-coefficients.md) | 반복마다 다른 최적 다항 계수(Polar Express)로 같은 반복 수에서 더 정확한 직교화 | iteration-count | 2 |
| [`acceptance-ratio-trust-region-autotune`](../ontology/techniques/acceptance-ratio-trust-region-autotune.md) | 실제/예측 감소 비율 4구간으로 근접(trust-region) 가중치를 순수 함수로 자동 조정 | iteration-count | 1 |
| [`adaptive-proposal-scaling`](../ontology/techniques/adaptive-proposal-scaling.md) | 수락률에 따라 제안 공분산 자동 조정 | sample-efficiency | 1 |
| [`adaptive-tempering-ess-bisection`](../ontology/techniques/adaptive-tempering-ess-bisection.md) | ESS 목표로 다음 템퍼링 지수를 이분법 선택 | iteration-count, sample-efficiency | 1 |
| [`alm-penalty-tolerance-schedule`](../ontology/techniques/alm-penalty-tolerance-schedule.md) | 증강 라그랑지안/페널티 외부 루프 — 페널티 ×5 증가, 내부 허용오차 ε←max(ε, βε) 점진 강화 | iteration-count | 1 |
| [`bcl-tolerance-schedule`](../ontology/techniques/bcl-tolerance-schedule.md) | 증강 라그랑지안 외부 루프의 BCL식 허용오차·벌점 스케줄 | iteration-count | 1 |
| [`bounded-search-budget`](../ontology/techniques/bounded-search-budget.md) | 한 주기 검사 작업 수·시간 상한(bf_max_job_test=500, bf_max_time) | algorithmic-complexity, tail-latency | 1 |
| [`compute-budget-profile-ladder`](../ontology/techniques/compute-budget-profile-ladder.md) | 계획 시간이 예산을 넘으면 더 가벼운 후보 수 프로필로 내리고, 예산 45 % 미만이면 다시 올리는 적응형 MPC 부하 조절 | tail-latency | 1 |
| [`converged-quantity-triggered-refinement`](../ontology/techniques/converged-quantity-triggered-refinement.md) | 관심 출력(CD·CL 등)이 직전 2단계 대비 상대 1 % 안에 들면 다음 해상도로(최대 단계 수 상한) | iteration-count, wallclock-eval-cost | 1 |
| [`defect-and-change-tolerance`](../ontology/techniques/defect-and-change-tolerance.md) | 잔차·해 변화 두 기준 동시 종료 판정 | iteration-count | 1 |
| [`early-stop-condition`](../ontology/techniques/early-stop-condition.md) | 손실·복잡도 조건식(사용자 줄리아 함수)으로 조기 종료, timeout·max_evals 예산 | wallclock-eval-cost | 1 |
| [`eisenstat-walker-inexact-newton`](../ontology/techniques/eisenstat-walker-inexact-newton.md) | Eisenstat-Walker forcing term으로 비선형 잔차 크기에 맞춰 Krylov 선형풀이 허용오차를 적응 완화 | iteration-count, wallclock-eval-cost | 1 |
| [`embedded-rk-fsal-dense`](../ontology/techniques/embedded-rk-fsal-dense.md) | Dormand–Prince 임베디드 오차 + FSAL + 조밀 출력 | iteration-count, wallclock-eval-cost | 1 |
| [`eval-budget-domain-error`](../ontology/techniques/eval-budget-domain-error.md) | 평가 예산·정의역 오류를 명시적 예외로 처리 | correctness-risk, wallclock-eval-cost | 1 |
| [`eval-budget-sampler-selection`](../ontology/techniques/eval-budget-sampler-selection.md) | 시간 예산·평가 횟수 예산에 따라 샘플러 종류를 바꿈 | wallclock-eval-cost | 1 |
| [`event-root-finding`](../ontology/techniques/event-root-finding.md) | 이벤트 함수 부호 변화 감지 후 brentq 로 정확한 불연속 시점 탐색 | correctness-risk | 1 |
| [`exploration-decay-schedule`](../ontology/techniques/exploration-decay-schedule.md) | UCB kappa·EI xi 탐색 계수 감쇠 | sample-efficiency | 1 |
| [`f32-noise-aware-tolerance`](../ontology/techniques/f32-noise-aware-tolerance.md) | fp32 잡음 바닥(_ALPHA_NOISE_EPS × \|q1\|)을 수렴 허용오차에 반영해 도달 불가능한 gtol 로 헛반복하지 않기 | iteration-count, numerical-drift | 1 |
| [`gradient-history-step-adapt`](../ontology/techniques/gradient-history-step-adapt.md) | 연속 경사 방향이 같으면 스텝 ×1.25, 뒤집히면 ÷1.15 | iteration-count | 1 |
| [`gradient-projection-correction`](../ontology/techniques/gradient-projection-correction.md) | 추론 후 제약 위반 에너지의 기울기로 몇 스텝 투영 보정 | correctness-risk | 1 |
| [`hp-mesh-refinement`](../ontology/techniques/hp-mesh-refinement.md) | 구간 중점 잔차 기반 hp 적응 격자 세분 (직교 배치) | iteration-count | 1 |
| [`instability-fix-ladder`](../ontology/techniques/instability-fix-ladder.md) | 불안정 처방 순서 — lr 을 5~10배 키워 불안정 확인 → warmup(초기) → gradient clipping → 옵티마이저 변경 → pre-norm·잔차 0 초기화 → 마지막에 lr 낮추기 | iteration-count, numerical-drift | 1 |
| [`jacobian-column-equilibration`](../ontology/techniques/jacobian-column-equilibration.md) | 야코비안 열 노름으로 수치 좌표 평형화(단조 감소 계수) | ill-conditioning, iteration-count | 1 |
| [`levenberg-regularization-schedule`](../ontology/techniques/levenberg-regularization-schedule.md) | 정규화 μ를 스텝 길이에 따라 ×10 증가 / ÷5 감소 | ill-conditioning, iteration-count | 1 |
| [`limit-solve-time`](../ontology/techniques/limit-solve-time.md) | 솔버 최대 시간을 샘플 주기 Ts 로 제한 | tail-latency | 1 |
| [`lipschitz-backtracking-step`](../ontology/techniques/lipschitz-backtracking-step.md) | 국소 Lipschitz 추정으로 초기 γ, 하강 조건 위반 시 L×2·γ÷2 백트래킹 | ill-conditioning, iteration-count | 1 |
| [`log-space-damped-newton`](../ontology/techniques/log-space-damped-newton.md) | 몰수·온도를 로그 공간에서 갱신하고 주성분·미량종 변동 상한으로 해석적 감쇠 계수 lambda를 산출해 선탐색 재평가 없이 양수성 보장 | ill-conditioning, iteration-count | 1 |
| [`lr-sweep-max-steps-estimate`](../ontology/techniques/lr-sweep-max-steps-estimate.md) | 상수 lr 그리드 스윕에서 가장 빨리 훈련셋을 '완벽히 맞춘' 시도의 스텝 수를 max_train_steps 초기값으로 | iteration-count, wallclock-eval-cost | 1 |
| [`lr-warmup-weighted-averaging`](../ontology/techniques/lr-warmup-weighted-averaging.md) | 평균 가중치를 (k+1)^r · lr_max^p 로 — 워밍업 초기 반복의 평균 기여를 줄임 | sample-efficiency | 1 |
| [`multi-criteria-adaptive-dt`](../ontology/techniques/multi-criteria-adaptive-dt.md) | 물리 한계 여러 개의 최솟값으로 dt 고르기 | iteration-count, numerical-drift | 1 |
| [`multi-solver-multi-guess-fallback`](../ontology/techniques/multi-solver-multi-guess-fallback.md) | 초기값 여러 개 x 풀이기 여러 개 순차 재시도 | correctness-risk, iteration-count | 1 |
| [`noisy-solver-fd-trim-settings`](../ontology/techniques/noisy-solver-fd-trim-settings.md) | 반복 CFD 와 결합된 트림은 FD 스텝을 크게(epsfcn 1e-3, 신호 대 잡음), 허용오차를 느슨히(xtol 1e-3, 잔차 누적), 첫 스텝을 작게(factor 0.1) | iteration-count, numerical-drift, wallclock-eval-cost | 1 |
| [`nonfinite-guard-early-return`](../ontology/techniques/nonfinite-guard-early-return.md) | NaN/Inf 에 도달하면 마지막 유한 상태 반환해 무한 반복 방지 | correctness-risk, iteration-count | 1 |
| [`nonfinite-update-skip`](../ontology/techniques/nonfinite-update-skip.md) | skip_not_finite/skip_large_updates — NaN·Inf·거대 업데이트를 장치 안 불리언으로 판정해 해당 스텝만 건너뜀 | host-sync, numerical-drift | 1 |
| [`partial-convergence-acceptance`](../ontology/techniques/partial-convergence-acceptance.md) | 최대 반복에서 잔차 대부분이 공력 상태에 있으면 부분 수렴으로 인정하고 진행(선택) | tail-latency | 1 |
| [`perturbed-retry-on-nonconvergence`](../ontology/techniques/perturbed-retry-on-nonconvergence.md) | 미수렴 점을 Re 1% 낮춰 재시도, 이상치 검출 | correctness-risk, iteration-count | 1 |
| [`ph-adaptive-grid-refinement`](../ontology/techniques/ph-adaptive-grid-refinement.md) | 구간별 오차 추정 후 차수 증가량 P = log(오차/허용)/log(차수) 로 p 세분, 넘치면 구간 분할(h) | algorithmic-complexity, iteration-count | 1 |
| [`physical-sanity-early-abort`](../ontology/techniques/physical-sanity-early-abort.md) | 최대 속도가 자유류의 10배를 넘으면 비물리 해로 판정(시작 과도 구간 이후에만) | correctness-risk, wallclock-eval-cost | 1 |
| [`physics-bounded-bracket`](../ontology/techniques/physics-bounded-bracket.md) | 작동점 RPM 브래킷을 물리로 제한(최대 전진비→rpm_min, KV×전압×스로틀→rpm_max), 무한값이면 최저 유효 RPM 탐색, 브래킷 실패는 infeasible 결과로 | correctness-risk, iteration-count | 1 |
| [`pi-step-controller-learned-dtmax`](../ontology/techniques/pi-step-controller-learned-dtmax.md) | PI 오차 제어 + 거부 이력으로 안정 dt 상한을 학습(탐침·후퇴) | iteration-count, wallclock-eval-cost | 1 |
| [`pid-adaptive-dt`](../ontology/techniques/pid-adaptive-dt.md) | 발산 오차 기반 PID 시간 간격 제어 + 비유한 시 dt 절반(lax.cond) | iteration-count, numerical-drift | 1 |
| [`precision-aware-tolerance`](../ontology/techniques/precision-aware-tolerance.md) | float32 반복해의 잔차 바닥을 고려한 허용오차·정체 판정 | iteration-count, numerical-drift | 1 |
| [`rank-revealing-pivot-threshold`](../ontology/techniques/rank-revealing-pivot-threshold.md) | 피벗 QR 의 수치 랭크 판정을 1e-6×최대피벗으로 엄격히 | correctness-risk, ill-conditioning | 1 |
| [`relaxed-fixed-point-retry`](../ontology/techniques/relaxed-fixed-point-retry.md) | 완화 고정점 반복(0.03) 미수렴 시 완화계수 절반으로 재시도 | correctness-risk, iteration-count | 1 |
| [`residual-check-after-bracket-solve`](../ontology/techniques/residual-check-after-bracket-solve.md) | 근 찾기 xtol 이 아니라 물리 잔차(질량유량 상대오차)로 수렴을 다시 확인 | correctness-risk | 1 |
| [`resolution-escalation-retry`](../ontology/techniques/resolution-escalation-retry.md) | 솔버 수렴 실패 시 패널 수를 100→150→200 으로 올려 재시도 | correctness-risk, wallclock-eval-cost | 1 |
| [`secant-steffensen-fixed-point-acceleration`](../ontology/techniques/secant-steffensen-fixed-point-acceleration.md) | MultiApp 피카르 고정점 반복을 이전 두 반복값으로 Secant/Steffensen 가속 후 이완 | iteration-count | 1 |
| [`sequential-domain-reduction`](../ontology/techniques/sequential-domain-reduction.md) | 진동·이동 감지로 탐색 범위 순차 축소(SDR) | iteration-count | 1 |
| [`sliding-window-termination`](../ontology/techniques/sliding-window-termination.md) | x·f·제약위반 변화량을 기간(period) 동안 관찰하는 견고한 종료 | iteration-count | 1 |
| [`time-budget-propagation`](../ontology/techniques/time-budget-propagation.md) | 남은 시간 예산을 내부 솔버에 전달 | tail-latency, wallclock-eval-cost | 1 |
| [`two-tier-event-dt`](../ontology/techniques/two-tier-event-dt.md) | 임계 사건 근접 구간에서만 세밀 시간스텝(dt_fine)으로 전환 | numerical-drift, wallclock-eval-cost | 1 |
| [`unbias-refit`](../ontology/techniques/unbias-refit.md) | 지지집합 확정 후 비정칙화 최소제곱으로 계수 편향 제거 | numerical-drift | 1 |
| [`under-relaxed-outer-iteration`](../ontology/techniques/under-relaxed-outer-iteration.md) | 외부 반복(목표 출력→질량유량)을 완화 계수로 섞어 갱신 | iteration-count, numerical-drift | 1 |
| [`variable-scale-log-transform`](../ontology/techniques/variable-scale-log-transform.md) | 변수 스케일 지정 + 양수 변수 로그 변환 | ill-conditioning, iteration-count | 1 |
| [`wallclock-budget-schedule`](../ontology/techniques/wallclock-budget-schedule.md) | 남은 시간 예산에 맞춰 단계 크기 키우기 | wallclock-eval-cost | 1 |

## kernel-fusion

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`epilogue-fusion`](../ontology/techniques/epilogue-fusion.md) | 에필로그 융합 — 누산기 레지스터에서 바로 스케일·바이어스·활성화·보조 출력(EVT 비지터 트리) | launch-overhead, memory-bandwidth, memory-roundtrip | 7 |
| [`fused-linear-cross-entropy`](../ontology/techniques/fused-linear-cross-entropy.md) | 출력 투영(LM 헤드)을 청크 안에서 수행하며 청크별 교차 엔트로피 합산, CE 함수만 컴파일 | activation-memory, memory-bandwidth, memory-capacity | 5 |
| [`elementwise-chain-fusion`](../ontology/techniques/elementwise-chain-fusion.md) | 배열 연산 사슬을 하나의 GPU 셰이더(WGSL)로 융합, 리덕션·matmul 경계에서 끊기 | launch-overhead, memory-bandwidth, memory-roundtrip | 3 |
| [`fold-affine-into-weights`](../ontology/techniques/fold-affine-into-weights.md) | 정규화층의 채널 스케일(·편향)을 바로 뒤 Linear 가중치에 접어 넣어 실행 연산 제거 | launch-overhead, memory-roundtrip, numerical-drift | 3 |
| [`fused-moe-grouped-gemm-permute`](../ontology/techniques/fused-moe-grouped-gemm-permute.md) | 정렬된 토큰을 Triton _padded_copy(autotune BLOCK_X 64~256)로 전문가 구간에 모아 grouped GEMM | launch-overhead, load-imbalance, memory-roundtrip | 3 |
| [`fused-norm-and-activation`](../ontology/techniques/fused-norm-and-activation.md) | 융합 LayerNorm(contrib 은 행 크기별 커널 특성 템플릿 + 반-CUDA 역전파) | activation-memory, memory-bandwidth | 3 |
| [`fused-obs-reward-reset`](../ontology/techniques/fused-obs-reward-reset.md) | 관측·보상·종료 판정을 커널 하나로 융합(텐서 연산 수십 개 대체) | branch-divergence, launch-overhead, memory-roundtrip, python-overhead | 3 |
| [`fused-optimizer-kernel`](../ontology/techniques/fused-optimizer-kernel.md) | 파라미터·기울기·모멘텀을 한 번 읽고 한 번 쓰는 원소별 Triton 융합 업데이트 | launch-overhead, memory-bandwidth | 3 |
| [`pattern-match-subgraph-fusion`](../ontology/techniques/pattern-match-subgraph-fusion.md) | 연산 그래프에서 LayerNorm·GELU·Attention·MatMul+Add·Conv+활성화 부분 그래프를 패턴 매칭해 융합 커널 하나로 치환 | launch-overhead, memory-bandwidth, memory-roundtrip | 3 |
| [`fused-cross-entropy`](../ontology/techniques/fused-cross-entropy.md) | 온라인 softmax로 최대·합을 한 번에 구하고 손실과 dlogits를 같은 커널에서 써서 정규화된 확률 텐서를 만들지 않음 | activation-memory, memory-bandwidth, memory-roundtrip | 2 |
| [`fused-lora-autograd`](../ontology/techniques/fused-lora-autograd.md) | LoRA QKV/O/MLP 융합 autograd 를 어텐션 코드 문자열 패치로 주입(다중 GPU 지원) | activation-memory, memory-roundtrip, python-overhead | 2 |
| [`multi-tensor-fused-optimizer-step`](../ontology/techniques/multi-tensor-fused-optimizer-step.md) | 스칼라 파라미터 업데이트를 multi-tensor-apply 융합 커널(_fused_adamw_) 하나로 | launch-overhead, memory-roundtrip, python-overhead | 2 |
| [`parallel-transformer-block`](../ontology/techniques/parallel-transformer-block.md) | 어텐션과 MLP 를 직렬 대신 병렬로 계산(같은 입력)해 커널·통신 융합 여지 확대 | communication, compute-bound, launch-overhead | 2 |
| [`batched-candidate-grid-search-kernel`](../ontology/techniques/batched-candidate-grid-search-kernel.md) | 양자화 클리핑 축소율 후보 전부를 Triton 커널 하나에서 평가 — 작은 그룹은 프로그램당 여러 그룹 묶음(packed), 큰 그룹은 분할 후 축소 커널(split+reduce) | launch-overhead, wallclock-eval-cost | 1 |
| [`cost-model-priority-fusion`](../ontology/techniques/cost-model-priority-fusion.md) | 생산자를 모든 소비자에 융합했을 때 절약되는 예상 실행시간(unfused-fused)을 우선순위로 탐욕 융합, 이웃 우선순위 동적 갱신 | launch-overhead, memory-bandwidth, memory-roundtrip | 1 |
| [`custom-kernel-dsl`](../ontology/techniques/custom-kernel-dsl.md) | Pallas 로 블록 단위 사용자 커널(+비용 추정) | launch-overhead, memory-roundtrip | 1 |
| [`device-side-channel-primitives`](../ontology/techniques/device-side-channel-primitives.md) | 통신 연결을 장치 핸들로 커널에 넘겨 put/signal/wait 을 커널 안에서 호출(계산·통신 한 커널) | communication, host-sync, launch-overhead | 1 |
| [`epilogue-quantize-dual-layout`](../ontology/techniques/epilogue-quantize-dual-layout.md) | 다음 GEMM이 필요로 하는 FP8 피연산자(행 우선 + 전치)를 레지스터에 타일이 있을 때 에필로그에서 바로 써서 별도 양자화·전치 패스 제거 | memory-bandwidth, memory-roundtrip | 1 |
| [`epilogue-quantize-next-layer`](../ontology/techniques/epilogue-quantize-next-layer.md) | GEMM 에필로그에서 출력을 (스무딩 계수 곱 후) 워프 단위 최대값 축소·스케일 계산으로 바로 4비트 양자화해 다음 층 입력 형식으로 기록 | memory-roundtrip, postprocessing-cost | 1 |
| [`expression-template-lazy-eval`](../ontology/techniques/expression-template-lazy-eval.md) | 식 템플릿(CwiseBinaryOp 등) + evaluator 로 a+b*c 같은 원소별 식을 한 루프·한 패킷 연산으로 융합, 곱셈만 noalias 없으면 임시 생성 | memory-bandwidth, memory-roundtrip | 1 |
| [`fused-allreduce-norm-quant`](../ontology/techniques/fused-allreduce-norm-quant.md) | all-reduce + 잔차 더하기 + RMSNorm + FP8/FP4 양자화를 한 커널로 | launch-overhead, memory-roundtrip | 1 |
| [`fused-gptq-block-kernel`](../ontology/techniques/fused-gptq-block-kernel.md) | GPTQ 블록 안 열 루프를 CUDA 커널 하나로 — CTA 1개 = 출력 행 1개, 레인 1개 = 열 1개를 레지스터에 두고 피벗 레인이 공유메모리로 오차를 알린 뒤 남은 열이 갱신 | launch-overhead, memory-roundtrip, python-overhead | 1 |
| [`fused-integrator-vector-ops`](../ontology/techniques/fused-integrator-vector-ops.md) | 적분기 내부의 연속 벡터 연산(abs·scale·addconst·inv 등)을 커널 하나로 융합(cv_usefused) | launch-overhead, memory-roundtrip | 1 |
| [`fused-parallel-projection`](../ontology/techniques/fused-parallel-projection.md) | 같은 입력을 읽는 q/k/v·gate/up 투영을 출력 축으로 이어 붙인 넓은 Linear 하나로 | launch-overhead, memory-bandwidth | 1 |
| [`fused-preprocess-kernel`](../ontology/techniques/fused-preprocess-kernel.md) | 자르기·뒤집기·정규화·채널 전치·패딩을 한 번 읽고 한 번 쓰는 단일 커널로 융합 | memory-roundtrip, preprocessing-cost | 1 |
| [`fused-quantize-transpose-kernel`](../ontology/techniques/fused-quantize-transpose-kernel.md) | 고정밀 입력을 한 번만 읽어 amax·행방향·열방향(전치) 양자화본과 스케일을 커널 하나에서 — TMA 대량 복사 + mbarrier 다중 버퍼 | memory-bandwidth, memory-roundtrip, preprocessing-cost | 1 |
| [`fused-residual-layernorm-single-pass`](../ontology/techniques/fused-residual-layernorm-single-pass.md) | 잔차 더하기+편향+LayerNorm 을 한 커널로, 스레드당 VPT 원소를 벡터 복사로 레지스터에 올리고 (합, 제곱합) 쌍을 BlockReduce 한 번으로 평균·분산 계산 | launch-overhead, memory-bandwidth, memory-roundtrip | 1 |
| [`fused-smoother-pass`](../ontology/techniques/fused-smoother-pass.md) | 체비쇼프 한 스텝(잔차 차·Dinv 곱·방향·해 갱신)을 한 패스로 융합, 첫 스텝은 4연산을 1패스로 | memory-bandwidth, memory-roundtrip | 1 |
| [`fused-swiglu-per-token-quant`](../ontology/techniques/fused-swiglu-per-token-quant.md) | MoE 전문가 SwiGLU 를 계산하면서 바로 per-token(1x32) FP8 양자화·topk 가중치 곱·클램프 계수까지 한 커널에서(역전파도 융합) | memory-bandwidth, memory-roundtrip | 1 |
| [`fusion-by-saved-bytes`](../ontology/techniques/fusion-by-saved-bytes.md) | 생산자-소비자·형제 노드 융합을 절약되는 메모리 접근 바이트 점수 순으로 탐욕 결합 | launch-overhead, memory-bandwidth, memory-roundtrip | 1 |
| [`generated-term-fusion`](../ontology/techniques/generated-term-fusion.md) | 방정식 항 튜플(시간+대류+확산…)을 생성 함수로 컴파일 타임에 펼쳐 셀당 커널 하나로 조립 | launch-overhead, memory-roundtrip | 1 |
| [`jagged-group-scale-kernel`](../ontology/techniques/jagged-group-scale-kernel.md) | MoE 그룹 GEMM 용 — 오프셋으로 나뉜 가변 길이 그룹마다 행별 FP8 스케일을 (행 블록 x 그룹) 2D 그리드 Triton 커널 하나로, 블록·워프는 autotune | launch-overhead, load-imbalance, preprocessing-cost | 1 |
| [`kernel-fusion`](../ontology/techniques/kernel-fusion.md) | linesearch 의 jv=J@search·이차 계수·qacc/Ma/Jaref 갱신을 한 커널로, alpha 3개 동시 평가, 필요한 분기 안에서만 늦게 로드 | launch-overhead, memory-roundtrip, register-pressure | 1 |
| [`low-rank-outlier-branch-fused`](../ontology/techniques/low-rank-outlier-branch-fused.md) | SVDQuant — 이상치를 16비트 저랭크 가지 L1·L2 로 흡수하고 잔차만 4비트, 저랭크 down 은 활성 양자화 커널에, up 은 4비트 GEMM 에필로그에 융합해 추가 메모리 왕복 제거 | memory-roundtrip, numerical-drift | 1 |
| [`mingru-fused-scan`](../ontology/techniques/mingru-fused-scan.md) | minGRU 게이트·하이웨이·리셋을 융합한 순방향/역방향 스캔 커널(타일 공유메모리 변형 포함) | launch-overhead, memory-roundtrip | 1 |
| [`register-resident-sinkhorn`](../ontology/techniques/register-resident-sinkhorn.md) | mHC 혼합 행렬 Sinkhorn 정규화를 토큰 블록의 fragment(레지스터)에 올려 행/열 합 반복을 전부 레지스터에서 | launch-overhead, memory-roundtrip | 1 |
| [`triton-gae-kernel`](../ontology/techniques/triton-gae-kernel.md) | (env, value) 쌍마다 Triton 프로그램 하나가 지평선을 커널 안에서 역방향 스캔 | launch-overhead, python-overhead | 1 |
| [`wgrad-accumulate-into-main-grad`](../ontology/techniques/wgrad-accumulate-into-main-grad.md) | 기울기 누적 융합 — wgrad GEMM이 FP32 main_grad 버퍼에 바로 누적(beta=1), 별도 grad 텐서·덧셈 커널 없음 | memory-capacity, memory-roundtrip | 1 |

## attention-kernels

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`online-softmax-flash-tiling`](../ontology/techniques/online-softmax-flash-tiling.md) | 타일 연산(row_max·sub_row·exp2·mul_row·div_row)으로 쓴 FA3 급 어텐션, log2e*스케일 상수 접기 | activation-memory, instruction-throughput, memory-bandwidth, memory-capacity, memory-roundtrip, register-pressure | 12 |
| [`split-kv-flash-decoding`](../ontology/techniques/split-kv-flash-decoding.md) | 요청·블록 단위 타일 스케줄러로 SM 균형 + split-KV 후 combine | latency-bound, load-imbalance, low-occupancy, tail-latency | 6 |
| [`gqa-head-packing`](../ontology/techniques/gqa-head-packing.md) | 디코드 어텐션에서 K/V 헤드 하나를 공유하는 Q 헤드 묶음(GQA 그룹)을 MMA 의 M 축으로 쌓아 텐서코어 사용 | low-occupancy, memory-bandwidth, tensor-core-underuse | 2 |
| [`dsa-lightning-indexer-topk`](../ontology/techniques/dsa-lightning-indexer-topk.md) | 소수 헤드의 FP8 인덱서가 q·k 를 ReLU 후 헤드 가중합해 점수, 쿼리마다 top-k(2048) 키만 메인 어텐션에 남김 — 코어 어텐션 O(L²)→O(Lk) | algorithmic-complexity, memory-bandwidth | 1 |
| [`fixed-split-size-kv-decode`](../ontology/techniques/fixed-split-size-kv-decode.md) | split-KV 디코딩에서 분할 개수 대신 분할 크기를 고정(예 KV 1000 → 256×3 + 232) | correctness-risk | 1 |
| [`hybrid-linear-softmax-attention`](../ontology/techniques/hybrid-linear-softmax-attention.md) | 7개 lightning(선형) 어텐션 층마다 softmax 1층(1/8), 블록 내 left-product·블록 간 KV 상태 right-product | algorithmic-complexity, kv-cache-memory | 1 |
| [`native-sparse-attention-three-branch`](../ontology/techniques/native-sparse-attention-three-branch.md) | 압축(l=32,d=16)·선택(블록 64, 16개)·슬라이딩 창(512) 세 갈래 희소 어텐션을 처음부터 학습, GQA 그룹 단위로 선택 블록을 SRAM 에 올리는 Triton 커널 | algorithmic-complexity, memory-bandwidth | 1 |
| [`quantized-kv-flash-decode`](../ontology/techniques/quantized-kv-flash-decode.md) | 양자화(q4/q8/fp8) KV 캐시에 대해 Q 를 int8 로 양자화해 KQ 를 정수 내적, 온라인 softmax 를 레지스터에서 | kv-cache-memory, memory-bandwidth | 1 |

## tensor-cores

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`tensor-core-mma-fragments`](../ontology/techniques/tensor-core-mma-fragments.md) | ldmatrix.x4로 smem→레지스터 fragment, mma.sync.m16n8k16 직접 발행 | instruction-throughput, tensor-core-underuse | 5 |
| [`matrix-extension-outer-product`](../ontology/techniques/matrix-extension-outer-product.md) | fast_mode 이고 bf16 지원이면 fp32 입력을 bf16 으로 바꿔 BFMMLA 커널(interleaved_bf16fp32_mmla_8x12, hybrid_fp32bf16fp32_mmla), SME2 gemv 경로 | compute-bound, instruction-throughput, tensor-core-underuse | 4 |
| [`fused-dequant-mma-gemm`](../ontology/techniques/fused-dequant-mma-gemm.md) | 역양자화를 별도 커널로 풀지 않고 matmul(과 뒤따르는 원소별 연산)의 입력 적재 단계에 융합하는 컴파일러 패스 | memory-bandwidth, memory-roundtrip, tensor-core-underuse | 3 |
| [`symmetric-gram-half-compute`](../ontology/techniques/symmetric-gram-half-compute.md) | X·Xᵀ 같은 대칭 출력은 대각선 위 타일만 계산하고 레지스터 타일을 전치 저장으로 아래 삼각형 채움(GEMM 일 절반) | compute-bound | 3 |
| [`wgmma-async-warpgroup-mma`](../ontology/techniques/wgmma-async-warpgroup-mma.md) | wgmma.mma_async(m64nNk16) + 공유메모리 디스크립터(128B 스위즐) 비동기 텐서코어 | latency-bound, register-pressure, tensor-core-underuse | 3 |
| [`amx-tile-gemm`](../ontology/techniques/amx-tile-gemm.md) | AMX 타일(tmm0~7, 16행x64B) — ldtilecfg, tileloadd 교차 적재로 A/B 재사용, tdpbssd 누산 | compute-bound, instruction-throughput, memory-bandwidth | 2 |
| [`nvfp4-two-level-block-scaling`](../ontology/techniques/nvfp4-two-level-block-scaling.md) | NVFP4 — 16원소 블록 E4M3 스케일 + 텐서 FP32 전역 스케일 2단, 가중치는 16x16 2D 블록 스케일(전치해도 같은 스케일) | memory-bandwidth, numerical-drift, tensor-core-underuse | 2 |
| [`pad-strides-to-alignment`](../ontology/techniques/pad-strides-to-alignment.md) | 텐서 스트라이드·matmul 차원을 128바이트·텐서코어 배수로 패딩 | tensor-core-underuse, uncoalesced-access | 2 |
| [`accumulator-as-next-mma-operand`](../ontology/techniques/accumulator-as-next-mma-operand.md) | 16x8 MMA 의 fp32 누산 조각을 레지스터 안에서 half 로 변환·재배치해 다음 16x16 MMA 의 A 피연산자로 바로 사용(공유메모리 왕복 없음, 연속 GEMM) | memory-roundtrip, register-pressure | 1 |
| [`fp8-v-transpose-in-smem`](../ontology/techniques/fp8-v-transpose-in-smem.md) | FP8 wgmma 는 K-major 만 지원 → V 를 smem 에서 LDSM.T·바이트 퍼뮤트·STSM 으로 전치, P 레지스터 퍼뮤트 | tensor-core-underuse | 1 |
| [`w4a4-int4-tensorcore-gemm`](../ontology/techniques/w4a4-int4-tensorcore-gemm.md) | 활성을 실행 중 토큰별 대칭 INT4 로 양자화·니블 패킹 후 CUTLASS int4b_t 텐서코어 GEMM(INT32 누적) + 행·열 스케일 역양자화 | compute-bound, memory-bandwidth | 1 |

## simd-intrinsics

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`register-blocked-microkernel`](../ontology/techniques/register-blocked-microkernel.md) | 스레드마다 BM×BN 출력 부분 타일을 레지스터에 두고 K 를 따라 외적 누적, 부분 타일 크기를 활용률 75%·연산 강도로 컴파일 시 선택 | cache-miss, compute-bound, instruction-throughput, latency-bound, low-occupancy, memory-bandwidth, register-pressure | 15 |
| [`isa-feature-tiered-kernels`](../ontology/techniques/isa-feature-tiered-kernels.md) | 함수 다중 버전(target_version/target_clones) + __ARM_FEATURE_* 매크로로 기능별 커널 자동 선택 | developer-time, instruction-throughput | 13 |
| [`portable-simd-wrapper`](../ontology/techniques/portable-simd-wrapper.md) | 태그(d) 로 레인 타입·개수를 표현하는 이식 SIMD 연산 집합(Load/MulAdd/FirstN …), 길이 무관 설계로 SVE/RVV 도 같은 코드 | developer-time, instruction-throughput, memory-bandwidth | 6 |
| [`masked-tail-handling`](../ontology/techniques/masked-tail-handling.md) | 남은 꼬리는 FirstN 마스크 또는 '마지막 원소가 최상위 레인에 오도록 겹쳐 읽기' 로 처리, 스칼라 꼬리 루프 제거 | branch-divergence, instruction-throughput, memory-bandwidth | 4 |
| [`vector-math-library`](../ontology/techniques/vector-math-library.md) | 초월함수를 SLEEF 벡터 버전(AVX2 4폭/SSE4 2폭)으로 | instruction-throughput | 4 |
| [`lut-based-lowbit-gemv`](../ontology/techniques/lut-based-lowbit-gemv.md) | 활성 4개(g=4) 의 ±b 조합 합 16개를 표로 만들고(대칭으로 절반만 계산, lut[g] = -lut[15-g]), 가중치 니블을 인덱스로 vqtbl1q_u8 조회해 누적 — 역양자화·곱셈 제거 | compute-bound, instruction-throughput, memory-bandwidth | 3 |
| [`multi-accumulator-unroll`](../ontology/techniques/multi-accumulator-unroll.md) | 분할 루프를 num_unroll 개 벡터 단위로 언롤(양 끝에서 num_unroll 벡터씩 미리 적재해 저장 공간 확보) | instruction-throughput, latency-bound | 2 |
| [`simd-sorting-network`](../ontology/techniques/simd-sorting-network.md) | 분할: 비교 마스크 k 로 mask_compressstoreu 두 번 — ~k 레인은 왼쪽 저장 위치, k 레인은 오른쪽 저장 위치(right + numlanes - popcnt(k)) 에 압축 저장, 128 미만은 레지스터 bitonic 망 | branch-divergence, instruction-throughput | 2 |
| [`aos-soa-shuffle-transpose`](../ontology/techniques/aos-soa-shuffle-transpose.md) | AoS(xyz xyz…)를 셔플/unpack으로 SoA(xxx yyy zzz)로 바꿔 SIMD 처리 후 되돌리기 | instruction-throughput, memory-bandwidth | 1 |
| [`bitmask-ffs-compaction`](../ontology/techniques/bitmask-ffs-compaction.md) | 비교 결과를 set.gtu.s32.bf16x2 → prmt → dp4a 로 비트마스크에 모아 한 번만 스캔하고, __ffs(mask)/mask&=mask-1 로 적중 원소만 공유메모리에 기록 | branch-divergence, instruction-throughput | 1 |
| [`chunked-aosoa-autovec`](../ontology/techniques/chunked-aosoa-autovec.md) | 고정 폭(8) 청크 배열(AoSoA) + 패딩으로 컴파일러 자동 벡터화 유도 | instruction-throughput, memory-bandwidth | 1 |
| [`contiguous-slice-iteration`](../ontology/techniques/contiguous-slice-iteration.md) | 쿼리를 테이블 단위 연속 슬라이스로 받아 컴파일러 자동 벡터화(AVX2) | instruction-throughput, python-overhead | 1 |
| [`core-type-kernel-dispatch`](../ontology/techniques/core-type-kernel-dispatch.md) | 실행 시 감지한 ARM 코어 종류(A53·A35·A73)마다 다른 GEMM 마이크로커널·패킹 선택 | instruction-throughput, register-pressure | 1 |
| [`float-add-for-int-add`](../ontology/techniques/float-add-for-int-add.md) | 0≤x,y≤2^22 정수 덧셈을 비정규 float 덧셈(__uint_as_float)으로 바꿔 비교·비트 연산과 겹치는 정수 파이프 경합을 피함 | instruction-throughput | 1 |
| [`fma-latency-multi-accumulator`](../ontology/techniques/fma-latency-multi-accumulator.md) | FMA 지연을 숨기려면 독립 누산기 수 ≥ 지연 x 파이프 수(Neoverse V2 FMLA 4사이클, V 파이프 4개) | instruction-throughput, latency-bound | 1 |
| [`hand-asm-bandwidth-kernels`](../ontology/techniques/hand-asm-bandwidth-kernels.md) | 4배 언롤·zmm 레지스터·비시간(NT) 저장을 쓴 손 어셈블리 스트림 커널로 실측 대역폭 천장 | memory-bandwidth | 1 |
| [`inorder-dual-issue-scheduling`](../ontology/techniques/inorder-dual-issue-scheduling.md) | 인오더 코어(Cortex-A53/A55)용 64비트 분할 로드·FMLA 교차 배치 | instruction-throughput, latency-bound | 1 |
| [`ispc-simd-kernels`](../ontology/techniques/ispc-simd-kernels.md) | ISPC 로 CPU SIMD 커널 작성(uniform/varying 오버로드) | instruction-throughput | 1 |
| [`overlapping-tail-copy`](../ontology/techniques/overlapping-tail-copy.md) | 꼬리 바이트를 앞·뒤에서 겹치는 두 번의 넓은 적재·저장으로 처리(바이트 루프 제거) | branch-divergence, instruction-throughput | 1 |
| [`simd-bitmask-classification`](../ontology/techniques/simd-bitmask-classification.md) | 64바이트를 벡터 비교로 64비트 마스크화(eq('"'), eq('\\')), 구조 문자·공백은 하위 니블 16항 표 조회(\| 0x20 트릭) 로 분류 | branch-divergence, preprocessing-cost | 1 |
| [`simd-intrinsics`](../ontology/techniques/simd-intrinsics.md) | Vec4/Mat44 를 SSE4.1·AVX·NEON·RVV 인트린식으로 한 소스에 구현, FMA 사용 시 정확한 차곱(Kahan식 오차 보정) | instruction-throughput, numerical-drift | 1 |
| [`size-threshold-memcpy-dispatch`](../ontology/techniques/size-threshold-memcpy-dispatch.md) | 복사 크기별로 memcpy(작음) / rep movsb(ERMS) / 비시간 저장(큰 전송) 경로를 고르는 디스패치 | cache-miss, memory-bandwidth | 1 |
| [`sve-predicated-vla-loop`](../ontology/techniques/sve-predicated-vla-loop.md) | SVE 길이 무관(VLA) 루프 — svwhilelt 프레디케이트로 꼬리 없이, 고정 길이 타입은 선택 | branch-divergence, developer-time | 1 |
| [`sxtb16-dual-mac`](../ontology/techniques/sxtb16-dual-mac.md) | int8 4개를 SXTB16으로 16비트 2쌍으로 펼쳐 SMLAD 한 번에 MAC 2개(DSP 확장) | instruction-throughput | 1 |
| [`target-gated-kernel-form`](../ontology/techniques/target-gated-kernel-form.md) | 대칭 행렬 곱을 열 누적(레지스터 24개)·행 내적 중 타깃별 실측 결과로 컴파일 시점 선택 | instruction-throughput, register-pressure | 1 |
| [`ternary-2bit-int8-dot-simd`](../ontology/techniques/ternary-2bit-int8-dot-simd.md) | 삼진 가중치를 2비트 4개/바이트로 패킹 → 시프트·마스크(0x03)로 풀고 INT8 활성과 _mm256_maddubs_epi16(NEON vdotq_s32)로 곱해 INT16 누적 32회 후 madd 로 INT32 확장 | instruction-throughput, memory-bandwidth | 1 |
| [`user-defined-instruction-replace`](../ontology/techniques/user-defined-instruction-replace.md) | 하드웨어 명령어(SIMD·가속기)를 의미가 같은 작은 프로시저로 정의하고, 코드 블록을 메모리 종류까지 맞춰 그 명령어 호출로 치환(replace_all, mem_aware) | compute-bound, developer-time | 1 |
| [`vector-length-agnostic-code`](../ontology/techniques/vector-length-agnostic-code.md) | SVE 는 arm_sve_vector_bits 로 고정 길이 타입을 만들어 일반 batch 처럼 저장, 연산 시 sizeless 타입으로 변환·전체 술어(svptrue_bN) 사용 | developer-time | 1 |

## cache-blocking

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`l2-tile-rasterization-swizzle`](../ontology/techniques/l2-tile-rasterization-swizzle.md) | 프로그램 id를 GROUP_SIZE_M 묶음 순서로 재배치(tl.swizzle2d)해 같은 A 행 타일을 연속 블록이 공유, L2 적중률 향상 | cache-miss, memory-bandwidth | 12 |
| [`cache-size-tile-selection`](../ontology/techniques/cache-size-tile-selection.md) | 실행 시 읽은 L2 캐시 크기로 GEMM 타일 M/N/K 결정, K는 균등 분할 | cache-miss, memory-bandwidth | 5 |
| [`gemm-operand-packing`](../ontology/techniques/gemm-operand-packing.md) | PackMatrixA/PackMatrixB 로 연속 버퍼에 재배치(B 는 한 번만 패킹해 재사용) | cache-miss, memory-bandwidth, uncoalesced-access | 4 |
| [`five-loop-gemm-blocking`](../ontology/techniques/five-loop-gemm-blocking.md) | mc=256, kc=128 블록으로 A 블록을 L2 에 유지 | cache-miss, load-imbalance, memory-bandwidth | 3 |
| [`hierarchical-tiling-block-warp-thread`](../ontology/techniques/hierarchical-tiling-block-warp-thread.md) | 블록·워프·스레드 3단 타일링과 레지스터 외적 누적 | instruction-throughput, memory-bandwidth, tensor-core-underuse | 3 |
| [`small-matrix-no-pack-path`](../ontology/techniques/small-matrix-no-pack-path.md) | 패킹·캐시 채우기·malloc 없이 원본 행렬에서 바로 RM×RN 타일 계산(C = Aᵀ·B 연속 배치 전제), 타일을 스레드에 duty 단위로 균등 분배 | launch-overhead, memory-roundtrip, preprocessing-cost | 3 |
| [`allocator-aware-chunking`](../ontology/techniques/allocator-aware-chunking.md) | 배열이 OS 할당 임계(Windows 약 1 MB VirtualAlloc)를 넘지 않게 65536 광선 단위로 분할 추적 | memory-bandwidth | 1 |
| [`analytical-cache-blocksize-model`](../ontology/techniques/analytical-cache-blocksize-model.md) | SVE 블록 크기를 캐시 연관도(W)·세트 수(N)·라인 크기(C) 로 해석적으로 계산: kc = floor((W_L1-1)/(1+nr/mr))·N_L1·C_L1, mc 는 L2 에 남는 웨이 수로 | cache-miss | 1 |
| [`cache-resident-ray-blocks`](../ontology/techniques/cache-resident-ray-blocks.md) | 광선을 256개 블록으로 나눠 블록이 모든 면을 통과하는 동안 버퍼를 L1/L2 에 상주, 최종 전파도 16384 묶음 직후 수행 | cache-miss, memory-bandwidth | 1 |
| [`fractal-block-traversal`](../ontology/techniques/fractal-block-traversal.md) | 작업집합이 로컬 캐시를 넘으면 블록 순회를 fractal Z/U 순서, 마지막 레벨 캐시까지 넘으면 Hilbert 곡선 순서 | cache-miss | 1 |
| [`layer-condition-cache-prediction`](../ontology/techniques/layer-condition-cache-prediction.md) | 스텐실의 재사용 거리와 캐시 크기로 어느 레벨에서 적중/미스할지 해석적으로 예측(레이어 조건) | cache-miss, memory-bandwidth | 1 |
| [`multi-level-tiling-sketch`](../ontology/techniques/multi-level-tiling-sketch.md) | 공간축 S·축소축 R 을 "SSSRRSRS" 식 다단으로 쪼개 블록·vthread·스레드·레지스터에 대응, 지정 단계에 공유메모리 cache_read 를 넣어 협력 적재 | cache-miss, memory-bandwidth, register-pressure | 1 |
| [`sliding-window-recompute-elimination`](../ontology/techniques/sliding-window-recompute-elimination.md) | 직렬 루프에서 이전 반복이 이미 계산한 생산자 값은 건너뛰고 새로 필요한 부분만 계산(소비자 우선 순서로 워밍업 가드) | algorithmic-complexity, memory-bandwidth | 1 |
| [`smem-promotion-subview`](../ontology/techniques/smem-promotion-subview.md) | 타일링된 linalg 연산의 피연산자 부분 뷰를 빠른 메모리(공유메모리) 버퍼로 승격하고 복사 삽입 | cache-miss, memory-bandwidth | 1 |
| [`tiled-inverse-bit-identical`](../ontology/techniques/tiled-inverse-bit-identical.md) | 캐시 친화적인 패널(tiled) 역행렬이 원래 내적과 열 의존 순서를 유지해 비트 동일한 결과를 낸다 | cache-miss | 1 |
| [`weight-vs-activation-parallel-unpack`](../ontology/techniques/weight-vs-activation-parallel-unpack.md) | 2비트 가중치 풀기 비용을 여러 활성 행에 나눠 쓰는 '활성 병렬' vs 여러 가중치 행을 한 호출에 처리하는 '가중치 병렬'을 배치 크기로 선택 | cache-miss, instruction-throughput | 1 |

## autotuning

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`autotune-config-sweep`](../ontology/techniques/autotune-config-sweep.md) | 형상·토폴로지별 타일·클러스터·스케줄 상위 5개 측정 후 C++ 설정 코드 생성 | developer-time, low-occupancy, tensor-core-underuse | 8 |
| [`microarch-tuned-kernel-variants`](../ontology/techniques/microarch-tuned-kernel-variants.md) | 튜닝은 1비트(Generic / A55ish) — 아웃오브오더 코어는 미세 스케줄에 둔감하므로 인오더 대표 코어 하나만 별도 튜닝 | developer-time, instruction-throughput, latency-bound | 3 |
| [`per-arch-measured-tile-table`](../ontology/techniques/per-arch-measured-tile-table.md) | 장치 등급(g/p 소형, d 대형)·전치 형태·dtype·문제 크기별 GEMM 타일(bm,bn,bk,wm,wn) 표 | cache-miss, low-occupancy, register-pressure | 3 |
| [`wave-quantization-tile-select`](../ontology/techniques/wave-quantization-tile-select.md) | 텐서코어 정렬(128B/원소크기 배수)·출력 타일(128x256) 배수·타일 수가 SM 수 배수(꽉 찬 마지막 웨이브)인 형상 선택 | load-imbalance, low-occupancy, tail-latency, tensor-core-underuse | 3 |
| [`analytic-search-space-pruning`](../ontology/techniques/analytic-search-space-pruning.md) | MMA 스케줄 후보를 정렬 조건·스레드 분배 가능성·공유메모리 사용량(다중 버퍼 포함)으로 걸러 선택 | developer-time, low-occupancy, register-pressure | 2 |
| [`autotune-dispatch-cache-file`](../ontology/techniques/autotune-dispatch-cache-file.md) | Triton autotune 승자를 공유 파일에 저장해 다음 실행·모든 랭크가 재사용(체크포인트마다 랭크 합집합 기록) | developer-time, recompilation, straggler, wallclock-eval-cost | 2 |
| [`analytic-sm-qp-count`](../ontology/techniques/analytic-sm-qp-count.md) | 통신 커널이 쓸 SM 수·QP 수를 토폴로지와 통신량으로 해석적으로 계산(자동 튜닝 제거) | compute-bound, developer-time | 1 |
| [`analytic-tile-cost-model`](../ontology/techniques/analytic-tile-cost-model.md) | 후보 타일·클러스터마다 L1/L2 이동 바이트와 웨이브 효율로 사이클을 추정해 최소인 구성 선택(측정 없는 튜닝) | developer-time, load-imbalance, tail-latency | 1 |
| [`autotune-neighborhood-search`](../ontology/techniques/autotune-neighborhood-search.md) | 새 크기 버킷의 autotune 은 이미 측정한 이웃 버킷 승자에서 파라미터 1~2개만 바꾼 후보만 측정 | developer-time, gpu-idle, straggler | 1 |
| [`autotuning-codegen-per-device`](../ontology/techniques/autotuning-codegen-per-device.md) | TVM 으로 커널 후보(타일·묶음 크기) 를 생성해 대상 장비에서 측정, 장비·모델별 결과(kcfg.ini, kernels.cc) 를 저장해 배포 | developer-time, instruction-throughput | 1 |
| [`benchmark-gated-fusion`](../ontology/techniques/benchmark-gated-fusion.md) | 융합 후보를 실제로 컴파일·측정해 빨라질 때만 융합(템플릿 에필로그 포함) | correctness-risk, register-pressure | 1 |
| [`coordinate-descent-autotune`](../ontology/techniques/coordinate-descent-autotune.md) | 휴리스틱 최선 설정에서 출발해 블록 크기·워프·단계를 한 축씩 이웃값으로 바꿔 0.1% 이상 빨라질 때만 이동 | developer-time, low-occupancy | 1 |
| [`cost-model-kernel-selection`](../ontology/techniques/cost-model-kernel-selection.md) | estimate_cycles = MAC/kernel_macs_cycle + 패킹 바이트/prepare_bytes_cycle + 병합 바이트/merge_bytes_cycle, 병렬도가 스레드 수보다 작으면 비례 벌점 — 후보 중 최소 비용 커널 선택 | instruction-throughput, load-imbalance | 1 |
| [`differential-evolution-autotune`](../ontology/techniques/differential-evolution-autotune.md) | 커널 하나에서 자동 도출한 설정 공간(블록·루프순서·L2 그룹·언롤·워프특화·스테이지·다중버퍼·인덱싱·PID 매핑)을 차분 진화(개체 40, 세대 20, 교차율 0.8)로 탐색 | compute-bound, developer-time, memory-bandwidth | 1 |
| [`kernel-variant-tuning-knob`](../ontology/techniques/kernel-variant-tuning-knob.md) | 정확산술상 동일한 커널 변형(HalfSweep/FullSweep/FullSweepGlobal)을 설정으로 선택 | low-occupancy, memory-capacity | 1 |
| [`learned-cost-model-beam-search`](../ontology/techniques/learned-cost-model-beam-search.md) | 스케줄 결정을 하나씩 내리는 거친→고운 빔 탐색, 각 부분 상태를 작은 신경망 비용 모델(특징 = 루프 중첩 통계)로 평가, 무작위 드롭아웃으로 다양화 | developer-time, wallclock-eval-cost | 1 |
| [`learned-cost-model-evolutionary-tuning`](../ontology/techniques/learned-cost-model-evolutionary-tuning.md) | 스케줄 후보를 진화 탐색(돌연변이)으로 만들고 XGBoost 비용 모델로 순위를 매겨 상위+ε-탐욕 무작위만 실측, 측정값으로 모델 재학습 | developer-time, wallclock-eval-cost | 1 |
| [`measured-beam-search-early-stop`](../ontology/techniques/measured-beam-search-early-stop.md) | 커널 최적화 동작(upcast·local·TC·padto) 후보를 프로세스 풀에서 병렬 컴파일(10초 타임아웃·uop 3000 상한), 현재 최선의 3배를 넘으면 측정 중단, 연산량이 최소의 1000배인 후보 제거, 개선이 0.01µs 미만이면 종료 | developer-time, wallclock-eval-cost | 1 |
| [`measured-plan-search`](../ontology/techniques/measured-plan-search.md) | 플래너가 후보 분해를 실제 실행 시간으로 평가(measure_execution_time), ESTIMATE 모드는 연산 수 휴리스틱, 시간 제한(timelimit) 과 wisdom 저장·재사용 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`parameter-axis-sweep`](../ontology/techniques/parameter-axis-sweep.md) | 값 축·2의 거듭제곱 축·타입 축(템플릿 인스턴스)의 데카르트 곱을 자동 벤치하고 처리량(GB/s·elem/s) 함께 보고 | developer-time | 1 |
| [`ram-budget-autotune-workers`](../ontology/techniques/ram-budget-autotune-workers.md) | 원소 몇 개를 표본 측정해 평균 크기로 RAM 예산 / 크기 = 워커 수·프리페치 버퍼 크기 자동 결정 | dataloader-stall, memory-capacity, thread-oversubscription | 1 |
| [`rebenchmark-suspicious-finalists`](../ontology/techniques/rebenchmark-suspicious-finalists.md) | 탐색 중 측정은 빠르게 하고, 상위 후보(기본 8개)만 별도 작업자 프로세스에서 표준 반복으로 다시 재서 우연히 빠르게 찍힌 설정을 걸러냄 | developer-time | 1 |
| [`runtime-autotune-in-custom-call`](../ontology/techniques/runtime-autotune-in-custom-call.md) | 자동 튜닝 설정별 컴파일 커널을 모두 한 사용자 정의 호출에 넣고 첫 실행 때 장치에서 측정해 선택, 입력-출력 별칭 버퍼는 크기를 넘겨 측정 중 덮어쓰기 복원 | correctness-risk, recompilation | 1 |

## quantization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`hadamard-rotation-incoherence`](../ontology/techniques/hadamard-rotation-incoherence.md) | 직교(무작위 아다마르) 회전으로 은닉 상태의 이상치를 퍼뜨려 저비트 양자화 오차를 줄임 — 오프라인 회전은 가중치에 흡수, 일부는 온라인 FWHT | compute-bound, numerical-drift | 6 |
| [`lop3-magic-number-dequant`](../ontology/techniques/lop3-magic-number-dequant.md) | uint8→fp16 은 __byte_perm 으로 0x64 지수 바이트를 붙이고 1024 빼기, uint8→fp32 는 0x47(32768) 매직, int4 는 lop3 | compute-bound, instruction-throughput, memory-bandwidth | 4 |
| [`hessian-obs-error-compensation`](../ontology/techniques/hessian-obs-error-compensation.md) | 층별 Hessian(2XX^T) 역행렬의 상삼각 Cholesky 인자로 열 단위 양자화·가지치기 후 남은 열에 오차 보정(OBS), 128열 블록 지연 갱신 | algorithmic-complexity, correctness-risk, ill-conditioning, memory-capacity | 3 |
| [`int8-dot-instructions`](../ontology/techniques/int8-dot-instructions.md) | 내적(vdot, __ARM_FEATURE_DOTPROD)·INT8 행렬곱(i8mm, __ARM_FEATURE_MATMUL_INT8) 인트린식 | compute-bound, instruction-throughput | 3 |
| [`zero-point-folding-into-bias`](../ontology/techniques/zero-point-folding-into-bias.md) | 입력 영점 기여(lhs_offset x 가중치 행 합)를 바이어스에 미리 접어 내부 루프에서 영점 덧셈 제거 | instruction-throughput | 3 |
| [`awq-activation-aware-scale-search`](../ontology/techniques/awq-activation-aware-scale-search.md) | 입력 채널 스케일 s = (평균 활성 크기)^α 를 α 20단계 격자로 탐색해 양자화 전후 블록 출력 MSE 최소 선택, 스케일은 앞 LayerNorm·선형층에 흡수 | memory-bandwidth, numerical-drift, wallclock-eval-cost | 2 |
| [`calibration-absmax-hooks`](../ontology/techniques/calibration-absmax-hooks.md) | max 보정기로 축별 amax 를 배치마다 누적 최대(torch.max)하고 448/amax 로 E4M3 가짜양자화, 단일·축별 CUDA 확장 분기 | correctness-risk, gpu-idle, host-sync | 2 |
| [`fixed-point-requantization`](../ontology/techniques/fixed-point-requantization.md) | int32 누산을 Q31 배율(multiplier)·시프트로 int8로 재양자화(doubling high mul + 반올림 시프트) | correctness-risk, instruction-throughput, memory-roundtrip, postprocessing-cost | 2 |
| [`quantization-aware-training-fake-quant`](../ontology/techniques/quantization-aware-training-fake-quant.md) | quant_delay_steps 동안은 원본값을 통과시키고 그 뒤 양자화값으로 전환(지연 양자화) | correctness-risk | 2 |
| [`smoothquant-outlier-migration`](../ontology/techniques/smoothquant-outlier-migration.md) | 활성 이상치를 채널 스케일로 가중치에 옮기는 동등 변환(앞 LayerNorm 에 접어 넣어 실행 비용 0) | compute-bound, numerical-drift | 2 |
| [`weight-palettization-lut`](../ontology/techniques/weight-palettization-lut.md) | 학습 중(DKM)·학습 후 팔레트화 둘 다 제공, 그룹별 LUT | memory-bandwidth, memory-capacity | 2 |
| [`accuracy-driven-int8-quantization`](../ontology/techniques/accuracy-driven-int8-quantization.md) | 정확도 기준 자동 튜닝 INT8 양자화(Intel Neural Compressor, QDQ) | compute-bound, memory-bandwidth | 1 |
| [`activation-int8-dot`](../ontology/techniques/activation-int8-dot.md) | 활성값을 블록(32개)마다 즉석 int8 양자화(q8_1 = 스케일 d 와 d*합)한 뒤 양자화 가중치와 정수 내적(dp4a, int8 MMA, vdotq) | instruction-throughput, memory-bandwidth | 1 |
| [`additive-codebook-quantization`](../ontology/techniques/additive-codebook-quantization.md) | 가중치 묶음(in_group 8)을 M개 코드북 항목의 합으로 표현하고 코드는 빔서치로(가중치 MSE 또는 XᵀX 가중 활성 MSE) 최적화 | memory-bandwidth, memory-capacity | 1 |
| [`calibration-range-method-choice`](../ontology/techniques/calibration-range-method-choice.md) | 활성 범위 보정을 ema(기본)·minmax·iqr(25–75분위, 이상치 강건) 중 선택, 대표 데이터·개수 조절 | correctness-risk | 1 |
| [`computed-codebook-decode`](../ontology/techniques/computed-codebook-decode.md) | 트렐리스 양자화 코드북 값을 메모리 표 대신 정수 곱셈 해시 + LOP3(fp16 비트 패턴) 또는 dp4a 바이트합으로 3명령 안에 계산 | cache-miss, instruction-throughput, memory-bandwidth | 1 |
| [`double-quant-absmax`](../ontology/techniques/double-quant-absmax.md) | 블록 스케일(absmax)을 다시 8비트로 양자화(이중 양자화) + offset | memory-capacity | 1 |
| [`hqq-zero-point-shrinkage`](../ontology/techniques/hqq-zero-point-shrinkage.md) | HQQ — 보정 데이터 없이 영점(zero)을 lp(p<1) 노름 축소 연산자 기반 반이차 교대 최적화로 20회 갱신, β 를 κ 배씩 키움 | correctness-risk, preprocessing-cost | 1 |
| [`int4-nibble-shift-unpack`](../ontology/techniques/int4-nibble-shift-unpack.md) | 부호 있는 int4 쌍을 'shl | instruction-throughput, memory-bandwidth | 1 |
| [`int8-block-quantized-spmv`](../ontology/techniques/int8-block-quantized-spmv.md) | 블록 행렬 행마다 스케일(uint8)+int8 값으로 양자화해 SpMV 대역폭 절감, CPU와 같은 인코딩 함수 공유 | memory-bandwidth | 1 |
| [`lattice-vector-codebook`](../ontology/techniques/lattice-vector-codebook.md) | E8 격자(+1/4 이동) 기반 8차원 벡터 코드북 — 절댓값 256개만 저장하고 부호 7비트·패리티는 비트 연산으로 복원(2^16 코드를 1KB 테이블로) | cache-miss, memory-bandwidth | 1 |
| [`layerwise-error-hybrid-quant`](../ontology/techniques/layerwise-error-hybrid-quant.md) | 층별 전체/단독 양자화 오차(코사인·유클리드)를 출력하고 오차 큰 층만 고정밀로 지정하는 2단계 혼합 양자화 | correctness-risk | 1 |
| [`learned-rounding-hard-sigmoid`](../ontology/techniques/learned-rounding-hard-sigmoid.md) | 반올림 방향(floor+p)을 학습 가능한 p=clamp(sigmoid(v)(ζ-γ)+γ,0,1) 로 두고 평가 때 p>0.5 로 굳힘(AdaRound) | correctness-risk | 1 |
| [`lossless-fp4-to-fp8-requant`](../ontology/techniques/lossless-fp4-to-fp8-requant.md) | (1x32) FP4 E2M1 블록을 (32x32) FP8 E4M3 블록으로 정보 손실 없이 재양자화(역전파의 전치 레이아웃용) | memory-roundtrip | 1 |
| [`native-int8-train-serve`](../ontology/techniques/native-int8-train-serve.md) | 가중치·활성·KV 를 int8 로 처음부터 학습해 학습-서빙 정밀도 일치 | correctness-risk, memory-bandwidth | 1 |
| [`nf4-blockwise-quant`](../ontology/techniques/nf4-blockwise-quant.md) | 정규분포 분위수 4비트 코드북(NF4) 블록별 absmax 양자화 | memory-bandwidth, memory-capacity | 1 |
| [`partial-high-precision-layers`](../ontology/techniques/partial-high-precision-layers.md) | 대부분 int8, 민감한 일부 층(기본 10%)만 int16/fp16으로 남기는 Lite-MP 혼합 정밀 | correctness-risk, memory-bandwidth | 1 |
| [`per-op-quant-recipe`](../ontology/techniques/per-op-quant-recipe.md) | 연산자 종류별로 다른 양자화(임베딩 int4 채널, FC int8 동적, Conv 가중치 전용, FC 블록32 int4 OCTAV) 조합 레시피 | memory-bandwidth, memory-capacity | 1 |
| [`per-token-per-channel-absmax-scaling`](../ontology/techniques/per-token-per-channel-absmax-scaling.md) | 활성은 토큰별(행), 가중치는 출력 채널별 absmax 대칭 스케일 — INT8 GEMM 바깥에서 행·열 스케일로 복원 | numerical-drift | 1 |
| [`per-warp-quant-granularity`](../ontology/techniques/per-warp-quant-granularity.md) | 양자화 스케일을 MMA 조각 소유 단위(워프·스레드)로 잡아 역양자화를 레지스터에서 바로 | instruction-throughput, numerical-drift | 1 |
| [`post-quant-finetune-continuous-params`](../ontology/techniques/post-quant-finetune-continuous-params.md) | 양자화로 고정된 코드 외의 연속 파라미터(부호 벡터·스케일·정규화)를 층 단위 → 종단 순으로 미세조정해 층간 상호작용 보정 | correctness-risk | 1 |
| [`pow2-hw-aligned-fp8-scale`](../ontology/techniques/pow2-hw-aligned-fp8-scale.md) | FP8 스케일을 2^ceil(log2 s) 또는 장치가 지원하는 고정 스케일 집합(16^k 등)으로 올림해 스케일 곱을 지수 비트 조정으로 대체 | compute-bound, numerical-drift | 1 |
| [`progressive-two-level-quant`](../ontology/techniques/progressive-two-level-quant.md) | 2단계 양자화 — 가중치를 먼저 채널별 FP 스케일로 INT8, 다시 그룹별 INT8 스케일·영점으로 UINT4 — 실행 시 4비트→INT8 복원만 하고 INT8 텐서코어로 GEMM, 부동소수 스케일은 에필로그에서 1회 | compute-bound, instruction-throughput | 1 |
| [`quantize-during-pack`](../ontology/techniques/quantize-during-pack.md) | LHS(활성) 를 행마다 동적 int8 양자화하면서 동시에 커널용 블록 배치로 패킹(kai_lhs_quant_pack_qai8dxp_f32), 행 스케일·오프셋을 패킹 버퍼에 같이 저장 | memory-roundtrip, preprocessing-cost | 1 |
| [`runtime-stats-to-parameter-scale`](../ontology/techniques/runtime-stats-to-parameter-scale.md) | QAT 첫 N 스텝은 활성값 통계를 모멘텀 이동평균 버퍼에 모으고 N 스텝 뒤 학습 가능한 스케일 파라미터로 제자리 초기화 | correctness-risk, numerical-drift | 1 |
| [`sensitivity-mixed-bit-recipe`](../ontology/techniques/sensitivity-mixed-bit-recipe.md) | 층별 단독 압축 시 종단 PSNR을 측정해 임계값을 넘는 가장 낮은 비트를 고르는 혼합 비트 레시피 | correctness-risk, memory-capacity | 1 |
| [`sensitivity-weighted-kmeans-palettization`](../ontology/techniques/sensitivity-weighted-kmeans-palettization.md) | 보정 데이터 기울기 제곱(Fisher 근사)으로 가중치 민감도를 재 가중 k-means 팔레트(LUT) 생성 | correctness-risk, memory-capacity | 1 |
| [`shift-free-lowbit-dequant-dot`](../ontology/techniques/shift-free-lowbit-dequant-dot.md) | 입력을 1/4·1/16·1/64로 미리 나눠 두고 가중치 바이트를 마스크만 해서 곱 — 비트 시프트 제거, 영점은 sum(x)·bias로 사후 보정 | instruction-throughput, memory-bandwidth | 1 |
| [`smooth-k-int8-attention`](../ontology/techniques/smooth-k-int8-attention.md) | K 에서 시퀀스 평균을 빼 이상치(채널 편향)를 제거한 뒤 INT8 양자화 — softmax 의 행 이동 불변성으로 결과 동일, LSE 만 보정 | numerical-drift, tensor-core-underuse | 1 |
| [`straight-through-pv-tuning`](../ontology/techniques/straight-through-pv-tuning.md) | PV-tuning — 연속 파라미터(코드북·스케일)는 역전파, 이산 코드는 역양자화 가중치의 갱신 방향으로 빔서치 재할당(직선 통과 추정과 혼합 가능) | correctness-risk, sample-efficiency | 1 |
| [`swar-register-level-dequant`](../ontology/techniques/swar-register-level-dequant.md) | uint32 한 개에 바이트 4개를 담아 마스크(0x0F0F0F0F)·시프트로 니블을 펴고, 스칼라 정수 곱 1회로 4바이트에 스케일·__vadd4 로 영점을 한꺼번에(SIMD within a register) | instruction-throughput | 1 |
| [`vnni-dot-product`](../ontology/techniques/vnni-dot-product.md) | VNNI(vpdpbusd) 한 명령으로 u8xs8 4개 곱합 누산 — 3명령 시퀀스 대체 | instruction-throughput | 1 |
| [`weight-only-dequant-on-load`](../ontology/techniques/weight-only-dequant-on-load.md) | 하드웨어 MMA 가 FP4 를 못 받으면 가중치만 4비트로 DRAM 에 두고 B 조각을 소비 직전 레지스터(또는 K-strip 단위 공유메모리)에서 bf16 으로 풀어 기존 밀집 MMA 에 공급 — 처리량이 아니라 상주(메모리) 이득 | memory-bandwidth, memory-capacity | 1 |

## sparsity

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`semi-structured-2-4-sparsity`](../ontology/techniques/semi-structured-2-4-sparsity.md) | n:m(2:4) 반구조 희소 마스크를 m열마다 OBS 점수 w²/[H⁻¹]²_ii 최소 n개로 선택 | compute-bound, memory-bandwidth | 2 |
| [`block-sparse-dropless-moe`](../ontology/techniques/block-sparse-dropless-moe.md) | 전문가별 토큰 수를 128 의 배수로 올림(round_up)해 블록 대각 희소 위상(topology)을 만들고 블록 희소 GEMM 한 번으로 모든 전문가 처리 | load-imbalance, tensor-core-underuse | 1 |
| [`live-block-skip`](../ontology/techniques/live-block-skip.md) | 해 전체에서 0으로 남는 죽은 16-노드 블록을 모든 노드 커널(평활·전달·CG 벡터 연산)에서 건너뜀 | memory-bandwidth | 1 |
| [`nm-sparse-softmax-boolean-topk`](../ontology/techniques/nm-sparse-softmax-boolean-topk.md) | 4개 중 상위 N 개 선택을 정수 변환 없이 6번 비교와 불리언 다수결로 레지스터 안에서 계산(N:M 어텐션 희소) | compute-bound | 1 |
| [`skip-softmax-tile-skipping`](../ontology/techniques/skip-softmax-tile-skipping.md) | 플래시 어텐션 커널 안에서 KV 타일 최대 점수가 누적 행 최대보다 log2 임계값만큼 작으면 softmax·V 로드·BMM2 를 통째로 생략 | compute-bound, memory-bandwidth | 1 |
| [`softmax-sparsity-grad-filter`](../ontology/techniques/softmax-sparsity-grad-filter.md) | 역전파에서 softmax 기울기 블록 전체가 filter_eps 미만이면 그 블록 matmul 을 건너뛰기 | compute-bound, tensor-core-underuse | 1 |
| [`sparsity-aware-training-hook`](../ontology/techniques/sparsity-aware-training-hook.md) | 학습 루프 앞에 sparsity_model(model, optimizer, mode) 한 줄로 NPU 희소 추론용 희소 학습 | compute-bound, memory-bandwidth | 1 |
| [`sparsity-pattern-precompute`](../ontology/techniques/sparsity-pattern-precompute.md) | 요소 연결로 야코비안·관성 희소 패턴을 미리 만들어 재사용 | algorithmic-complexity, memory-capacity | 1 |
| [`vocab-reorder-by-avg-logit`](../ontology/techniques/vocab-reorder-by-avg-logit.md) | 평균 로짓으로 어휘를 정렬해 무시 가능 원소를 같은 블록에 모아 블록 건너뛰기 비율 상승 | compute-bound | 1 |

## parallelism-data

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`zero-redundancy-optimizer`](../ontology/techniques/zero-redundancy-optimizer.md) | 층마다 fully_shard, 마지막 층만 reshard_after_forward=False | communication, compute-bound, memory-capacity, optimizer-state-memory | 13 |
| [`ring-allreduce-bandwidth-optimal`](../ontology/techniques/ring-allreduce-bandwidth-optimal.md) | 링 all-reduce(reduce-scatter + all-gather)로 랭크 수와 무관하게 2(n-1)/n 바이트만 전송 | communication, memory-roundtrip, network-bandwidth | 2 |
| [`round-robin-param-compute-allgather`](../ontology/techniques/round-robin-param-compute-allgather.md) | 행렬 단위 업데이트 계산을 랭크별 라운드로빈 분담 후 all_gather | communication, compute-bound, optimizer-state-memory | 2 |
| [`case-sharded-eval`](../ontology/techniques/case-sharded-eval.md) | 평가 케이스를 (rank, world_size) 로 나눠 실행 후 결과 dict 병합 | wallclock-eval-cost | 1 |
| [`cpu-side-allreduce-hfreduce`](../ontology/techniques/cpu-side-allreduce-hfreduce.md) | PCIe A100 클러스터에서 기울기를 D2H(GDRCopy) 후 CPU SIMD 로 노드 내 리덕션, IB 로 노드 간 allreduce — NVLink 없는 노드에서 NCCL 보다 빠름 | communication, pcie-transfer | 1 |
| [`diloco-outer-nesterov-sync`](../ontology/techniques/diloco-outer-nesterov-sync.md) | DiLoCo: 복제본별 내부 스텝 여러 번 후 바깥 Nesterov SGD 로 동기화(DCN 통신 빈도 감소) | network-bandwidth | 1 |
| [`ensemble-vmap-training`](../ontology/techniques/ensemble-vmap-training.md) | 모델 앙상블 N 개의 손실·기울기를 filter_vmap 한 번으로 동시 계산 | gpu-idle, launch-overhead | 1 |
| [`pmap-pmean-data-parallel`](../ontology/techniques/pmap-pmean-data-parallel.md) | 장치마다 env·배치를 나누고 기울기·KL 은 lax.pmean 으로 평균 | communication | 1 |
| [`ragged-block-sharding`](../ontology/techniques/ragged-block-sharding.md) | RaggedShard — 연속 메모리 기준으로 장치별 비율(local_units)과 접두 차원(dims)을 지정해 원소·행·블록 단위 비대칭 샤딩, redistribute·원소별 연산·축소(AdamW, clip_grad_norm_) 그대로 지원 | communication, load-imbalance | 1 |
| [`tsqr-tree-reduction`](../ontology/techniques/tsqr-tree-reduction.md) | 행 분산 키 큰 행렬의 TSQR(로컬 QR → R 블록 log2(P) 단계 트리 병합) 후 n×n 작은 SVD로 POD | communication, memory-capacity | 1 |
| [`zeropp-quantized-hierarchical`](../ontology/techniques/zeropp-quantized-hierarchical.md) | ZeRO++ — 블록 양자화 all-gather, 노드 안에 가중치 사본 두는 재매핑(hpZ), all-to-all 기반 양자화 기울기 평균 | communication, network-bandwidth | 1 |

## parallelism-model

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`interleaved-1f1b-pipeline`](../ontology/techniques/interleaved-1f1b-pipeline.md) | 파이프라인 1F1B(워밍업 PP-rank-1개 정방향 후 1정방향1역방향) + 가상 단계 인터리브로 버블 축소 | activation-memory, load-imbalance, memory-capacity | 4 |
| [`ring-attention-sequence-parallel`](../ontology/techniques/ring-attention-sequence-parallel.md) | zigzag 링 어텐션 — 각 rank 가 앞·뒤 반쪽 블록을 가져 인과 부하를 맞추고, 블록 결과를 시그모이드 형 안정 공식으로 out/lse 누적, KV 송수신을 계산과 겹침 | activation-memory, communication, load-imbalance, memory-capacity | 3 |
| [`expert-parallel-all-to-all`](../ontology/techniques/expert-parallel-all-to-all.md) | all-to-all 과 전문가 FFN 을 용량 축으로 degree 조각 나눠 파이프라인 겹침 | communication, gpu-idle, load-imbalance | 2 |
| [`ulysses-a2a-sequence-parallel`](../ontology/techniques/ulysses-a2a-sequence-parallel.md) | Ulysses 시퀀스 병렬 — q/k/v 를 all-to-all 로 '시퀀스 분할→헤드 분할' 전환 후 로컬 어텐션, 역전파는 scatter/gather 축을 바꾼 같은 all-to-all | activation-memory, communication | 2 |
| [`adaptive-moe-parallelism-switch`](../ontology/techniques/adaptive-moe-parallelism-switch.md) | 매 반복 adaptive_r 로 DP/EP/MP 조합을 바꿔도 가중치 재배치 비용이 없게 배치 | communication, load-imbalance | 1 |
| [`attention-dp-moe-ep`](../ontology/techniques/attention-dp-moe-ep.md) | 어텐션·공유 전문가는 DP, 라우팅 전문가는 교차 노드 EP(프리필 EP32, 디코드 EP144)로 나눠 전문가당 배치를 키움 | communication, memory-bandwidth | 1 |
| [`attention-ffn-disaggregation`](../ontology/techniques/attention-ffn-disaggregation.md) | 어텐션과 FFN(MoE)을 다른 GPU 무리로 분리하고 3단계 마이크로배치 파이프라인으로 RDMA 왕복을 숨김 | communication, kv-cache-memory, tensor-core-underuse | 1 |
| [`bidirectional-pipeline-overlap`](../ontology/techniques/bidirectional-pipeline-overlap.md) | 양 끝에서 마이크로배치를 흘려 보내 한 랭크가 정방향 청크와 역방향 청크를 동시에 실행(overlapped_forward_backward)해 계산·통신 겹침 | communication, load-imbalance | 1 |
| [`comm-roofline-parallelism-choice`](../ontology/techniques/comm-roofline-parallelism-choice.md) | 집합 통신 비용식(AllGather/ReduceScatter ≈ B/W, AllReduce 2배)으로 DP·FSDP·TP·EP 범위를 정량 결정 | communication, network-bandwidth | 1 |
| [`context-parallelism`](../ontology/techniques/context-parallelism.md) | 시퀀스 축을 GPU에 나누고 링 어텐션식으로 KV를 교환하는 문맥 병렬(CP) | activation-memory, memory-capacity | 1 |
| [`cp-allgather-kv`](../ontology/techniques/cp-allgather-kv.md) | 문맥 병렬은 링 대신 K/V all-gather, 시퀀스를 2×CP 조각으로 나눠 인과 마스크 부하 균형(GQA라 K/V 작음) | communication, load-imbalance | 1 |
| [`cp-causal-load-balance-pad`](../ontology/techniques/cp-causal-load-balance-pad.md) | 컨텍스트 병렬 시 시퀀스를 cp·2·tp 배수로 패딩하고 앞뒤 조각을 짝지어 인과 어텐션 작업량 균등화 | load-imbalance | 1 |
| [`expert-tensor-parallel-decoupled`](../ontology/techniques/expert-tensor-parallel-decoupled.md) | MoE 전문가에 별도 TP 차수(ETP)를 둬 어텐션 TP 와 전문가 병렬을 분리 | communication, memory-capacity | 1 |
| [`factor-based-sharding-rule`](../ontology/techniques/factor-based-sharding-rule.md) | 연산마다 차원을 공유 인자(factor, reshape 는 복합 인자)로 표현해 '같은 인자는 같은 축으로 분할' 규칙 하나로 모든 연산 전파 | communication, developer-time | 1 |
| [`lasp-plus-allgather-kv-state`](../ontology/techniques/lasp-plus-allgather-kv-state.md) | 선형 어텐션 시퀀스 병렬의 직렬 send-recv 사슬을 로컬 KV 상태 계산 + AllGather 로 교체, varlen ring attention 으로 패딩 제거 | communication, load-imbalance | 1 |
| [`moe-parallel-folding`](../ontology/techniques/moe-parallel-folding.md) | Parallel Folding — 어텐션과 MoE 층에 서로 다른 병렬 설정(예 어텐션 TP4, MoE ETP1·큰 EP) | communication | 1 |
| [`node-limited-group-routing`](../ontology/techniques/node-limited-group-routing.md) | 전문가를 그룹(노드)으로 묶어 그룹 점수(상위2 합)로 상위 topk_groups 그룹만 남기고 그 안에서 top-k — 토큰이 가는 노드 수 상한(V3 학습 M=4) | communication, network-bandwidth | 1 |
| [`parallelism-dim-ordering-bandwidth`](../ontology/techniques/parallelism-dim-ordering-bandwidth.md) | 4D 병렬 순서 [TP, CP, PP, DP(FSDP)] — 대역폭이 가장 필요한 축을 가장 안쪽(서버 안 NVLink)에 | communication, network-bandwidth | 1 |
| [`pipeline-schedule-control-deps`](../ontology/techniques/pipeline-schedule-control-deps.md) | 파이프라인 병렬 조각(fragment)에 '먼저 실행해야 함' 비교자로 제어 의존을 넣고 위상 정렬로 1F1B 등 스케줄을 구현, 이후 제어 의존 제거 | activation-memory, gpu-idle | 1 |
| [`pp-stage-layer-balancing`](../ontology/techniques/pp-stage-layer-balancing.md) | PP 첫·마지막 스테이지에서 트랜스포머 층 하나씩 빼서 임베딩·출력층 메모리·계산 균형, 마이크로배치 수 N 을 스테이지 수와 무관하게 | load-imbalance, memory-capacity | 1 |
| [`redundant-expert-replication`](../ontology/techniques/redundant-expert-replication.md) | 부하 통계로 가장 무거운 논리 전문가를 반복 복제(최대 부하/복제수 최소화)해 물리 전문가 슬롯을 채운다 | load-imbalance, straggler | 1 |
| [`rollout-dp-over-tp`](../ontology/techniques/rollout-dp-over-tp.md) | 롤아웃은 TP 를 줄이고 복제본(DP)을 늘려 처리량 우선, gpu_memory_utilization 0.5~0.7 | communication, kv-cache-memory | 1 |
| [`sequence-parallelism`](../ontology/techniques/sequence-parallelism.md) | TP의 all-reduce를 reduce-scatter + all-gather로 쪼개 LayerNorm·dropout 구간 활성을 시퀀스 축으로 분할 | activation-memory | 1 |
| [`sharding-propagation-priority`](../ontology/techniques/sharding-propagation-priority.md) | 분할 전파를 중첩 루프 계층(사용자 우선순위 반복 → 연산 우선순위(원소별·reshape 먼저, dot·reduce 나중) → 충돌 해소 공격적 전파 → 무충돌 기본 전파)으로 진행 | communication, developer-time, memory-capacity | 1 |
| [`shift-buffer-spmd-pipeline`](../ontology/techniques/shift-buffer-spmd-pipeline.md) | 파이프라인 단계 차원을 메시 축에 샤딩한 상태 버퍼를 매 반복 오른쪽 1칸 시프트(jnp.pad)+where 로 입력 주입 → 하나의 SPMD 루프로 PP, 반복수 = M+S-1 | communication, gpu-idle | 1 |
| [`tensor-parallel-newton-schulz`](../ontology/techniques/tensor-parallel-newton-schulz.md) | 텐서 병렬로 쪼갠 행렬의 직교화 — 분산 Frobenius 노름 all_reduce, duplicated/distributed 모드 | communication, compute-bound | 1 |
| [`tensor-parallelism`](../ontology/techniques/tensor-parallelism.md) | Linear 가중치를 열/행으로 나눠(Column/RowParallelLinear) GPU 간 all-reduce 한 번으로 MLP·어텐션 블록 분할 | communication, memory-capacity | 1 |
| [`vocab-parallel-cross-entropy`](../ontology/techniques/vocab-parallel-cross-entropy.md) | 어휘 차원을 TP 랭크로 나눈 로짓에서 최대·합·정답 로짓만 all-reduce해 전체 로짓 gather 없이 CE 계산 | activation-memory, communication | 1 |

## memory-saving

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`liveness-buffer-reuse`](../ontology/techniques/liveness-buffer-reuse.md) | 할당 계획기가 텐서 생존 구간으로 버퍼 재사용 인덱스를 만들고, 반복 실행의 메모리 패턴을 기록해 한 번에 큰 블록 할당 | cache-miss, gpu-idle, host-sync, launch-overhead, memory-bandwidth, memory-capacity | 8 |
| [`selective-activation-recompute`](../ontology/techniques/selective-activation-recompute.md) | 활성 저장 vs 재계산 트레이드오프를 FLOPs·메모리로 계산 | activation-memory, compute-bound, memory-capacity | 8 |
| [`cpu-offload-optimizer`](../ontology/techniques/cpu-offload-optimizer.md) | 옵티마이저 상태와 스텝을 CPU 로(기울기도 선택적으로) | gpu-idle, memory-capacity, optimizer-state-memory, pcie-transfer | 4 |
| [`rollout-sleep-offload`](../ontology/techniques/rollout-sleep-offload.md) | 학습 엔진과 생성 엔진을 같은 GPU 에 두고 단계마다 한쪽 상태를 CPU 로 내려 교대 | gpu-idle, kv-cache-memory, memory-capacity | 4 |
| [`static-memory-arena-planning`](../ontology/techniques/static-memory-arena-planning.md) | 실행 전 수명 기반으로 모든 중간 텐서 오프셋을 한 덩어리 arena에 배치(지연 할당) | memory-capacity, memory-roundtrip | 4 |
| [`activation-checkpoint-cpu-offload`](../ontology/techniques/activation-checkpoint-cpu-offload.md) | 활성 체크포인트 모드 sel/full/offload 와 적용 층 수(MP_AC_LAYERS) 선택 | activation-memory, memory-capacity | 3 |
| [`buffer-donation`](../ontology/techniques/buffer-donation.md) | train_step 을 jit(donate_argnames=("state",)) | memory-capacity, memory-roundtrip | 3 |
| [`recompute-in-backward`](../ontology/techniques/recompute-in-backward.md) | 역전파에서 저장한 L로 P를 다시 계산(활성 저장 대신 재계산) | activation-memory, memory-bandwidth | 3 |
| [`scan-microbatch-accumulation`](../ontology/techniques/scan-microbatch-accumulation.md) | 배치를 num_microbatches 로 나눠 기울기 누적(fori_loop) | activation-memory, memory-capacity, recompilation | 3 |
| [`activation-offload-saved-tensor-hooks`](../ontology/techniques/activation-offload-saved-tensor-hooks.md) | 활성 오프로드 — 통신 전용 스트림 + 고정 메모리 + 최근 N 개 GPU 보관(stash) | activation-memory, gpu-idle, pcie-transfer | 2 |
| [`deterministic-address-host-offload`](../ontology/techniques/deterministic-address-host-offload.md) | 해시 주소가 forward 전에 정해지므로 표를 호스트 메모리에 두고 비동기 프리페치 | memory-capacity, pcie-transfer | 2 |
| [`lora-low-rank-adapter`](../ontology/techniques/lora-low-rank-adapter.md) | 기반 가중치를 얼리고 W + (alpha/r)·B·A 저랭크 어댑터만 학습 | memory-capacity, optimizer-state-memory | 2 |
| [`mmap-weights-low-memory`](../ontology/techniques/mmap-weights-low-memory.md) | 가중치·KV 캐시를 mmap으로 두어 메모리 부족 시 디스크로 넘김 | memory-capacity, serialization | 2 |
| [`offline-memory-plan`](../ontology/techniques/offline-memory-plan.md) | 호스트에서 계산한 텐서 오프셋을 모델 메타데이터·C 구조체로 넣어 런타임 플래너 제거 | developer-time, launch-overhead, memory-capacity | 2 |
| [`optimizer-step-in-backward`](../ontology/techniques/optimizer-step-in-backward.md) | 파라미터별 기울기가 나오자마자 옵티마이저 스텝을 걸고 기울기 버퍼 해제 | memory-capacity, optimizer-state-memory | 2 |
| [`per-head-attention-chunking`](../ontology/techniques/per-head-attention-chunking.md) | 헤드별 + 쿼리 시퀀스 512 단위 청크 어텐션(SPLIT_EINSUM_V2), 짧으면 v1로 폴백 | cache-miss, memory-capacity | 2 |
| [`quantized-optimizer-state`](../ontology/techniques/quantized-optimizer-state.md) | Adam 1·2차 모멘트를 블록별 스케일 + 동적 코드표(qmap) 8비트/4비트 또는 FP8 로 저장, 갱신은 FP32 로 풀어 lerp 후 재양자화하는 단일 파라미터 함수를 torch.compile(fullgraph) | memory-bandwidth, optimizer-state-memory | 2 |
| [`rematerialize-to-peak-memory`](../ontology/techniques/rematerialize-to-peak-memory.md) | 파이프라인 단계의 순전파 조각을 역전파 사용자 직전에 복제해 활성값 저장 대신 재계산(선택적으로 소비 조각에 병합) | activation-memory, memory-capacity | 2 |
| [`sequential-layer-calibration-offload`](../ontology/techniques/sequential-layer-calibration-offload.md) | 층 단위 보정 + 층 입력/출력 캐시를 디스크 기반 시퀀스로(DiskBackedLayerOutputSequence), 끝난 층은 디스크로 오프로드 | correctness-risk, memory-capacity | 2 |
| [`activation-checkpoint-primitive`](../ontology/techniques/activation-checkpoint-primitive.md) | checkpoint — 순방향 중간값을 버리고 역방향에서 재계산(메모리↔시간 교환) | activation-memory | 1 |
| [`activation-compression`](../ontology/techniques/activation-compression.md) | 저장 활성 압축(Gist), 동기화 전 기울기 압축(DALL·E) | activation-memory, communication | 1 |
| [`chunk-based-heterogeneous-placement`](../ontology/techniques/chunk-based-heterogeneous-placement.md) | 파라미터를 고정 크기 청크로 묶어 통신·이동 단위로 쓰고, 워밍업 스텝 메모리 추적 → 다음 구간 비모델 메모리 예측으로 GPU 여유를 계산해 '가장 늦게 다시 쓰일 청크'부터 CPU로 축출, 다음 청크는 max_prefetch만큼 비동기 프리페치 | memory-capacity, pcie-transfer | 1 |
| [`chunked-entropy-recompute`](../ontology/techniques/chunked-entropy-recompute.md) | 로짓 엔트로피를 [chunk, vocab] 단위로 계산하고 학습 중엔 엔트로피만 재계산 체크포인트 | activation-memory | 1 |
| [`dequant-scratch-buffer-reuse`](../ontology/techniques/dequant-scratch-buffer-reuse.md) | 4비트 가중치 역양자화를 장치별 전역 버퍼 하나에 덮어쓰기 | launch-overhead, memory-capacity | 1 |
| [`dora-detached-norm-cache`](../ontology/techniques/dora-detached-norm-cache.md) | DoRA 가중치 열 노름을 기울기 그래프에서 떼고 캐시 | activation-memory, compute-bound | 1 |
| [`ema-on-cpu-async`](../ontology/techniques/ema-on-cpu-async.md) | 파라미터 EMA 를 CPU 메모리에 두고 스텝 뒤 비동기 갱신 — GPU 메모리·시간 0 | memory-capacity | 1 |
| [`expandable-segments-allocator`](../ontology/techniques/expandable-segments-allocator.md) | PYTORCH_CUDA_ALLOC_CONF=expandable_segments 로 장기 학습 단편화 억제 | memory-capacity | 1 |
| [`expert-specialized-finetuning`](../ontology/techniques/expert-specialized-finetuning.md) | 과제 샘플로 전문가 선택 통계(gate/token 점수)를 모아 누적 top_p 전문가만 학습 파라미터로, 나머지는 register_buffer 로 바꿔 기울기·옵티마이저 상태 자체를 없앤다 | memory-capacity, optimizer-state-memory | 1 |
| [`fixed-buffer-chunked-ep`](../ontology/techniques/fixed-buffer-chunked-ep.md) | 고정 용량 대칭 버퍼 위에서 EP dispatch/combine 을 청크로 나눠 실행(최악 라우팅 불균형에 메모리 비례 안 함) | load-imbalance, memory-capacity | 1 |
| [`fp8-activation-storage-only`](../ontology/techniques/fp8-activation-storage-only.md) | 계산은 BF16, 역전파용 저장 활성만 FP8-E4M3(1x128 타일, FP32 스케일)로 + 나머지 활성 CPU offload(복사 엔진) | activation-memory | 1 |
| [`fx-subgraph-sequential-calibration`](../ontology/techniques/fx-subgraph-sequential-calibration.md) | torch.fx 로 모델을 추적해 '순차 대상' 모듈 경계로 부분그래프 분할, 부분그래프 하나씩 보정·압축하고 출력만 다음 부분그래프로 전달(추적 불가 코드는 AST 자동 래핑) | developer-time, memory-capacity | 1 |
| [`ghost-norm-per-example-clipping`](../ontology/techniques/ghost-norm-per-example-clipping.md) | custom_vjp 로 역전파 중 per-example 기울기 노름만 계산(per-example 기울기 미생성), 2패스 DP-SGD | activation-memory, memory-capacity | 1 |
| [`grad-in-forward-inplace`](../ontology/techniques/grad-in-forward-inplace.md) | 손실 순방향 커널에서 로짓 버퍼 자리에 기울기를 제자리로 써 두고, 역전파는 grad_output 스칼라 곱만(1.0 이면 생략) | activation-memory, launch-overhead, memory-roundtrip | 1 |
| [`inplace-broadcast-update`](../ontology/techniques/inplace-broadcast-update.md) | 출력 구조체 필드를 제자리 융합 브로드캐스트(.=)로 갱신해 스텝당 할당 없음 | memory-roundtrip | 1 |
| [`inplace-depthwise-channel-buffer`](../ontology/techniques/inplace-depthwise-channel-buffer.md) | depthwise 합성곱을 채널 하나씩 임시 버퍼로 복사 후 출력을 입력 자리에 덮어쓰기 | memory-capacity | 1 |
| [`interpolate-instead-of-store`](../ontology/techniques/interpolate-instead-of-store.md) | 세 번째 수열(x)을 저장하지 않고 y·z 의 lerp 로 왕복 복원해 메모리를 기본 옵티마이저와 같게 | optimizer-state-memory | 1 |
| [`layerwise-weight-offload-hook`](../ontology/techniques/layerwise-weight-offload-hook.md) | AlignDevicesHook — 모듈 forward 직전 weights_map(CPU/디스크)에서 실행 장치로 가중치를 올리고 직후 meta 로 되돌려, GPU 에는 한 모듈분 가중치만 상주 | memory-capacity, pcie-transfer | 1 |
| [`lisa-random-layer-activation`](../ontology/techniques/lisa-random-layer-activation.md) | LISA — 일정 스텝마다 무작위 n 개 층만 requires_grad 로 켜 전체 파라미터 학습의 옵티마이저 상태·기울기 메모리를 일부 층으로 제한 | memory-capacity, optimizer-state-memory | 1 |
| [`lowbit-int32-bitpack`](../ontology/techniques/lowbit-int32-bitpack.md) | n비트 정수 가중치를 int8/16/32/64 컨테이너에 마스크·시프트·OR 로 묶고(n_pack=컨테이너 비트/n) 역방향은 왼쪽 시프트 후 산술 오른쪽 시프트로 풀기 | host-sync, memory-capacity | 1 |
| [`merge-adapter-for-inference`](../ontology/techniques/merge-adapter-for-inference.md) | 추론 전 어댑터를 기반 가중치에 병합해 추가 지연 0 | latency-bound, launch-overhead | 1 |
| [`min-cut-fusion-boundary-remat`](../ontology/techniques/min-cut-fusion-boundary-remat.md) | 생산자 융합→소비자 융합 사이에 넘길 텐서 집합을 최소 컷(igraph)으로 골라 나머지는 소비자 쪽에서 재계산, 행렬곱·축소·난수 출력은 반드시 저장 | activation-memory, memory-bandwidth | 1 |
| [`next-obs-dedup-replay`](../ontology/techniques/next-obs-dedup-replay.md) | optimize_memory_usage - next_obs 를 별도 저장하지 않고 obs[(i+1)%N] 로 재사용 | memory-capacity | 1 |
| [`oom-adaptive-microbatch`](../ontology/techniques/oom-adaptive-microbatch.md) | device_train_microbatch_size='auto' — CUDA OOM 을 잡아 마이크로배치를 반으로 줄여 같은 스텝 재실행, 다른 랭크 OOM 도 동기화 | developer-time, memory-capacity | 1 |
| [`paged-optimizer-unified-memory`](../ontology/techniques/paged-optimizer-unified-memory.md) | 옵티마이저 상태를 cudaMallocManaged 통합 메모리에 두고 필요 시 prefetch | memory-capacity, pcie-transfer | 1 |
| [`patch-based-inference`](../ontology/techniques/patch-based-inference.md) | 메모리 많이 쓰는 앞 단계를 공간 패치 단위로 실행(수용 영역만큼 겹쳐 재계산) | activation-memory, memory-capacity | 1 |
| [`persistent-transient-allocation`](../ontology/techniques/persistent-transient-allocation.md) | 범위 밖에서 크기가 인자로 정해지는 임시 배열을 호출마다 할당하지 않고 SDFG 수명 동안 한 번만 할당(영구화), 작은 배열은 스택으로 | launch-overhead, memory-roundtrip | 1 |
| [`pipeline-output-pseudo-free`](../ontology/techniques/pipeline-output-pseudo-free.md) | 다음 단계로 보낸 출력 텐서의 .data를 1원소로 바꿔 메모리 해제하고, C++ autograd 엔진을 직접 호출해 shape 검사 우회 | activation-memory | 1 |
| [`readonly-model-view-for-offload`](../ontology/techniques/readonly-model-view-for-offload.md) | GPU/NPU로 가중치를 옮기는 모델은 모델 파일 뷰를 읽기 전용으로 두어 copy-on-write 커밋 메모리 낭비 방지 | memory-capacity | 1 |
| [`remat-policy`](../ontology/techniques/remat-policy.md) | jax.checkpoint 정책으로 저장/재계산/CPU 오프로드 선택 | activation-memory | 1 |
| [`remat-policy-autosearch`](../ontology/techniques/remat-policy-autosearch.md) | 텐서별 remat/offload/device 설정을 바꿔 가며 컴파일 메모리 추정으로 '맞는 최대 배치 + 최소 재계산' 정책을 이분 탐색 | activation-memory, developer-time, memory-capacity | 1 |
| [`row-batched-dense-assembly`](../ontology/techniques/row-batched-dense-assembly.md) | N×N 영향계수를 행 블록(batch_size) 단위 batch_function 으로 계산해 중간 텐서 메모리 상한을 둠 | memory-capacity | 1 |
| [`save-rstd-recompute-norm`](../ontology/techniques/save-rstd-recompute-norm.md) | RMSNorm 은 행당 역표준편차 스칼라만 저장하고 역전파에서 정규화 값 재계산 | activation-memory, memory-bandwidth | 1 |
| [`selective-log-softmax-loop`](../ontology/techniques/selective-log-softmax-loop.md) | log_softmax→gather 를 행 루프·logsumexp 로 바꿔 피크 메모리 축소 | activation-memory | 1 |
| [`stateless-philox-rng-recompute`](../ontology/techniques/stateless-philox-rng-recompute.md) | uniform 난수를 (seed, offset) 받는 상태 없는 Philox 로 바꿔 dropout 마스크를 저장하지 않고 역전파에서 재생성 | activation-memory, memory-bandwidth | 1 |
| [`storage-folding-ring-buffer`](../ontology/techniques/storage-folding-ring-buffer.md) | 생산자 버퍼를 소비자가 필요로 하는 창 크기로 접어(모듈로 인덱스 링 버퍼) 캐시에 상주, 레지스터 할당이면 벡터폭 배수로 올림 | cache-miss, memory-bandwidth, memory-capacity | 1 |
| [`weight-size-bisect-chunking`](../ontology/techniques/weight-size-bisect-chunking.md) | 누적 가중치 크기로 그래프를 반 나눠 두 모델로 분할, 경계에 fp32 캐스트·출력 대조 | memory-capacity | 1 |

## communication-overlap

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`ddp-no-sync-grad-accumulation`](../ontology/techniques/ddp-no-sync-grad-accumulation.md) | 기울기 누적 중간 스텝은 DDP no_sync 로 all-reduce 생략 | communication, host-sync | 6 |
| [`bucketed-grad-reduce-overlap`](../ontology/techniques/bucketed-grad-reduce-overlap.md) | 파라미터·기울기를 연속 버퍼로 두고 버킷 단위로 기울기가 준비되는 즉시 async reduce-scatter/all-reduce 발행(_coalescing_manager) | communication, gpu-idle, latency-bound, launch-overhead | 4 |
| [`dual-microbatch-comm-overlap`](../ontology/techniques/dual-microbatch-comm-overlap.md) | 프리필은 마이크로배치 2개 교대, 디코드는 어텐션을 두 단계로 쪼갠 5단 파이프라인으로 통신을 숨김 | communication, gpu-idle | 4 |
| [`latency-hiding-scheduler`](../ontology/techniques/latency-hiding-scheduler.md) | 하드웨어 세대별 기본 XLA 옵션 — latency hiding scheduler(재실행 2회), async all-gather/collective-permute/집합통신 융합, compute-collective 겹침, scoped VMEM 한도 상향, 호스트 전송 겹침 한도 24 | communication, gpu-idle, memory-capacity | 4 |
| [`low-precision-communication`](../ontology/techniques/low-precision-communication.md) | 통신 페이로드를 FP8(+스케일)로 보내 전송 바이트 절반 | communication, network-bandwidth | 4 |
| [`collective-matmul-ring-overlap`](../ontology/techniques/collective-matmul-ring-overlap.md) | 텐서 병렬 all-gather/reduce-scatter를 GEMM과 겹치고 NCCL 채널·CTA 수를 고정 | communication, network-bandwidth | 3 |
| [`cross-layer-fsdp-prefetch`](../ontology/techniques/cross-layer-fsdp-prefetch.md) | scan 층 루프를 jax.custom_vjp 파이프라인으로 바꿔 정방향은 W(k+1) all-gather ‖ 층 k 계산, 역방향은 W(k-1) all-gather ‖ 층 k 재계산+vjp, 선택적으로 dW(k+1) reduce-scatter 지연 겹침 | communication, gpu-idle, latency-bound | 3 |
| [`gpu-initiated-rdma`](../ontology/techniques/gpu-initiated-rdma.md) | 전문가 부하 allreduce 를 torch.distributed 대신 커널 안에서 NVSHMEM putmem_signal(노드 간) + NVLink 시스템 원자 플래그(노드 내)로 수행하고 cg::this_grid().sync() 로 이어 붙임 | communication, host-sync, latency-bound | 3 |
| [`tp-comm-wgrad-overlap`](../ontology/techniques/tp-comm-wgrad-overlap.md) | 역전파에서 입력 all-gather/dgrad reduce-scatter를 async로 먼저 띄우고 그 사이 dgrad·wgrad GEMM 실행(CUDA_DEVICE_MAX_CONNECTIONS=1로 발행 순서 보장) | communication, gpu-idle | 3 |
| [`bucketed-weight-broadcast-pipeline`](../ontology/techniques/bucketed-weight-broadcast-pipeline.md) | 학습→롤아웃 가중치 동기화를 고정 크기 버킷 2개(송·수신 겹치기)로 스트리밍 브로드캐스트 | communication, gpu-idle, memory-capacity, pcie-transfer | 2 |
| [`comm-fused-tile-scheduler-local-first`](../ontology/techniques/comm-fused-tile-scheduler-local-first.md) | AllGather+GEMM 타일 순서를 내 랭크 조각부터 시작하도록 회전(도착 순서 = 계산 순서) | communication, gpu-idle | 2 |
| [`flat-grad-single-allreduce`](../ontology/techniques/flat-grad-single-allreduce.md) | 모든 파라미터 기울기를 하나의 평탄 버퍼로 cat 해 all_reduce 1회 | communication, launch-overhead | 2 |
| [`all-to-all-megabatch-unshard`](../ontology/techniques/all-to-all-megabatch-unshard.md) | 샤딩된 행렬 묶음을 all-to-all 한 번으로 '모으기+분배' 하고 랭크마다 다른 행렬 전체를 계산 | communication, compute-bound | 1 |
| [`bf16-grad-reduce`](../ontology/techniques/bf16-grad-reduce.md) | 기울기 reduce를 BF16으로, 파라미터 gather를 FP8로 해 DP 통신량 절감(DP≥128 링 알고리즘은 수치 주의, SHARP는 안전) | communication, network-bandwidth | 1 |
| [`collective-combine-threshold`](../ontology/techniques/collective-combine-threshold.md) | all-gather/reduce-scatter/all-reduce 결합 임계 바이트 조정 | communication, launch-overhead | 1 |
| [`collective-pipeliner-next-iter`](../ontology/techniques/collective-pipeliner-next-iter.md) | 층 반복 while 루프에서 집합통신을 다음 반복으로 밀어 다음 층 계산 전체와 겹침(루프 peeling) | communication | 1 |
| [`comm-compute-reorder`](../ontology/techniques/comm-compute-reorder.md) | 컴파일러 스케줄러가 집합통신을 앞당기고 wait 를 늦춰 독립 계산과 겹침(최대 메모리 증가 시 중단) | communication, memory-capacity | 1 |
| [`comm-sm-budget-warp-specialized-a2a`](../ontology/techniques/comm-sm-budget-warp-specialized-a2a.md) | all-to-all 커널을 132 SM 중 20 SM(10 채널)만 쓰게 하고 워프 특화(IB 송신·IB→NVLink 전달·NVLink 수신 워프 수 동적 조정), 맞춤 PTX·청크 크기 튜닝으로 L2 사용 축소 | communication, compute-bound | 1 |
| [`communication-overlap-streams`](../ontology/techniques/communication-overlap-streams.md) | all-gather 복사(전용 memcpy 스트림)와 순위별 matmul(두 계산 스트림 번갈아)을 겹침 | communication, gpu-idle | 1 |
| [`copy-engine-collective-matmul-decompose`](../ontology/techniques/copy-engine-collective-matmul-decompose.md) | Async TP — all-gather+matmul 을 피어별 조각 matmul 로 쪼개고 전송은 SymmetricMemory + cudaMemcpyAsync(복사 엔진, SM 0개), 두 스트림 교대로 웨이브 양자화 손실 상쇄 | communication, gpu-idle | 1 |
| [`cpu-issued-rdma-zero-sm-comm`](../ontology/techniques/cpu-issued-rdma-zero-sm-comm.md) | RDMA PostSend 를 CPU 스레드가 발행해 통신에 GPU SM 0개 사용 | communication, compute-bound | 1 |
| [`deferred-epilogue-overlap`](../ontology/techniques/deferred-epilogue-overlap.md) | 통신을 먼저 발행하고 결과가 필요한 지점에서 wait 할 때 에필로그(복사·감산)를 실행 | communication, host-sync | 1 |
| [`deferred-grad-reduce-scatter`](../ontology/techniques/deferred-grad-reduce-scatter.md) | layer k 의 기울기 reduce-scatter 를 scan carry 로 넘겨 layer k-1 재계산+VJP 와 겹침(피크 4층) | communication | 1 |
| [`domino-ep-microbatch-overlap`](../ontology/techniques/domino-ep-microbatch-overlap.md) | 한 MoE 층 호출에 같은 모양 마이크로배치 여럿을 넣고 단계별로 번갈아 돌려(attn·gate→pre-dispatch→dispatch→expert→combine) 한 배치의 EP dispatch/combine 통신을 다른 배치의 전문가 계산 뒤에 숨김 | communication, gpu-idle | 1 |
| [`dp-allgather-prefetch-rs-per-chunk`](../ontology/techniques/dp-allgather-prefetch-rs-per-chunk.md) | ZeRO all-gather 를 반복 시작에 데이터 적재와 겹쳐 미리, reduce-scatter 는 모델 청크 역전파마다 즉시 | communication | 1 |
| [`ep-etp-token-group-overlap`](../ontology/techniques/ep-etp-token-group-overlap.md) | MoE 에 ETP·EDP 그룹을 따로 두고 토큰 그룹 단위로 all-to-all 과 전문가 계산을 겹침 | communication | 1 |
| [`ep-overlap-more-warmup-microbatches`](../ontology/techniques/ep-overlap-more-warmup-microbatches.md) | interleaved 1F1B 의 warm-up 마이크로배치 수를 늘려 EP all-to-all 을 계산과 겹치고 wgrad 분리로 PP 통신 겹침 | communication | 1 |
| [`explicit-reshard-to-collectives`](../ontology/techniques/explicit-reshard-to-collectives.md) | 전파 뒤 피연산자 분할이 연산 요구와 다른 곳에 명시적 reshard 를 넣고, reshard 를 all-gather·all-to-all·reduce-scatter 등 집합통신으로 하강 | communication | 1 |
| [`fsdp-prefetch-limit-allgathers`](../ontology/techniques/fsdp-prefetch-limit-allgathers.md) | FSDP backward_prefetch=BACKWARD_PRE + limit_all_gathers + bf16 MixedPrecision + HYBRID_SHARD | communication, memory-capacity | 1 |
| [`gdr-rdma-swap-in`](../ontology/techniques/gdr-rdma-swap-in.md) | KV 블록처럼 잘게 쪼개진 H2D 복사를 CUDA 복사 엔진 대신 GPUDirect RDMA NIC 로 — PCIe 를 채우고 SM 을 쓰지 않음; 층별로 forward 와 겹침 | gpu-idle, pcie-transfer | 1 |
| [`generator-async-comm-overlap`](../ontology/techniques/generator-async-comm-overlap.md) | 파이썬 제너레이터 yield 를 통신 지점으로 써서 여러 배치의 계산·통신을 교차 실행 | communication, host-sync | 1 |
| [`hierarchical-2d-all-to-all`](../ontology/techniques/hierarchical-2d-all-to-all.md) | 2DH all-to-all — 노드 안(NVLink)에서 먼저 모으고 노드 간은 큰 메시지로 한 번 | communication, network-bandwidth | 1 |
| [`low-rank-compressed-dp-sync`](../ontology/techniques/low-rank-compressed-dp-sync.md) | 데이터 병렬 기울기 all-reduce 대신 저랭크 행렬만 동기화(PowerSGD 계열, 결과 동일) | communication, network-bandwidth | 1 |
| [`moe-comm-gemm-reschedule-hfusion`](../ontology/techniques/moe-comm-gemm-reschedule-hfusion.md) | MoE layer0 은 M 축, layer1 은 N 축으로 타일 재배치 + 통신 전용 CTA 를 수평 융합(Comet) | communication, load-imbalance | 1 |
| [`nvls-multimem-reduce`](../ontology/techniques/nvls-multimem-reduce.md) | NVSwitch 멀티캐스트 multimem.ld_reduce 로 스위치에서 감산(NVLS) | communication, memory-bandwidth | 1 |
| [`optimizer-comm-schedule-overlap`](../ontology/techniques/optimizer-comm-schedule-overlap.md) | 옵티마이저 step 안에서 뱅크별 reduce_scatter → 갱신 → all_gather 순서를 명시적으로 짜고 희소 행 교환을 그 사이에 끼워 통신 겹침 | communication | 1 |
| [`p2p-weight-transfer-elastic-join`](../ontology/techniques/p2p-weight-transfer-elastic-join.md) | 새로 합류한 추론 인스턴스는 기존 인스턴스 CPU 에서 RDMA P2P(Mooncake transfer engine)로 가중치 수신, 송수신 쌍별 버킷 배정 최적화 | load-imbalance, network-bandwidth | 1 |
| [`planned-cross-sharding-param-sync`](../ontology/techniques/planned-cross-sharding-param-sync.md) | 학습↔추론 서로 다른 샤딩 간 가중치 동기화 계획을 초기화 때 한 번 만들어 검증 후 매 반복 재사용 | communication, gpu-idle | 1 |
| [`pod-level-dp-chunked-dcn-flows`](../ontology/techniques/pod-level-dp-chunked-dcn-flows.md) | 포드 내 12-way 모델 x 256-way FSDP, 포드 간 2-way DP; 호스트 1:1 기울기 전송을 작은 청크·다중 흐름으로 쪼개 DCN 혼잡 완화 | communication, network-bandwidth | 1 |
| [`reduce-scatter-in-gemm-epilogue`](../ontology/techniques/reduce-scatter-in-gemm-epilogue.md) | GEMM 에필로그에서 타일 결과를 해당 랭크 버퍼로 바로 원격 쓰기(GEMM+ReduceScatter 융합) | communication, memory-roundtrip | 1 |
| [`shard-to-shard-reshard-refit`](../ontology/techniques/shard-to-shard-reshard-refit.md) | 학습 랭크는 자기 샤드만 보내고 생성 랭크는 (다르게 병렬화된) 자기 샤드 바이트만 받는 M-to-N 리샤드 refit | communication, memory-capacity | 1 |
| [`sliced-step-fifo-pipeline`](../ontology/techniques/sliced-step-fifo-pipeline.md) | 버퍼를 NCCL_STEPS 칸 FIFO 로 나누고 head/tail 크레딧으로 슬라이스 단위 파이프라인 | communication, memory-roundtrip | 1 |
| [`sparse-delta-weight-sync`](../ontology/techniques/sparse-delta-weight-sync.md) | 이전 동기화 대비 바뀐 원소의 위치(int32)+값만 전송하고 해시 체크섬 | communication, network-bandwidth | 1 |
| [`sparsecore-collective-offload`](../ontology/techniques/sparsecore-collective-offload.md) | 집합통신을 SparseCore 로 오프로드(v7x), EP 토큰 통신은 SC0·FSDP 는 SC1 에 고정해 큐 분리; v5p/v6e 는 continuation fusion | communication, lock-contention | 1 |
| [`streaming-diloco-fragment-sync`](../ontology/techniques/streaming-diloco-fragment-sync.md) | 모델을 조각으로 나눠 조각마다 다른 오프셋에 바깥(outer) 동기화, 동기화는 별도 스트림에서 sync_delay 스텝만큼 늦게 적용해 계산과 겹침 | communication, network-bandwidth | 1 |
| [`tile-centric-comm-primitives`](../ontology/techniques/tile-centric-comm-primitives.md) | 타일 단위 wait/consume_token/notify 를 컴파일러 원시연산으로(통신 의존을 데이터 의존으로 표현) | communication, developer-time | 1 |
| [`tile-flag-spin-wait-in-gemm`](../ontology/techniques/tile-flag-spin-wait-in-gemm.md) | GEMM 생산자 워프가 청크별 시스템 플래그를 ld.acquire.sys 로 스핀 대기 후 TMA 적재 | communication, host-sync | 1 |
| [`tp-batch-split-overlap`](../ontology/techniques/tp-batch-split-overlap.md) | Domino — 배치를 독립 조각으로 나눠 한 조각의 TP 통신을 다른 조각 계산과 겹침 | communication | 1 |

## async-pipelining

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`multistage-async-copy-pipeline`](../ontology/techniques/multistage-async-copy-pipeline.md) | 주석 붙은 루프를 생산자(적재)·소비자(계산) 단계로 나눈 소프트웨어 파이프라인으로 재작성(버퍼 다중 버전 floormod 인덱싱) | gpu-idle, latency-bound, memory-bandwidth, register-pressure | 14 |
| [`async-prefetch-overlap`](../ontology/techniques/async-prefetch-overlap.md) | 파이프라인 실행기가 다음 배치를 미리 계산해 큐(prefetch_queue_depth, 기본 2)에 쌓음 | dataloader-stall, gpu-idle, host-sync, network-bandwidth, pcie-transfer, preprocessing-cost | 11 |
| [`async-rollout-off-policy`](../ontology/techniques/async-rollout-off-policy.md) | 생성 액터와 학습 액터를 Ray 큐로 분리하고 롤아웃 슬롯 토큰으로 최대 지연 제한 | gpu-idle, straggler, tail-latency | 6 |
| [`warp-specialized-pingpong`](../ontology/techniques/warp-specialized-pingpong.md) | 워프 특화 — TMA 생산자 워프그룹 + wgmma 소비자 워프그룹 2개, 핑퐁(서로 다른 타일, 에필로그와 MMA 겹침) | gpu-idle, latency-bound, register-pressure, tensor-core-underuse | 5 |
| [`warp-specialized-producer-consumer`](../ontology/techniques/warp-specialized-producer-consumer.md) | 워프그룹을 역할별로 나눔 — TMA 적재 워프 + QK GMMA·softmax 워프그룹 + PV GMMA 워프그룹 | gpu-idle, latency-bound, memory-bandwidth, tensor-core-underuse | 5 |
| [`tma-multicast-cluster`](../ontology/techniques/tma-multicast-cluster.md) | 클러스터 1x2/2x1 TMA 멀티캐스트, 단 1웨이브 이하면 비활성 | memory-bandwidth | 4 |
| [`double-buffered-sampling`](../ontology/techniques/double-buffered-sampling.md) | 워커의 env 를 k 개 split 으로 나눠 한 split 이 추론을 기다리는 동안 다른 split 시뮬 | host-sync, tail-latency | 2 |
| [`epilogue-pipelining`](../ontology/techniques/epilogue-pipelining.md) | 에필로그(TMEM→레지스터→smem→TMA store)를 다음 타일 메인루프와 파이프라인 | gpu-idle, latency-bound, memory-bandwidth, tensor-core-underuse | 2 |
| [`overlap-cpu-schedule-gpu-forward`](../ontology/techniques/overlap-cpu-schedule-gpu-forward.md) | GPU 가 배치 N 을 도는 동안 CPU 가 배치 N+1 을 스케줄, 다음 입력 토큰은 GPU 버퍼(FutureMap)에서 직접 가져옴 | gpu-idle, host-sync, python-overhead | 2 |
| [`render-thread-decoupling`](../ontology/techniques/render-thread-decoupling.md) | 솔버·렌더·지표를 별도 스레드로, 공유메모리 제로카피 버퍼 | host-sync, lock-contention, python-overhead, tail-latency | 2 |
| [`smem-double-buffering`](../ontology/techniques/smem-double-buffering.md) | 공유메모리 2중 버퍼로 다음 타일 로드와 현재 타일 계산 겹치기 | latency-bound, memory-bandwidth | 2 |
| [`async-nonblocking-env-polling`](../ontology/techniques/async-nonblocking-env-polling.md) | 원격 환경을 비차단으로 폴링해 준비된 환경만 처리, 모두 미준비면 짧게 sleep | load-imbalance, straggler | 1 |
| [`async-prefetch-offloaded-activations`](../ontology/techniques/async-prefetch-offloaded-activations.md) | CPU 로 오프로드한 보정 중간값을 핀 메모리에 두고, 백그라운드 스레드 1개가 전용 H2D 스트림으로 다음 배치를 non_blocking 업로드 + 이벤트, 계산 스트림은 wait_event + record_stream | gpu-idle, memory-capacity, pcie-transfer | 1 |
| [`async-producer-semaphore-pipeline`](../ontology/techniques/async-producer-semaphore-pipeline.md) | 생산자 Func 을 별도 태스크로 떼어 세마포어로 소비자와 동기화(생산·소비 겹치기, 실패 전파는 태스크 시스템) | gpu-idle, latency-bound | 1 |
| [`async-submit-callback-ring`](../ontology/techniques/async-submit-callback-ring.md) | RunAsync로 입력을 연속 제출하고 완료는 콜백으로 받음 — bufferCount 개 버퍼가 진행 중 작업 수(파이프라인 깊이)를 정함 | gpu-idle, host-sync, latency-bound | 1 |
| [`async-tile-generation-cache`](../ontology/techniques/async-tile-generation-cache.md) | 지형 쿼드트리 타일 메시·충돌체를 AsyncComputeTaskPool 에서 생성, DashMap 캐시 | tail-latency | 1 |
| [`deferred-weight-grad`](../ontology/techniques/deferred-weight-grad.md) | 역전파를 입력 기울기(B)와 가중치 기울기(W)로 나누고 W 계산을 큐에 넣어 버블 자리에서 실행(제로버블) | load-imbalance | 1 |
| [`double-slot-copy-compute-overlap`](../ontology/techniques/double-slot-copy-compute-overlap.md) | 스테이징 복사는 별도 스트림, 슬롯 두 쪽을 번갈아 써서 스텝 w 복사는 w-2 계산과만 충돌 — 짝·홀 이벤트로 순서 보장 | gpu-idle, host-sync, pcie-transfer | 1 |
| [`event-fence-async-chaining`](../ontology/techniques/event-fence-async-chaining.md) | 출력 버퍼에 동기화 이벤트를 붙여 반환 — 호스트 대기 없이 다음 GPU/NPU 단계가 이벤트를 기다림 | gpu-idle, host-sync | 1 |
| [`fine-grained-tma-gemm-pipelining`](../ontology/techniques/fine-grained-tma-gemm-pipelining.md) | 큰 K 블록(64x576)을 TMA 9개(64x64)로 쪼개 각 조각 도착 즉시 GEMM 시작 | gpu-idle, latency-bound | 1 |
| [`intra-warpgroup-softmax-gemm-overlap`](../ontology/techniques/intra-warpgroup-softmax-gemm-overlap.md) | 워프그룹 내 2단 파이프라인 — 반복 n 의 QK^T GEMM 과 n+1 의 PV GEMM 을 비동기 발행하고 그 사이 softmax | latency-bound, register-pressure, tensor-core-underuse | 1 |
| [`l2-bulk-prefetch`](../ontology/techniques/l2-bulk-prefetch.md) | 곧 읽을 가중치·KV 구간을 cp.async.bulk.prefetch.L2 로 L2 에 미리 올림 | latency-bound, memory-bandwidth | 1 |
| [`layer-offload-dual-stream`](../ontology/techniques/layer-offload-dual-stream.md) | 층 단위 CPU 오프로드 — 계산 스트림·로드 스트림 2개와 이벤트로 i층 계산 중 i+1층 가중치 업로드·i-1층 해제를 겹침, 첫 블록은 상주 | gpu-idle, memory-capacity, pcie-transfer | 1 |
| [`loop-unroll-double-buffer`](../ontology/techniques/loop-unroll-double-buffer.md) | 반복 횟수 알려진 루프를 2배 언롤(홀수면 첫 반복 peel)해 반복 간 입력·출력 이중 버퍼링 | communication, memory-roundtrip | 1 |
| [`modulo-scheduled-loop-pipelining`](../ontology/techniques/modulo-scheduled-loop-pipelining.md) | 루프 본문 연산에 단계(stage) 번호를 매겨 프롤로그·정상상태·에필로그로 재작성하는 범용 소프트웨어 파이프라이닝(scf.for) | latency-bound, memory-bandwidth | 1 |
| [`oversample-partial-rollout`](../ontology/techniques/oversample-partial-rollout.md) | 목표보다 많은 그룹을 과샘플링하고 완료 그룹이 차면 나머지를 중단, 접두사를 저장해 다음 롤아웃에 이어 생성 | gpu-idle, straggler, tail-latency | 1 |
| [`page-prefetch-schedule`](../ontology/techniques/page-prefetch-schedule.md) | 에폭 순서를 미리 알고 각 페이지의 첫·마지막 사용 배치를 계산해 슬롯 재사용 + 3 배치 앞 프리페치 | dataloader-stall, memory-capacity | 1 |
| [`parallel-collect-train-threads`](../ontology/techniques/parallel-collect-train-threads.md) | 오프폴리시(SAC/TQC)에서 경험 수집과 기울기 갱신을 두 스레드로 동시 진행 | gpu-idle, wallclock-eval-cost | 1 |
| [`register-double-buffer-ps2r`](../ontology/techniques/register-double-buffer-ps2r.md) | smem→레지스터 적재도 2단(RA/RB[reg_load_idx]) 이중 버퍼로 mma와 겹치기 | latency-bound, register-pressure | 1 |
| [`seamless-rollout-continuous-async-reward`](../ontology/techniques/seamless-rollout-continuous-async-reward.md) | 연속 롤아웃 + 비동기 보상 계산 + 조기 종료로 동적 샘플링 GPU 유휴 제거 | gpu-idle, tail-latency | 1 |
| [`seesaw-split-output-schedule`](../ontology/techniques/seesaw-split-output-schedule.md) | 출력 행렬이 한 워프그룹 레지스터에 안 들어가면 좌우로 나눠 두 워프그룹이 KV 블록 2개를 교차 갱신(시소 스케줄) | register-pressure, tensor-core-underuse | 1 |
| [`streaming-ppo-chunks`](../ontology/techniques/streaming-ppo-chunks.md) | 완료된 롤아웃 그룹 청크부터 가치 순전파·정책 순전파·GAE·정책 역전파를 진행하고 마지막에 한 번만 옵티마이저 스텝 | gpu-idle, tail-latency | 1 |
| [`trace-based-param-prefetch`](../ontology/techniques/trace-based-param-prefetch.md) | ZeRO-3 첫 스텝에 서브모듈 실행 순서를 기록하고 이후 스텝은 그 추적으로 파라미터 all-gather를 미리(prefetch_bucket_sz) 발행, 재사용 거리 안이면 해제 보류 | communication, memory-capacity | 1 |

## low-precision-training

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`bf16-autocast-no-scaler`](../ontology/techniques/bf16-autocast-no-scaler.md) | bf16 지원 GPU면 autocast(bf16) — GradScaler 불필요, fp16일 때만 GradScaler. TF32 matmul/cudnn 허용 | communication, compute-bound, memory-bandwidth, tensor-core-underuse | 4 |
| [`fp8-delayed-scaling`](../ontology/techniques/fp8-delayed-scaling.md) | 텐서별 amax 이력(기본 1024)을 굴려 max/most_recent 로 다음 스텝 스케일 결정 — scale = (FP8_MAX/amax)/2^margin, 모든 텐서를 커널 1회(bulk)로 갱신 | compute-bound, launch-overhead, memory-bandwidth, numerical-drift | 3 |
| [`fp8-fine-grained-block-scaling`](../ontology/techniques/fp8-fine-grained-block-scaling.md) | 활성은 토큰당 128채널 그룹 스케일(amax/448), 가중치는 128x128 블록 스케일로 FP8 E4M3 GEMM, K 루프마다 a_s*b_s 를 곱해 FP32 누적(Triton) | compute-bound, memory-bandwidth, numerical-drift, tensor-core-underuse | 3 |
| [`mxfp8-block-scaled-training`](../ontology/techniques/mxfp8-block-scaled-training.md) | 블록 스케일 양자화 — MXFP8 은 32개마다 E8M0 스케일, NVFP4 는 16개마다 E4M3 스케일 + FP32 전역 스케일; scale=round_up(amax/vmax) | compute-bound, memory-bandwidth, numerical-drift, tensor-core-underuse | 3 |
| [`stochastic-rounding`](../ontology/techniques/stochastic-rounding.md) | 기울기 FP4 양자화에 Philox 난수 비트로 확률적 반올림 — 반올림 편향 제거 | memory-capacity, numerical-drift, optimizer-state-memory | 3 |
| [`fp32-master-weights`](../ontology/techniques/fp32-master-weights.md) | 정방향은 BF16 파라미터, 갱신은 FP32 마스터 사본(샤드만)에서 하고 결과를 BF16로 내려 씀 | communication, numerical-drift | 2 |
| [`fp8-promote-accumulate-fp32`](../ontology/techniques/fp8-promote-accumulate-fp32.md) | wgmma FP8 누산(정밀 제한)을 K 블록마다 CUDA 코어 FP32 레지스터로 승격하며 스케일 곱해 누적 | numerical-drift | 2 |
| [`bf16-autocast-inference`](../ontology/techniques/bf16-autocast-inference.md) | CUDA 에서만 bf16 autocast 추론, CPU 는 명시적 무효 | compute-bound, memory-bandwidth | 1 |
| [`bf16-matmul`](../ontology/techniques/bf16-matmul.md) | A100 이후 GPU 에서 Dense 층 bfloat16 | compute-bound, tensor-core-underuse | 1 |
| [`fp32-lora-grad-bf16-gemm`](../ontology/techniques/fp32-lora-grad-bf16-gemm.md) | LoRA 파라미터·기울기만 FP32, GEMM 입력은 BF16 이고 출력만 FP32(전체 FP32 활성 복사 없음) | memory-capacity, numerical-drift | 1 |
| [`fp8-activation-cache-bf16-moments`](../ontology/techniques/fp8-activation-cache-bf16-moments.md) | FP8 학습에서 역전파용 활성은 FP8(어텐션 뒤 Linear 입력은 E5M6, 2의 거듭제곱 스케일)로 캐시하고 Adam 모멘트는 BF16, 마스터 가중치·기울기는 FP32; 임베딩·출력헤드·게이트·정규화·어텐션은 원래 정밀도 | activation-memory, optimizer-state-memory | 1 |
| [`fp8-dynamic-scaling-granularity`](../ontology/techniques/fp8-dynamic-scaling-granularity.md) | FP8 학습 동적 스케일 입도 레시피 — 텐서별(cuBLAS), 행별(CUTLASS rowwise), 행별 + 가중치 기울기만 고정밀(ROWWISE_WITH_GW_HP) | numerical-drift, tensor-core-underuse | 1 |
| [`fp8-rollout-bf16-train`](../ontology/techniques/fp8-rollout-bf16-train.md) | 학습은 BF16, 롤아웃은 매 정책 갱신 때 블록 FP8 양자화한 가중치로 | memory-bandwidth, tail-latency | 1 |
| [`grad-scaler-skip-detect-no-sync`](../ontology/techniques/grad-scaler-skip-detect-no-sync.md) | GradScaler 스케일 감소로 건너뛴 스텝 감지(첫 스텝 전 get_scale 은 동기화 없음) | host-sync | 1 |
| [`int8-matmul-training-aqt`](../ontology/techniques/int8-matmul-training-aqt.md) | 양자화 einsum: 피연산자 int8 로 lax.dot_general(preferred_element_type=int32), 서로 다른 int dtype 은 최소 공통형으로 맞춤(자동 int32 승격 방지), 그래디언트도 int8 옵션 | compute-bound, tensor-core-underuse | 1 |
| [`intranode-ep-fp8-finegrained-recompute`](../ontology/techniques/intranode-ep-fp8-finegrained-recompute.md) | 노드 내 전문가 병렬 + 메모리 효율 PP 스케줄 + FP8 혼합정밀 + 세밀한 재계산 조합 | activation-memory, communication | 1 |
| [`low-precision-then-heal`](../ontology/techniques/low-precision-then-heal.md) | NVFP4로 대부분 학습하고 막판(HEALING_ITER) FP8/MXFP8로 바꿔 품질 회복 | compute-bound, numerical-drift, tensor-core-underuse | 1 |
| [`low-precision-training`](../ontology/techniques/low-precision-training.md) | StaticCapture 가 autocast(fp16/bf16)+GradScaler 를 그래프 안에 포함, 모델 meta 로 AMP 지원 여부 판정 | compute-bound, memory-bandwidth | 1 |
| [`nvfp4-pretraining-recipe`](../ontology/techniques/nvfp4-pretraining-recipe.md) | NVFP4 사전학습 — 16원소 블록 E4M3 스케일+FP32 텐서 스케일, 가중치 16x16 2D 스케일, Wgrad 입력에만 16x16 랜덤 하다마드, 기울기 확률적 반올림, 선형층 ~16%(앞 2·뒤 8 블록) BF16, 감쇠 직전 BF16 전환 | compute-bound, numerical-drift | 1 |
| [`same-autocast-rollout-update`](../ontology/techniques/same-autocast-rollout-update.md) | 롤아웃 추론과 업데이트에 같은 autocast 를 써 PPO 비율 잡음 방지, 기본은 TF32 | correctness-risk, numerical-drift | 1 |
| [`value-hash-stochastic-rounding`](../ontology/techniques/value-hash-stochastic-rounding.md) | 확률적 반올림 난수를 상태 RNG 대신 값 4개의 비트+위치를 곱·xorshift 해시해 생성 — 결정적이고 상태 없음 | memory-bandwidth, numerical-drift | 1 |
| [`z-loss-logit-regularization`](../ontology/techniques/z-loss-logit-regularization.md) | logsumexp² 항(z-loss, 1e-4)으로 출력 로짓 크기 억제 | numerical-drift | 1 |

## optimizer-design

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`newton-schulz-orthogonalized-update`](../ontology/techniques/newton-schulz-orthogonalized-update.md) | 모멘텀 업데이트를 Newton-Schulz 5차 반복으로 직교화(bf16, SVD 없음) | compute-bound, iteration-count, launch-overhead, sample-efficiency | 6 |
| [`aux-loss-free-bias-balancing`](../ontology/techniques/aux-loss-free-bias-balancing.md) | 라우터 편향은 선택에만, 게이트 가중은 무편향 softmax(DeepSeek-V3 식) | load-imbalance | 3 |
| [`hybrid-optimizer-param-groups`](../ontology/techniques/hybrid-optimizer-param-groups.md) | 파라미터 종류별 옵티마이저 분리(은닉 2D=Muon, 임베딩·헤드·게인·바이어스=AdamW) | developer-time, sample-efficiency | 3 |
| [`update-rms-shape-scaling`](../ontology/techniques/update-rms-shape-scaling.md) | 행렬 업데이트 RMS를 AdamW 수준(0.2~0.4)으로 맞추는 형상별 lr 보정 | developer-time, sample-efficiency | 3 |
| [`gram-prescale-skip-iteration`](../ontology/techniques/gram-prescale-skip-iteration.md) | Gram 행렬 행 노름(AOL)으로 사전 스케일하고 그 Gram 을 첫 반복에 재사용해 5회→4회 | compute-bound, iteration-count | 2 |
| [`schedule-free-averaging`](../ontology/techniques/schedule-free-averaging.md) | 학습률 스케줄 대신 보간·가중 평균 반복(Schedule-Free) — 끝나는 스텝을 몰라도 됨 | developer-time, wallclock-eval-cost | 2 |
| [`amortized-preconditioner-refresh`](../ontology/techniques/amortized-preconditioner-refresh.md) | 비싼 전처리(행렬 역근·고유분해)를 N 스텝마다만 갱신, 시작 전엔 grafting 방법으로 | algorithmic-complexity, compute-bound | 1 |
| [`blocked-preconditioner-max-dim`](../ontology/techniques/blocked-preconditioner-max-dim.md) | 큰 파라미터를 max_preconditioner_dim 블록으로 쪼개고 작은 차원은 병합(merge_small_dims) | algorithmic-complexity, load-imbalance, memory-capacity | 1 |
| [`cautious-update-mask`](../ontology/techniques/cautious-update-mask.md) | 업데이트와 기울기 부호가 다른 성분은 축소(Cautious), weight decay 도 같은 부호일 때만 | sample-efficiency | 1 |
| [`cispo-clip-is-weight`](../ontology/techniques/cispo-clip-is-weight.md) | 토큰 업데이트 대신 중요도 가중치를 클립(stop-grad)해 모든 토큰이 기울기에 기여 | sample-efficiency | 1 |
| [`decoupled-weight-decay-matrix-optimizer`](../ontology/techniques/decoupled-weight-decay-matrix-optimizer.md) | 직교화 옵티마이저에도 decoupled weight decay(대규모 학습 안정성) | numerical-drift | 1 |
| [`factored-second-moment-adafactor`](../ontology/techniques/factored-second-moment-adafactor.md) | 2차 모멘트를 행·열 벡터로 인수분해(min_dim_size_to_factor 이상), decay 0.8, 파라미터 스케일 곱 | optimizer-state-memory | 1 |
| [`global-batch-load-balance-loss`](../ontology/techniques/global-batch-load-balance-loss.md) | MoE 부하 균형 손실을 마이크로배치가 아닌 전역 배치 통계로 | load-imbalance | 1 |
| [`gradient-lowrank-projection`](../ontology/techniques/gradient-lowrank-projection.md) | 기울기를 SVD 상위 r 특이벡터로 투영해 옵티마이저 상태를 저랭크 공간에서 유지, update_proj_gap 마다 부분공간 갱신 | memory-capacity, optimizer-state-memory | 1 |
| [`grpo-group-baseline`](../ontology/techniques/grpo-group-baseline.md) | 질문마다 G 개(64) 답을 샘플해 보상을 (r-mean)/std 로 정규화한 상대 이점을 쓰고 가치망(critic)을 없앰; KL 은 보상이 아니라 손실에 비편향 추정기로 | memory-capacity, sample-efficiency | 1 |
| [`gspo-sequence-level-ratio`](../ontology/techniques/gspo-sequence-level-ratio.md) | 중요도 비율을 길이 정규화 시퀀스 확률비로, 클립도 시퀀스 단위(범위 3e-4/4e-4) | numerical-drift, sample-efficiency | 1 |
| [`lamb-large-batch-fewer-bubbles`](../ontology/techniques/lamb-large-batch-fewer-bubbles.md) | LAMB 로 배치 4배 키워 같은 PP 에서 파이프라인 거품 87.5% 감소 | gpu-idle | 1 |
| [`learning-rate-grafting`](../ontology/techniques/learning-rate-grafting.md) | 방향은 Shampoo, 크기(노름)는 Adam/SGD 업데이트에서 이식(grafting) | developer-time, sample-efficiency | 1 |
| [`loraplus-separate-lr`](../ontology/techniques/loraplus-separate-lr.md) | LoRA+ — B 행렬(와 1차원 파라미터)에 A 보다 lr_ratio 배 큰 학습률 | sample-efficiency | 1 |
| [`multi-token-prediction`](../ontology/techniques/multi-token-prediction.md) | 주 모델 뒤에 순차 MTP 모듈(깊이 D=1, 임베딩·출력 헤드 공유)로 다음다음 토큰도 예측해 학습 신호 밀도를 높이고, 추론에서는 추측 디코딩 초안으로 재사용 | latency-bound, sample-efficiency | 1 |
| [`online-weight-averaging`](../ontology/techniques/online-weight-averaging.md) | 학습 중 poly(1/t 계열)·EMA 가중치 평균을 별도 state_dict 로 유지 | sample-efficiency, wallclock-eval-cost | 1 |
| [`qk-clip-per-head`](../ontology/techniques/qk-clip-per-head.md) | MuonClip — 헤드별 최대 어텐션 logit 이 τ=100 을 넘으면 그 헤드의 Wq·Wk 를 γ=min(1,τ/Smax) 로 사후 축소 | numerical-drift | 1 |
| [`risk-seeking-elite-policy-gradient`](../ontology/techniques/risk-seeking-elite-policy-gradient.md) | 배치 상위 risk_factor 분위 엘리트만으로 정책경사(위험추구 PG) | sample-efficiency | 1 |
| [`rl-keep-routing-and-sampling-mask`](../ontology/techniques/rl-keep-routing-and-sampling-mask.md) | MoE RL 에서 샘플링 때의 전문가 경로와 top-p/top-k 마스크를 학습 forward 에 그대로 재사용, 정책 괴리 큰 음수 이점 서열은 마스킹, KL 은 중요도 보정 비편향 추정 | correctness-risk, numerical-drift | 1 |
| [`rslora-rank-stable-scaling`](../ontology/techniques/rslora-rank-stable-scaling.md) | 랭크 안정 스케일링 alpha/sqrt(r) | sample-efficiency | 1 |
| [`sign-momentum-update`](../ontology/techniques/sign-momentum-update.md) | 업데이트를 부호(sign)로 — 모든 성분 같은 크기, 옵티마이저 상태는 모멘텀 1개 | memory-bandwidth, optimizer-state-memory | 1 |
| [`submatrix-selection-error-feedback`](../ontology/techniques/submatrix-selection-error-feedback.md) | 노름 상위 α 비율 행만 골라 직교화·통신하고 나머지는 오차 피드백으로 누적(Dion2) | communication, compute-bound | 1 |
| [`symmetric-ppo-clip`](../ontology/techniques/symmetric-ppo-clip.md) | PPO 클립 하한을 1-ε 대신 1/(1+ε)로 대칭(로그 공간) 설정 | sample-efficiency | 1 |
| [`unit-norm-weight-projection`](../ontology/techniques/unit-norm-weight-projection.md) | FlashSAC — 옵티마이저 스텝 뒤 선형층 행을 단위 노름으로, 정규화층 가중치를 √d 로 재투영 | numerical-drift, sample-efficiency | 1 |
| [`zero-init-readout`](../ontology/techniques/zero-init-readout.md) | 출력(readout)층과 query 를 0 으로 초기화 | sample-efficiency | 1 |

## scheduling-batching

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`prefill-decode-disaggregation`](../ontology/techniques/prefill-decode-disaggregation.md) | 프리필과 디코드를 다른 인스턴스·다른 병렬도로 분리 | gpu-idle, kv-cache-memory, latency-bound, load-imbalance, memory-bandwidth, tail-latency | 6 |
| [`persistent-tile-scheduler`](../ontology/techniques/persistent-tile-scheduler.md) | 그리드=SM 수 지속 커널 + 호스트가 미리 만든 SM별 타일 순서 표 | cache-miss, gpu-idle, launch-overhead, load-imbalance, tail-latency | 4 |
| [`chunked-prefill-token-budget`](../ontology/techniques/chunked-prefill-token-budget.md) | 청크 프리필 요청 큐 | load-imbalance, memory-capacity, tail-latency | 3 |
| [`continuous-batching`](../ontology/techniques/continuous-batching.md) | 스텝 단위 연속 배칭 | kv-cache-memory, low-occupancy, tail-latency | 3 |
| [`varlen-packed-sequences`](../ontology/techniques/varlen-packed-sequences.md) | 배치를 하나의 평탄 시퀀스로 이어붙이고 cu_seqlens 로 경계 전달 | activation-memory, compute-bound, memory-bandwidth, preprocessing-cost, wallclock-eval-cost | 3 |
| [`central-batched-inference`](../ontology/techniques/central-batched-inference.md) | 액터들의 추론 요청을 모아 batch_size 단위로 장치에서 한 번에 실행, 모자라면 timeout 후 패딩해 고정 형상 유지 | communication, gpu-idle, launch-overhead, recompilation | 2 |
| [`karmarkar-karp-seqlen-balance`](../ontology/techniques/karmarkar-karp-seqlen-balance.md) | 시퀀스 작업량(24576·L + L²)을 Karmarkar-Karp 차분법으로 DP 랭크·마이크로배치에 균등 분할 | load-imbalance, straggler | 2 |
| [`partial-rollout-resume`](../ontology/techniques/partial-rollout-resume.md) | 진행 중 생성을 KV 유지한 채 일시정지하고 가중치 갱신 후 재개(부분 롤아웃) | gpu-idle, straggler, tail-latency | 2 |
| [`backfill-scheduling`](../ontology/techniques/backfill-scheduling.md) | 높은 우선순위 작업의 예약 시작을 늦추지 않는 범위에서 짧은 작업을 빈칸에 채우기 | load-imbalance, straggler | 1 |
| [`batching-strategy-par-iter`](../ontology/techniques/batching-strategy-par-iter.md) | par_iter 배치 크기를 항목수/스레드수로 자동, 상·하한과 스레드당 배치 수 조절 | launch-overhead, load-imbalance | 1 |
| [`cache-aware-scheduling`](../ontology/techniques/cache-aware-scheduling.md) | 대기열을 캐시 접두사 일치 길이 순(LPM)·DFS 가중치로 정렬해 캐시 적중을 최대화 | algorithmic-complexity, kv-cache-memory | 1 |
| [`calibrated-auto-offload`](../ontology/techniques/calibrated-auto-offload.md) | 원소당·FLOP당 CPU 비용 상수를 보정·디스크 저장하고 크기 임계로 CPU/GPU 자동 배치 | launch-overhead, pcie-transfer | 1 |
| [`colocated-sync-vs-disaggregated-async`](../ontology/techniques/colocated-sync-vs-disaggregated-async.md) | 수학·코드 RL 은 공존 동기, agentic(SWE) RL 은 분리 비동기로 과제별 배치 모드 선택 | gpu-idle, tail-latency | 1 |
| [`cost-model-solved-chunk-size`](../ontology/techniques/cost-model-solved-chunk-size.md) | 프리필 청크 크기를 고정하지 않고, 적합한 이차 비용모델 cost(q,c) 를 스텝 시간 예산으로 풀어 최대 q(≤32,768)를 구함; 예산은 DP 그룹 all-reduce MIN | load-imbalance, tail-latency | 1 |
| [`cpu-budget-async-case-runner`](../ontology/techniques/cpu-budget-async-case-runner.md) | asyncio Condition 으로 CPU 예산 안에서 케이스 동시 실행 | load-imbalance, wallclock-eval-cost | 1 |
| [`dynamic-inference-batching`](../ontology/techniques/dynamic-inference-batching.md) | 추론 워커가 최대 25 ms 동안 요청을 모아 한 번에 forward | launch-overhead, low-occupancy | 1 |
| [`head-start-before-workers`](../ontology/techniques/head-start-before-workers.md) | 호출 스레드가 싼 작업부터 먼저 처리하고 headMs(150 ms) 안에 못 끝날 때만 워커를 기동. 이후 워커는 비싼 쪽 끝, 호출 스레드는 싼 쪽 끝에서 와서 만난다 | launch-overhead, load-imbalance, tail-latency | 1 |
| [`kv-event-global-radix-index`](../ontology/techniques/kv-event-global-radix-index.md) | 워커들이 보내는 KV 블록 저장·삭제 이벤트로 라우터가 전역 radix 트리(블록 해시 체인)를 유지해 요청마다 워커별 접두사 겹침 블록 수를 계산, 한 워커만 남으면 조기 종료 | algorithmic-complexity, kv-cache-memory, preprocessing-cost | 1 |
| [`kv-overflow-aware-gpu-sizing`](../ontology/techniques/kv-overflow-aware-gpu-sizing.md) | KV 캐시 넘침(선점·재프리필)이 없을 최소 GPU 수로 실험을 쪼개 병렬 실행 | kv-cache-memory, tail-latency | 1 |
| [`lpt-l2-aware-scheduler`](../ontology/techniques/lpt-l2-aware-scheduler.md) | 인과 어텐션 타일을 가장 긴 작업 우선(LPT)으로 배정하되 K·V 가 L2(32MB)에 들어가는 구역 단위로 스위즐 | cache-miss, load-imbalance | 1 |
| [`m-grouped-contiguous-moe-gemm`](../ontology/techniques/m-grouped-contiguous-moe-gemm.md) | MoE 전문가 GEMM 을 M 축만 그룹화(N·K 고정), 토큰을 블록 크기 정렬로 이어 붙인 contiguous/masked 레이아웃 | launch-overhead, load-imbalance | 1 |
| [`mixed-adapter-batch`](../ontology/techniques/mixed-adapter-batch.md) | 한 배치 안에서 샘플별로 다른 어댑터 적용(하위 배치 인덱싱) | launch-overhead, load-imbalance | 1 |
| [`overprovision-prompts-dynamic-sampling`](../ontology/techniques/overprovision-prompts-dynamic-sampling.md) | 동적 샘플링(전부 맞음/전부 틀림 그룹 폐기)에 대비해 추가 프롬프트를 상한(max_additional_running_prompts)까지 미리 띄우고, 배치가 차면 남은 요청 abort | gpu-idle, sample-efficiency | 1 |
| [`overprovision-stop-at-quota`](../ontology/techniques/overprovision-stop-at-quota.md) | 필요한 인구 수보다 많은 자손(n_offsprings)을 만들어 Pool.imap_unordered 로 완료 순서대로 받고, 수렴한 개체가 population_size 에 도달하면 즉시 풀과 남은 XFOIL/MSES 자식 프로세스를 종료 | straggler, tail-latency | 1 |
| [`plan-run-load-balanced-schedule`](../ontology/techniques/plan-run-load-balanced-schedule.md) | 배치 길이 정보로 CPU 에서 작업 분할 계획(plan)을 세워 페이지 고정 버퍼→비동기 복사, GPU 커널(run)은 계획만 읽음 | host-sync, load-imbalance, preprocessing-cost | 1 |
| [`prefix-trie-packing`](../ontology/techniques/prefix-trie-packing.md) | 공통 접두사를 가진 롤아웃들을 트라이로 접어 공유 토큰은 한 번만 순전파(트리 어텐션) | activation-memory, compute-bound | 1 |
| [`progressive-input-resizing`](../ontology/techniques/progressive-input-resizing.md) | 점진적 해상도 — 0.5배 크기로 시작, 마지막 20%는 원래 크기(4의 배수) | compute-bound | 1 |
| [`repetition-early-truncation`](../ontology/techniques/repetition-early-truncation.md) | 연속 3,000 토큰이 모두 확률 0.99 초과면 롤아웃 조기 종료 | tail-latency | 1 |
| [`slurm-async-submission`](../ontology/techniques/slurm-async-submission.md) | 같은 비동기 API 로 Slurm 클러스터 제출 | wallclock-eval-cost | 1 |
| [`small-message-bypass-path`](../ontology/techniques/small-message-bypass-path.md) | 작은 메시지는 페이싱(타이밍 휠)·혼잡 제어 단계를 건너뛰고 캐시된 QP 로 바로 전송 | latency-bound | 1 |
| [`sort-stride-dynamic-batch`](../ontology/techniques/sort-stride-dynamic-batch.md) | 청크 안에서 길이로 정렬 후 DP 랭크에 스트라이드 분배, 마이크로배치는 그 안의 최대 길이까지만 패딩 | compute-bound, load-imbalance | 1 |
| [`streaming-executor-backpressure`](../ontology/techniques/streaming-executor-backpressure.md) | 단계 사이 큐 적체 / 하류 처리 용량 비율과 객체 저장소 예산으로 상류 작업 발행을 멈추는 역압 | dataloader-stall, load-imbalance, memory-capacity | 1 |
| [`tail-aware-chunk-gating`](../ontology/techniques/tail-aware-chunk-gating.md) | 남은 꼬리가 최소 청크의 절반보다 작아질 선택은 미뤄 작은 마지막 청크(모델 전환 비용) 방지 | gpu-idle, launch-overhead | 1 |
| [`tail-batching-long-rollouts`](../ontology/techniques/tail-batching-long-rollouts.md) | 긴 응답을 낼 프롬프트를 소수의 '긴 라운드'로 몰고 나머지 스텝은 짧은 응답만으로 균형(RollPacker) | gpu-idle, load-imbalance, tail-latency | 1 |
| [`throughput-ranked-op-selection`](../ontology/techniques/throughput-ranked-op-selection.md) | 자원·역압 조건을 통과한 연산자 중 순위 함수로 다음에 작업을 띄울 연산자를 선택 | gpu-idle, load-imbalance | 1 |
| [`throughput-scaling-batch-size-selection`](../ontology/techniques/throughput-scaling-batch-size-selection.md) | 배치 크기를 2배씩 키워 짧게 돌려 처리량(예제/초)이 배치에 비례하는 상한을 찾고, 스텝 수가 더 줄어드는 가장 큰 배치를 고른다(그 이상은 병목 진단) | communication, dataloader-stall, gpu-idle | 1 |
| [`token-budget-dynamic-microbatch`](../ontology/techniques/token-budget-dynamic-microbatch.md) | 마이크로배치를 샘플 수가 아닌 토큰 합 상한으로 나누고 DP 랭크 간 마이크로배치 수 맞추기 | compute-bound, load-imbalance, memory-capacity | 1 |
| [`two-tier-load-cache-routing`](../ontology/techniques/two-tier-load-cache-routing.md) | 부하 불균형이 절대·상대 임계를 둘 다 넘으면 최소 부하 워커, 아니면 KV 겹침(장치 + 가중 호스트 블록)이 임계 이상인 최소 부하 워커, 둘 다 아니면 최소 부하 | gpu-idle, load-imbalance, tail-latency | 1 |
| [`unordered-output-option`](../ontology/techniques/unordered-output-option.md) | in_order=False 면 먼저 끝난 결과를 바로 내보내 느린 표본(꼬리)이 뒤 표본을 막지 않게, True 면 정렬 스레드가 사전 버퍼로 순서 복원 | straggler, tail-latency | 1 |

## kv-cache

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`kv-cache-lowbit-quant`](../ontology/techniques/kv-cache-lowbit-quant.md) | KV4 — SmoothAttention(키의 채널 이상치를 쿼리 쪽으로 옮기는 스케일)으로 4비트 KV 오차 완화, 어텐션 커널에서 역양자화해 메모리 대역 한계형으로 | kv-cache-memory, memory-bandwidth | 5 |
| [`hierarchical-kv-offload`](../ontology/techniques/hierarchical-kv-offload.md) | GPU KV 를 호스트 메모리·외부 저장소로 계층 확장(HiCache), 다시 쓰일 때 비동기 적재 | kv-cache-memory, pcie-transfer, wallclock-eval-cost | 2 |
| [`paged-kv-cache`](../ontology/techniques/paged-kv-cache.md) | 페이지 테이블(indptr·indices·last_page_len)로 비연속 KV 페이지를 직접 읽는 어텐션 | kv-cache-memory, memory-capacity | 2 |
| [`radix-tree-prefix-cache`](../ontology/techniques/radix-tree-prefix-cache.md) | 토큰 열을 기수 트리 키로 KV 페이지를 공유, 노드 분할·lock_ref·정책별 퇴출(LRU/LFU/FIFO) | algorithmic-complexity, kv-cache-memory | 2 |
| [`kv-cache-architecture-reduction`](../ontology/techniques/kv-cache-architecture-reduction.md) | MQA(GQA 대비 KV 8배↓) + 지역/전역 어텐션 교차 + 이웃 2-3층 KV 공유 → KV 캐시 20배 이상↓ | kv-cache-memory | 1 |
| [`lowrank-key-offload-value-sparse-kv`](../ontology/techniques/lowrank-key-offload-value-sparse-kv.md) | 키 캐시 저랭크 압축 + 값 캐시 CPU offload + 스텝별 희소 KV 선택·즉석 복원 | kv-cache-memory, memory-capacity | 1 |
| [`mla-latent-kv-compression`](../ontology/techniques/mla-latent-kv-compression.md) | K/V 를 저랭크 잠재 벡터로 압축해 캐시하고 RoPE 는 분리된 작은 차원으로(Multi-head Latent Attention) | kv-cache-memory, memory-bandwidth | 1 |
| [`mla-weight-absorption`](../ontology/techniques/mla-weight-absorption.md) | MLA 추론에서 wkv_b 를 쿼리 쪽(q_nope)과 출력 쪽에 흡수해 KV 캐시는 압축 잠재(kv_lora_rank)+RoPE 부분만 저장하고 어텐션을 잠재 공간에서 계산 | kv-cache-memory, memory-bandwidth | 1 |
| [`prefix-cache-block-hash`](../ontology/techniques/prefix-cache-block-hash.md) | 블록 내용+부모 블록 해시 체인으로 접두사 KV 재사용, 참조 수 0 블록은 LRU 퇴출 후보 | algorithmic-complexity, kv-cache-memory | 1 |
| [`prefix-cache-reset-on-weight-sync`](../ontology/techniques/prefix-cache-reset-on-weight-sync.md) | 가중치 동기화 때 생성 엔진 접두사 캐시를 비우고 전송과 겹쳐 대기 | correctness-risk | 1 |
| [`selective-recompute-kv-blend`](../ontology/techniques/selective-recompute-kv-blend.md) | 접두사가 아닌 위치에서 가져온 KV 를 이어 붙이고 교차 어텐션 오차가 큰 일부 토큰만 재계산(CacheBlend) | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`shared-prefix-kv-store`](../ontology/techniques/shared-prefix-kv-store.md) | 롤아웃 접두사 KV 블록을 외부 공유 저장소로 내려 요청·복제본 간 중복 제거, 가중치 갱신마다 초기화 | kv-cache-memory, load-imbalance, tail-latency | 1 |
| [`static-kv-cache-inplace-update`](../ontology/techniques/static-kv-cache-inplace-update.md) | 최대 길이로 미리 잡은 KV 캐시를 dynamic_update_slice로 위치만 덮어써 형상 고정(재할당·concat 없음), K 시퀀스 축 위치 선택 | memory-roundtrip, recompilation | 1 |
| [`swa-bounded-replay`](../ontology/techniques/swa-bounded-replay.md) | SWA KV 캐시가 없을 때 마지막 128 토큰만 재계산하고 창을 재생 구간 안으로 자른 근사 SWA 캐시 — 재계산 비용을 문맥 길이와 무관한 상수로 | compute-bound, wallclock-eval-cost | 1 |

## speculative-decoding

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`speculative-rejection-sampling`](../ontology/techniques/speculative-rejection-sampling.md) | 초안 토큰을 목표 모델 한 번으로 검증하고 확률비 u<p/q 로 수락, 거절 시 잔여 분포에서 재표본 | latency-bound, memory-bandwidth, postprocessing-cost | 2 |
| [`confidence-scheduled-verification`](../ontology/techniques/confidence-scheduled-verification.md) | 초안 토큰별 수락 확률을 신뢰도 헤드로 예측해, 측정한 처리량 곡선 기준 기대 처리량을 최대화하는 접두 길이만 검증(고정 5 대신 가변) | compute-bound, latency-bound | 1 |
| [`dynamic-draft-tree`](../ontology/techniques/dynamic-draft-tree.md) | 깊이마다 누적 로그확률 상위 top_k 가지만 확장하고, 마지막에 전체 후보 중 상위 total_tokens 개만 남겨 트리 어텐션 마스크로 한 번에 검증 | compute-bound, latency-bound | 1 |
| [`feature-level-draft-head`](../ontology/techniques/feature-level-draft-head.md) | 초안 모델을 따로 두지 않고 목표 모델 은닉 특징(+직전 토큰 임베딩)에서 다음 특징을 외삽하는 1층 헤드로 초안 생성, lm_head·임베딩은 목표 모델 것 공유 | latency-bound, memory-bandwidth | 1 |
| [`gated-speculation`](../ontology/techniques/gated-speculation.md) | 이득일 때만 켜는 추측 실행(MTP 초안 + 손익 게이트) | iteration-count | 1 |
| [`jump-forward-decoding`](../ontology/techniques/jump-forward-decoding.md) | 문법 상태가 다음 문자열을 유일하게 정하면 모델 디코드 없이 바로 붙이고, 경계 토큰은 재토큰화로 롤백 | latency-bound, postprocessing-cost | 1 |
| [`mtp-speculative-rollout`](../ontology/techniques/mtp-speculative-rollout.md) | 사전학습 MTP 층을 롤아웃 추측 디코딩 초안으로(1층 수락률 약 90%) | latency-bound | 1 |
| [`ngram-prompt-lookup-draft`](../ontology/techniques/ngram-prompt-lookup-draft.md) | 초안 모델 없이 지금까지의 문맥·캐시에서 n-gram 일치로 다음 토큰들을 추측(prompt lookup) | latency-bound, memory-bandwidth | 1 |
| [`rollout-decode-latency-stack`](../ontology/techniques/rollout-decode-latency-stack.md) | 단일 샘플 디코딩 지연 공략 — fp8 블록 양자화 롤아웃 + DeepEP 저지연 all2all + MTP 투기적 디코딩 | communication, latency-bound, tail-latency | 1 |

## env-vectorization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`async-subprocess-vecenv-shared-memory`](../ontology/techniques/async-subprocess-vecenv-shared-memory.md) | 하위 프로세스 벡터 환경, 관측은 공유 메모리에 직접 쓰고 파이프로는 스칼라(보상·비용·종료)만 | python-overhead, serialization, wallclock-eval-cost | 3 |
| [`vmap-domain-randomization`](../ontology/techniques/vmap-domain-randomization.md) | 물리 파라미터(System)를 env 축으로 배치해 in_axes 로 vmap — env 마다 다른 질량·마찰을 한 커널에 | python-overhead | 2 |
| [`async-partial-batch-recv`](../ontology/techniques/async-partial-batch-recv.md) | num_envs 중 먼저 끝난 batch_size 개만 모아 반환(비동기 배치) | load-imbalance, straggler, tail-latency | 1 |
| [`batched-agent-calls`](../ontology/techniques/batched-agent-calls.md) | 병렬 환경 관측을 모아 에이전트 act/observe 를 한 번에 호출(타임스텝 동기) | launch-overhead, python-overhead | 1 |
| [`env-native-vectorization`](../ontology/techniques/env-native-vectorization.md) | 환경이 is_vectorizable 이면 원격 프로세스 대신 한 객체에서 num_parallel 배치 reset/step | communication, python-overhead | 1 |
| [`mpmd-multi-sim-vecenv`](../ontology/techniques/mpmd-multi-sim-vecenv.md) | MPMD 동시 실행으로 외부 솔버 M개를 정책 하나에 연결(step_async/step_wait) | sample-efficiency, wallclock-eval-cost | 1 |
| [`torch-batched-linear-env`](../ontology/techniques/torch-batched-linear-env.md) | 이산화 선형 상태공간을 torch 배치 행렬곱으로 N 개 동시 스텝 | pcie-transfer, python-overhead | 1 |
| [`vecenv-choice-dummy-default`](../ontology/techniques/vecenv-choice-dummy-default.md) | SubprocVecEnv 는 대부분 이득 없고 메모리만 먹는다며 DummyVecEnv 기본, 선택 가능 | communication, memory-capacity | 1 |

## sim-porting

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`frozen-reference-copy-port-loop`](../ontology/techniques/frozen-reference-copy-port-loop.md) | CPU→GPU 포팅을 계획→리팩터→번역→평가 라운드로 돌리며, 원본을 {fn}_reference 로 동결해 두고 정확도·성능 스크립트 분리, 마지막 정상 커밋 기록, 단계당 3회 실패 시 중단 | correctness-risk, developer-time | 1 |
| [`gpu-kernel-in-solver-callback`](../ontology/techniques/gpu-kernel-in-solver-callback.md) | CasADi Callback 안에서 Warp GPU 커널로 비용·야코비안을 계산해 CPU NLP 해법(IPOPT)에 연결 | algorithmic-complexity | 1 |
| [`pluggable-vector-backend`](../ontology/techniques/pluggable-vector-backend.md) | NVector 추상화 하나로 serial/OpenMP/pthreads/CUDA/HIP/SYCL/RAJA/MPI 백엔드 교체 | developer-time | 1 |

## integrator-solver

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`closed-form-vehicle-dynamics`](../ontology/techniques/closed-form-vehicle-dynamics.md) | 자전거 모델·델타 동역학, 행동 이산화기 | algorithmic-complexity | 2 |
| [`adams-bashforth-order-rampup`](../ontology/techniques/adams-bashforth-order-rampup.md) | 고정 스텝 Adams–Bashforth 가 쌓인 이력 수에 따라 1차(Euler)부터 차수를 올림 — 스텝당 함수 평가 1 회 | wallclock-eval-cost | 1 |
| [`adaptive-esdirk-error-control`](../ontology/techniques/adaptive-esdirk-error-control.md) | 내장 오차추정 ESDIRK/RK(DP54·BS32·ESDIRK43 등) 적응 스텝 + 거부 시 되돌리기 | iteration-count, numerical-drift | 1 |
| [`auto-stiffness-switching`](../ontology/techniques/auto-stiffness-switching.md) | 고유값 추정으로 강성 감지해 양해↔음해 솔버 자동 전환(연속 횟수 히스테리시스) | algorithmic-complexity, iteration-count | 1 |
| [`dag-level-scheduling`](../ontology/techniques/dag-level-scheduling.md) | 블록 그래프를 비순환 레벨(깊이)과 대수 루프로 분해해 한 번의 순서 평가 | algorithmic-complexity, iteration-count | 1 |
| [`red-black-multigrid-sor`](../ontology/techniques/red-black-multigrid-sor.md) | 적흑 순서 SOR(색별 커널 2개, 제자리 갱신) + 거친 격자부터 다격자, 격자별 최적 이완계수 | correctness-risk, iteration-count | 1 |
| [`rl-solver-settings-reduction`](../ontology/techniques/rl-solver-settings-reduction.md) | RL 용 MJX 설정 축소 — 솔버 반복 최소(Newton 은 흔히 1회), contact pair 명시, maxhullvert≤64, eulerdamp 끄기, XLA triton GEMM 플래그 | algorithmic-complexity, iteration-count | 1 |
| [`structure-exploiting-integrator`](../ontology/techniques/structure-exploiting-integrator.md) | GNSF·lifted IRK 적분기 + 1·2차 민감도 동시 계산 | algorithmic-complexity | 1 |
| [`velocity-verlet-quaternion-renorm`](../ontology/techniques/velocity-verlet-quaternion-renorm.md) | 속도 Verlet(평균 가속) 적분 + 쿼터니언 재정규화 | numerical-drift | 1 |

## contact-collision

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`cell-list-binning`](../ontology/techniques/cell-list-binning.md) | 셀 해시 계산 → thrust::sort_by_key → 공유메모리에 앞 원소 해시까지 올려 경계에서 cellStart/cellEnd 기록 | algorithmic-complexity, memory-roundtrip | 2 |
| [`batched-raycast-shared-cast`](../ontology/techniques/batched-raycast-shared-cast.md) | 환경의 모든 라이다 빔을 한 번에 배치 교차 계산, 첫 요청 센서가 캐스트하고 나머지는 결과만 읽음 | algorithmic-complexity, python-overhead | 1 |
| [`bounding-circle-three-edge-test`](../ontology/techniques/bounding-circle-three-edge-test.md) | 원형 물체는 외접원 교차 먼저, 바깥에서 들어오면 진입각 주변 다각형 변 3개만 검사(정리로 증명) | algorithmic-complexity | 1 |
| [`collision-function-grouping`](../ontology/techniques/collision-function-grouping.md) | geom 쌍을 (유형1, 유형2, 메시 크기 등) 키로 묶어 충돌 함수별로 vmap, 함수별 접촉 수 상한(max_contact_points·max_geom_pairs) | branch-divergence, memory-capacity, recompilation | 1 |
| [`contact-reduction-slots`](../ontology/techniques/contact-reduction-slots.md) | 메시 쌍의 수천 접촉을 (법선 구간×2D 극점 방향) + 구간별 최대 깊이 + 복셀별 최대 깊이 슬롯으로 대표 부분집합만 남김 | algorithmic-complexity, memory-capacity | 1 |
| [`gpu-friendly-model-variant`](../ontology/techniques/gpu-friendly-model-variant.md) | GPU 시뮬용 모델 변형 — 메시 대신 원시도형 충돌, 볼록 껍질 정점 상한(maxhullvert=32), 타원→피라미드 원뿔, impratio·condim 축소 | algorithmic-complexity, branch-divergence, memory-capacity | 1 |
| [`island-sleeping`](../ontology/techniques/island-sleeping.md) | 섬 단위 수면(속도 임계 이하가 일정 시간 지속되면 제외) | wallclock-eval-cost | 1 |
| [`pairwise-vmap-masked-forces`](../ontology/techniques/pairwise-vmap-masked-forces.md) | 개체 쌍 n×n 충돌력을 이중 vmap 으로 계산하고 idx_b<=idx_a·비충돌 쌍은 select 로 0 | algorithmic-complexity, branch-divergence | 1 |
| [`sap-newton-exact-line-search`](../ontology/techniques/sap-newton-exact-line-search.md) | SAP 접촉 문제를 볼록 뉴턴 + 정확/백트래킹 선탐색으로, 초기 추정이 이미 수렴이면 분해 생략 | compute-bound, iteration-count | 1 |
| [`single-query-batched-collision`](../ontology/techniques/single-query-batched-collision.md) | 물체마다 공간트리 질의하지 않고 STRtree 한 번 질의 + 벡터화 intersects 한 번 | python-overhead | 1 |

## gpu-residency

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`array-api-backend-dispatch`](../ontology/techniques/array-api-backend-dispatch.md) | Array API(array_api_compat) 네임스페이스 디스패치로 같은 알고리즘 코드를 NumPy/PyTorch/CuPy(CUDA)에서 실행, NumPy 경로 오버헤드 측정(-1.5%) | compute-bound, developer-time | 1 |
| [`buffer-requirements-zero-copy`](../ontology/techniques/buffer-requirements-zero-copy.md) | 백엔드 버퍼 요구조건(크기·정렬·버퍼 종류)을 질의해 맞는 사용자 버퍼는 직접 등록, 안 맞으면만 CPU 복사 | memory-roundtrip, pcie-transfer, preprocessing-cost | 1 |
| [`copy-compute-stream-overlap`](../ontology/techniques/copy-compute-stream-overlap.md) | 입력 복사·계산·출력 복사를 별도 스트림 3개 + 이벤트로 묶고 반복 깊이 2로 다음 반복 H2D 를 현재 계산과 겹침 | gpu-idle, host-sync, pcie-transfer | 1 |
| [`double-buffer-group-activation-offload`](../ontology/techniques/double-buffer-group-activation-offload.md) | 층 그룹 단위 활성 CPU 오프로드 — d2h·h2d 전용 스트림 두 개, 그룹 커밋 시점에 한 그룹 늦게 일괄 오프로드·역전파에서 한 그룹 앞서 일괄 프리페치, 같은 저장소 텐서는 한 번만 복사 | activation-memory, gpu-idle, pcie-transfer | 1 |
| [`gpu-capability-type-gate`](../ontology/techniques/gpu-capability-type-gate.md) | 활성 AD 타입은 GPU 커널에 못 가게 컴파일 타입 특성으로 막고(su2_gpu_capable_v) 호스트 경로 유지 | correctness-risk | 1 |
| [`gpu-residency-tracking`](../ontology/techniques/gpu-residency-tracking.md) | GPU 텐서 핸들의 상주 여부를 추적해 불필요한 gather(장치→호스트 복사) 회피 | gpu-idle, host-sync, pcie-transfer | 1 |
| [`graph-capturable-optimizer`](../ontology/techniques/graph-capturable-optimizer.md) | step·lr·inv_scale 을 장치 텐서로 두고 커널이 포인터로 읽어 옵티마이저를 CUDA Graph 에 캡처 가능하게(호스트 스칼라 제거) | gpu-idle, host-sync, launch-overhead | 1 |
| [`input-memory-import-zero-copy`](../ontology/techniques/input-memory-import-zero-copy.md) | 입력 메모리 출처가 백엔드 import 플래그와 맞으면 Map 후 Import, 아니면만 복사 워크로드 생성 | memory-roundtrip, preprocessing-cost | 1 |
| [`reloadable-nccl-group`](../ontology/techniques/reloadable-nccl-group.md) | 오프로드 시 NCCL 프로세스 그룹을 파괴하고 재적재 때 재생성(dist.new_group 래핑) | memory-capacity | 1 |
| [`sim-step-graph-review-checklist`](../ontology/techniques/sim-step-graph-review-checklist.md) | 시뮬 스텝 루프 리뷰 체크리스트 — 충돌 포함 프레임 통째 그래프·캡처 전 워밍업, 홀수 서브스텝 상태 스왑, 캡처 후 배열 교체, 프레임 안 호스트 읽기, 기본값 용량·오버플로 미검사, 서브스텝 루프 안 렌더·로그 | gpu-idle, host-sync, launch-overhead, postprocessing-cost | 1 |
| [`switchable-array-backend`](../ontology/techniques/switchable-array-backend.md) | config 로 numpy/torch 백엔드·장치·dtype 을 바꾸는 호환 함수 계층 | developer-time | 1 |
| [`vmm-ldpreload-gpu-offload`](../ontology/techniques/vmm-ldpreload-gpu-offload.md) | LD_PRELOAD 로 캐싱 할당자의 cudaMalloc/cudaFree 를 CUDA VMM API 로 바꿔 학습 프로세스 GPU 메모리를 통째로 해제·복원 | kv-cache-memory, memory-capacity | 1 |
| [`zero-copy-sim-tensor-views`](../ontology/techniques/zero-copy-sim-tensor-views.md) | PhysX GPU 버퍼(cuda_rigid_body_data 등)를 torch 텐서 뷰로 노출해 복사 없이 읽기·쓰기 | host-sync, memory-roundtrip, pcie-transfer | 1 |

## thread-sync-reduction

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`warp-shuffle-reduction`](../ontology/techniques/warp-shuffle-reduction.md) | 행 하나를 블록이 나눠 읽고(병합) smem 트리 축약 → 워프 셔플 축약 | host-sync, instruction-throughput, latency-bound, low-occupancy, memory-bandwidth, memory-roundtrip, uncoalesced-access | 8 |
| [`thread-oversubscription-guard`](../ontology/techniques/thread-oversubscription-guard.md) | 일괄 풀이에서 외부 워커 수 × 내부 스레드 수를 8 이하로 제한. 작은 NLP 는 8 워커 × 1 스레드로 돌리고, 스레드 풀 대신 전용 스레드를 쓴다 | cache-miss, thread-oversubscription | 6 |
| [`graph-coloring-partitions`](../ontology/techniques/graph-coloring-partitions.md) | 제약 그래프 탐욕 색칠로 같은 색 제약을 락 없이 병렬 풀이(넘친 것은 직렬) | correctness-risk, load-imbalance, lock-contention, memory-roundtrip, wallclock-eval-cost | 4 |
| [`manual-gc-schedule`](../ontology/techniques/manual-gc-schedule.md) | manual_gc_interval — 모든 GPU 프로세스가 같은 스텝에 GC해 호스트 중단 시점을 정렬 | gpu-idle, python-overhead, straggler, tail-latency | 4 |
| [`spin-then-sleep-worker-wait`](../ontology/techniques/spin-then-sleep-worker-wait.md) | 작업 없는 스레드는 50ms 동안 상태 원자 변수를 폴링하다가 그 뒤에만 조건변수로 잠듦 | latency-bound, launch-overhead, lock-contention, thread-oversubscription | 4 |
| [`per-thread-model-data-pool`](../ontology/techniques/per-thread-model-data-pool.md) | 시간에 따라 바뀌는 모든 것을 mjData 하나에 — 스레드당 mjData 1개, mjModel 은 읽기전용 공유, 동기화 없음, 스레드 수=코어 수·작업 수동 분배 | cache-miss, load-imbalance, lock-contention, thread-oversubscription | 3 |
| [`atomic-chunk-work-stealing`](../ontology/techniques/atomic-chunk-work-stealing.md) | 작업 인덱스를 원자 fetch_add(block) 로 덩어리째 가져가는 동적 분배(작업 훔치기), 시작 전후 콜백 | load-imbalance, lock-contention, thread-oversubscription | 2 |
| [`bounded-queue-backpressure`](../ontology/techniques/bounded-queue-backpressure.md) | 액터별 maxsize=1 큐(궤적·파라미터)로 생산자-소비자 동기화를 최소화하고 지연 상한 고정 | load-imbalance, lock-contention, memory-capacity, sample-efficiency | 2 |
| [`dynamic-work-queue-threads`](../ontology/techniques/dynamic-work-queue-threads.md) | 블록 id 를 atomic fetch_add(relaxed) 로 가져가되 '다음 블록 예약을 현재 블록 계산 전에' 해서 원자 연산 지연을 숨김, 첫 블록은 스레드 id | load-imbalance, lock-contention | 2 |
| [`memory-aware-worker-count`](../ontology/techniques/memory-aware-worker-count.md) | 워커 수 = min(코어/2, 6, 메모리 예산 / (120 MB + 40 B×파일 문자 수)). 두 개도 안 들어가면 직렬 | load-imbalance, memory-capacity, thread-oversubscription | 2 |
| [`numa-cpu-binding`](../ontology/techniques/numa-cpu-binding.md) | numactl --cpunodebind/--membind로 GPU 프로세스를 가까운 CPU 소켓·메모리에 고정해 GPU 큐잉 지연 편차 축소 | cache-miss, memory-bandwidth, straggler, tail-latency, thread-oversubscription | 2 |
| [`per-thread-duplicate-accumulator`](../ontology/techniques/per-thread-duplicate-accumulator.md) | 스레드별 du 복제본에 누적 후 합산(원자 연산 없는 scatter) | correctness-risk, load-imbalance, lock-contention | 2 |
| [`warp-aggregated-atomics`](../ontology/techniques/warp-aggregated-atomics.md) | 워프 대표 1스레드가 atomic으로 작업 묶음을 받고 shfl로 나눔 | instruction-throughput, load-imbalance, lock-contention | 2 |
| [`acquire-release-phase-handshake`](../ontology/techniques/acquire-release-phase-handshake.md) | 락 없이 atomic phase 값(posted/complete) 하나를 acquire/release 로 주고받는 트랜잭션 프로토콜 | latency-bound, lock-contention | 1 |
| [`adaptive-poll-interval`](../ontology/techniques/adaptive-poll-interval.md) | 작업 완료 폴링 간격을 최근 작업 시간 평균의 1/10 로(1e-7~1 s 클립) — 바쁜 대기 없이 지연 약 10% | python-overhead, tail-latency | 1 |
| [`append-only-journal-storage`](../ontology/techniques/append-only-journal-storage.md) | 저널(추가 전용 로그) 저장소 — 쓰기 append 에만 파일 락(symlink/O_EXCL), 읽기는 락 없이 크기 스냅숏+줄 오프셋 캐시로 증분 재생 | lock-contention, serialization | 1 |
| [`async-periodic-param-pull`](../ontology/techniques/async-periodic-param-pull.md) | update_period 스텝/시간마다 ThreadPoolExecutor(1) 로 파라미터를 비동기 요청, 도착하면 교체(액터는 기다리지 않음) | communication, host-sync | 1 |
| [`atomic-compare-minmax`](../ontology/techniques/atomic-compare-minmax.md) | 최솟값·최댓값 리덕션은 omp atomic compare(지원 시), 아니면 critical로 대체 | lock-contention | 1 |
| [`atomic-scatter-residual-assembly`](../ontology/techniques/atomic-scatter-residual-assembly.md) | 요소별 국소 잔차·야코비안을 전역 벡터·행렬에 Kokkos::atomic_add 로 누적 | memory-bandwidth | 1 |
| [`avoid-shared-atomic-on-hot-path`](../ontology/techniques/avoid-shared-atomic-on-hot-path.md) | 작업자 유휴 마스크(공유 캐시 라인)는 유휴↔활성 전환 때만 원자 갱신, 일하는 동안은 건드리지 않음(펌프당 2N 원자 RMW 제거) | cache-miss, lock-contention | 1 |
| [`batch-outer-parallel-inner-serial`](../ontology/techniques/batch-outer-parallel-inner-serial.md) | 배치 OCP/시뮬 솔버 — 문제 단위로 OpenMP 병렬, 라이브러리 내부 스레드는 1 로 고정해 과다구독 방지 | thread-oversubscription, wallclock-eval-cost | 1 |
| [`batched-amax-reduction`](../ontology/techniques/batched-amax-reduction.md) | 모든 FP8 텐서의 amax 를 전역 버퍼에 모아 torch.cat 후 all-reduce(MAX) 1회 + 융합 amax·scale 갱신 커널 1회 | communication, host-sync, launch-overhead | 1 |
| [`batched-signal-thread`](../ontology/techniques/batched-signal-thread.md) | 엔진→파이썬 콜백을 전용 신호 스레드가 버퍼에서 한꺼번에 꺼내(take_all) 실행 — 엔진 스레드는 락·GIL 대기 없이 계속 | gpu-idle, lock-contention, python-overhead | 1 |
| [`block-idle-threads-on-queue`](../ontology/techniques/block-idle-threads-on-queue.md) | 할 일 없는 스레드는 큐 get 에서 블로킹해 GIL 을 돌려줌(폴링 금지), generate 스레드만 논블로킹 | lock-contention, python-overhead | 1 |
| [`bounded-inflight-semaphore`](../ontology/techniques/bounded-inflight-semaphore.md) | 진행 중 작업 수를 세마포어로 상한(기본 2x워커) — 메모리 폭주와 큐 대기 방지 | memory-capacity, thread-oversubscription | 1 |
| [`branch-sharded-prefix-index`](../ontology/techniques/branch-sharded-prefix-index.md) | 얕은 라우팅 접두사 트리만 공유하고 깊은 가지는 앵커로 스레드 풀(또는 원격) 샤드에 나눠 각 샤드가 단일 소유로 잠금 없이 갱신·조회 | lock-contention, preprocessing-cost, thread-oversubscription | 1 |
| [`cgroup-aware-worker-count`](../ontology/techniques/cgroup-aware-worker-count.md) | 작업자 수를 os.cpu_count 대신 cgroup v2 cpu.max / v1 cfs_quota·shares 와 sched_getaffinity 중 작은 값으로, K8s 소수 코어는 1, Windows 는 56 상한 | thread-oversubscription | 1 |
| [`cub-block-primitives`](../ontology/techniques/cub-block-primitives.md) | CUB 블록 수준 프리미티브(BlockRadixSort 등)를 커널 안에서 써서 직접 짠 smem 정렬·축약 대체 | developer-time, instruction-throughput | 1 |
| [`decoupled-lookback-scan`](../ontology/techniques/decoupled-lookback-scan.md) | 단일 패스 스캔 — 타일마다 상태(INVALID/PARTIAL/INCLUSIVE)를 게시하고 워프 32개 선행 타일 창을 뒤로 밀며 접두합 확정 | host-sync, lock-contention, memory-bandwidth | 1 |
| [`dedicated-stage-thread-pool`](../ontology/techniques/dedicated-stage-thread-pool.md) | CPU 무거운·큰 버퍼 할당 단계에 전용 스레드 풀을 줘 공유 풀 경합과 jemalloc 아레나 간 페이지 폴트를 줄임 | lock-contention, memory-capacity, thread-oversubscription | 1 |
| [`device-side-signal-sync`](../ontology/techniques/device-side-signal-sync.md) | 프로세스 간 동기화를 IPC 이벤트(launch 시 호스트 장벽) 대신 대칭 메모리 카운터를 증가/바쁜 대기하는 장치 측 신호로 | communication, host-sync, launch-overhead | 1 |
| [`device-work-queue-polling`](../ontology/techniques/device-work-queue-polling.md) | 작업자·스케줄러가 장치 메모리 큐 끝 인덱스를 ld.acquire 로 폴링, 비었으면 __nanosleep(10) 으로 메모리 시스템 부하를 줄임, 대량 작업 이벤트는 방송 큐로 | load-imbalance, lock-contention, memory-bandwidth | 1 |
| [`float-flip-atomic-max`](../ontology/techniques/float-flip-atomic-max.md) | float 비트를 부호 뒤집기로 uint 순서 보존 키로 바꾸고 (깊이\|인덱스) 를 uint64 하나로 묶어 atomic_max 한 번에 argmax, 비교 후에만 원자 연산 | instruction-throughput, lock-contention | 1 |
| [`generation-ring-buffer-pubsub`](../ontology/techniques/generation-ring-buffer-pubsub.md) | 토픽 데이터를 2의 거듭제곱 크기 링 버퍼에 두고 원자적 세대 번호(fetch_add)로 쓰기 위치 결정, 구독자는 마지막 세대와 비교해 새 데이터·누락을 판단, 뒤처지면 가장 오래된 유효 세대로 건너뜀 | lock-contention, memory-roundtrip | 1 |
| [`generation-weight-sync-lock`](../ontology/techniques/generation-weight-sync-lock.md) | 생성과 가중치 브로드캐스트가 같은 엔진에서 겹치지 않도록 비동기 뮤텍스 | correctness-risk, lock-contention | 1 |
| [`hierarchical-reduction-cluster-dsmem`](../ontology/techniques/hierarchical-reduction-cluster-dsmem.md) | 리덕션을 메모리 계층 순서대로 — 스레드(레지스터)→워프 셔플→블록(smem)→클러스터(DSMEM, st.async+mbarrier) | low-occupancy, memory-bandwidth, memory-roundtrip | 1 |
| [`lagged-metric-logging`](../ontology/techniques/lagged-metric-logging.md) | 현재 스텝 손실을 출력하지 않고 지표 캐시에 넣어 지난 스텝 값만 출력 — 호스트가 장치를 기다리지 않아 다음 스텝 데이터 로딩과 겹침 | gpu-idle, host-sync, postprocessing-cost | 1 |
| [`lazy-cooperative-packing`](../ontology/techniques/lazy-cooperative-packing.md) | 패킹 상태 배열(kNotStarted/kInProgress/kFinished) 에 compare_exchange_strong — 블록을 처음 쓰는 스레드가 그 행/열 패널을 패킹, 다른 스레드는 기다리지 않고 다음 작업 | lock-contention, memory-roundtrip | 1 |
| [`lock-free-shm-broadcast-ring`](../ontology/techniques/lock-free-shm-broadcast-ring.md) | 랭크 간 스케줄 결과를 /dev/shm 2의 거듭제곱 링버퍼 + 랭크별 lock-free atomic 커서(release/acquire)로 브로드캐스트, 대기는 pause/yield 스핀 | host-sync, lock-contention, serialization | 1 |
| [`lockfree-job-queue`](../ontology/techniques/lockfree-job-queue.md) | 고정 크기 프리리스트 위 락 없는 큐(카운터 붙인 64비트 포인터로 ABA 방지), 대기는 세마포어, 작업 수만큼만 깨우기 | lock-contention, thread-oversubscription | 1 |
| [`lookback-backoff-delay`](../ontology/techniques/lookback-backoff-delay.md) | 선행 타일 대기 스핀에 고정/지수/지터 백오프 __nanosleep — 아키텍처별 튜닝 상수 | lock-contention, memory-bandwidth | 1 |
| [`materialize-then-reduce-over-atomics`](../ontology/techniques/materialize-then-reduce-over-atomics.md) | 모든 스레드가 같은 주소에 atomic_add 하던 야코비안을 (점×장애물) 버퍼에 각자 고유 칸으로 쓰고 array_sum(axis=1) 로 축소 | lock-contention, memory-roundtrip | 1 |
| [`monotonic-event-counter-deps`](../ontology/techniques/monotonic-event-counter-deps.md) | 작업 완료 시 이벤트 카운터를 atom.add.release 로 올리고 '카운터+1 == 트리거 수 × 반복 번호'일 때만 다음 작업을 큐에 넣음 — 카운터를 리셋하지 않아 반복 간 리셋 동기화 불필요 | host-sync, launch-overhead, lock-contention | 1 |
| [`multi-reduction-single-launch`](../ontology/techniques/multi-reduction-single-launch.md) | 여러 벡터 내적(DotProdMulti)·선형결합을 그리드=nvec 커널 하나와 축소 버퍼 한 번 복사로 | host-sync, launch-overhead | 1 |
| [`parallel-section-task-amortization`](../ontology/techniques/parallel-section-task-amortization.md) | 병렬 구간(parallel section)에서 작업자 태스크를 한 번 만들고 여러 병렬 루프가 재사용(루프마다 태스크 생성·깨우기 비용 제거) | latency-bound, launch-overhead, thread-oversubscription | 1 |
| [`per-device-serial-worker-pool`](../ontology/techniques/per-device-serial-worker-pool.md) | 가속기마다 직렬 작업자 1개(submit_serial)인 장치 스레드 풀 — 층 복제본을 GPU 여러 장에 두고 보정 배치를 데이터 병렬로 순전파, 실패 시 모든 future 드레인 | gpu-idle, load-imbalance, thread-oversubscription | 1 |
| [`per-job-event-instead-of-polling`](../ontology/techniques/per-job-event-instead-of-polling.md) | N 개 대기 스레드가 큐 락을 잡고 완료 여부를 폴링하던 것을 작업별 threading.Event.wait() 로 바꿔 락 획득 자체를 없앰 | lock-contention, thread-oversubscription | 1 |
| [`per-thread-clone-shared-state`](../ontology/techniques/per-thread-clone-shared-state.md) | 공유 정규식 객체를 스레드 수(128)만큼 복제해 스레드 ID 해시로 고름 — 내부 스크래치 락 경합 제거 | lock-contention, preprocessing-cost | 1 |
| [`per-thread-lockfree-event-queue`](../ontology/techniques/per-thread-lockfree-event-queue.md) | 계측 이벤트를 스레드별 토큰의 무잠금 큐 슬롯에 직접 쓰고 tail만 release로 갱신 | host-sync, lock-contention, measurement-error | 1 |
| [`periodic-lock-yield`](../ontology/techniques/periodic-lock-yield.md) | 긴 탐색 중 2 s 마다 전역 락을 내려 RPC 처리 | lock-contention, tail-latency | 1 |
| [`pin-memory-single-thread`](../ontology/techniques/pin-memory-single-thread.md) | pin-memory 복사 스레드는 torch.set_num_threads(1) 로 묶어 CPU 코어를 독점하지 않게 | pcie-transfer, thread-oversubscription | 1 |
| [`pthread-create-pinning`](../ontology/techniques/pthread-create-pinning.md) | LD_PRELOAD로 pthread_create를 가로채 새 스레드를 지정 코어에 고정, 관리 스레드는 스킵 마스크로 제외 | cache-miss, load-imbalance, thread-oversubscription | 1 |
| [`publish-triggered-callback-scheduling`](../ontology/techniques/publish-triggered-callback-scheduling.md) | 소비자가 토픽을 폴링하지 않고 registerCallback 으로 등록 - 새 IMU 샘플이 발행되면 그때 EKF WorkItem 이 큐에 올라 실행(데이터 도착 = 실행 시점) | host-sync, latency-bound | 1 |
| [`read-before-atomic`](../ontology/techniques/read-before-atomic.md) | 원자 RMW 전에 일반 load 로 조건을 먼저 확인해 캐시 줄 핑퐁·카운터 넘침 방지 | cache-miss, lock-contention | 1 |
| [`reader-sharded-rwlock`](../ontology/techniques/reader-sharded-rwlock.md) | 매 요청 읽기·드문 쓰기 테이블은 리더 카운트를 스레드 인덱스별 8개 샤드로 분산한 RwLock — 읽기 때 모든 코어가 같은 캐시 라인을 쓰는 경합 제거, 쓰기는 전 샤드 잠금 | cache-miss, lock-contention | 1 |
| [`serial-parallel-threshold`](../ontology/techniques/serial-parallel-threshold.md) | 개체 수가 임계 미만이거나 스레드 1개면 직렬 반복 | launch-overhead, thread-oversubscription | 1 |
| [`sharded-atomic-loop-counter`](../ontology/techniques/sharded-atomic-loop-counter.md) | 병렬 루프 반복을 캐시 라인 정렬 샤드(최대 8개) 카운터로 나누고 작업자는 홈 샤드에서 fetch_add 로 블록을 가져가다 소진되면 다음 샤드로 | cache-miss, load-imbalance, lock-contention | 1 |
| [`shared-work-queue-threads`](../ontology/techniques/shared-work-queue-threads.md) | 모듈별 스레드 대신 버스(SPI·I2C·UART)·역할(rate_ctrl·INS·nav_and_controllers·hp/lp_default)별 공유 작업 큐 스레드 몇 개에 WorkItem 을 올려 실행 - 스레드 수·스택·문맥 전환 축소 | latency-bound, thread-oversubscription | 1 |
| [`shm-cross-rank-state`](../ontology/techniques/shm-cross-rank-state.md) | 같은 노드 랭크·워커들이 공유 메모리 배열·스칼라·장벽으로 에폭·샤드 상태와 로컬 캐시를 공유(중복 다운로드 제거) | lock-contention, network-bandwidth | 1 |
| [`shm-flag-spin-wait`](../ontology/techniques/shm-flag-spin-wait.md) | 워커 완료 신호를 mp.Event 대신 공유 메모리 바이트 플래그 스핀 폴링으로(시스템 콜 제거), 65536 회마다 타임아웃·생존 검사 | host-sync, lock-contention, tail-latency | 1 |
| [`shm-struct-ipc-no-serialization`](../ontology/techniques/shm-struct-ipc-no-serialization.md) | 요청 상태를 ctypes 구조체 배열로 공유메모리에 두고 프로세스들이 from_buffer 로 직접 읽고 씀 — pickle·소켓 직렬화 제거, 소켓은 신호만 | preprocessing-cost, python-overhead, serialization | 1 |
| [`single-pass-grid-reduction-ticket`](../ontology/techniques/single-pass-grid-reduction-ticket.md) | 블록마다 부분합 기록 → __threadfence → atomicInc 티켓으로 마지막 블록만 최종 합산 — 두 번째 커널 실행·호스트 동기 제거 | host-sync, launch-overhead | 1 |
| [`snapshot-run-diff-merge`](../ontology/techniques/snapshot-run-diff-merge.md) | 태스크 실행 시 대상 데이터를 memento 로 직렬화·태스크 복제 → QThreadPool 에서 사본 위 실행 → 초기/결과 memento diff 만 원본 모델에 적용(실행 중 모델 락 없음), 프로젝트당 실행 가드 | lock-contention | 1 |
| [`spin-atomic-threadpool`](../ontology/techniques/spin-atomic-threadpool.md) | 작업 배치마다 원자 부호 신호(signal ±1) 하나로 깨우고, 메인 스레드도 일하다가 PAUSE 스핀으로 완료 대기 — 뮤텍스·조건변수 없음 | host-sync, lock-contention, tail-latency | 1 |
| [`spin-wait-event-sync`](../ontology/techniques/spin-wait-event-sync.md) | GPU 완료 대기를 블로킹 동기(cudaEventBlockingSync, 스레드 잠듦) 대신 스핀 대기로 — 짧은 커널에서 깨우기 지연 제거(측정 기본값) | host-sync, latency-bound, measurement-error | 1 |
| [`spinlock-blocked-accumulate`](../ontology/techniques/spinlock-blocked-accumulate.md) | 여러 프로그램이 같은 기울기 행에 더할 때 D 구간별 스핀락(n_locks)으로 직렬화, 선택적 Kahan 합 | lock-contention, numerical-drift | 1 |
| [`static-size-nonzero`](../ontology/techniques/static-size-nonzero.md) | jnp.nonzero(size=1) 처럼 출력 크기를 고정해 동적 형상·호스트 동기화 회피 | host-sync, recompilation | 1 |
| [`targeted-wakeup-no-thundering-herd`](../ontology/techniques/targeted-wakeup-no-thundering-herd.md) | 작업자를 A/B 두 팀 조건변수로 나눠 작업 수만큼만 깨우고, 세마포어 대기 작업자는 별도 채널로 분리(유휴 작업자 일괄 기상 방지) | lock-contention, thread-oversubscription | 1 |
| [`thread-ceiling-below-cores`](../ontology/techniques/thread-ceiling-below-cores.md) | 커널 스레드 상한 = 풀 폭의 3/4 — 모든 논리코어를 쓰면 배경 작업 하나에 closing barrier 가 지연 | straggler, thread-oversubscription | 1 |
| [`thread-count-env-cap`](../ontology/techniques/thread-count-env-cap.md) | 스레드 수를 환경 변수(DRAKE_NUM_THREADS→OMP_NUM_THREADS)로 받고 하드웨어 동시성으로 상한, 테스트는 1스레드 기본 | thread-oversubscription | 1 |
| [`thread-local-slice-pool`](../ontology/techniques/thread-local-slice-pool.md) | 전송 조각 객체를 2의 거듭제곱 원형 배열 풀(head/tail 마스크)과 스레드 로컬 캐시에서 재사용 — 할당자 락·new/delete 제거 | launch-overhead, lock-contention | 1 |
| [`thread-or-process-mapper`](../ontology/techniques/thread-or-process-mapper.md) | 변환 함수 병렬을 thread/process 중 선택 — GIL 을 푸는 연산(디코딩·torch)·자유 스레드 파이썬이면 스레드로 직렬화 비용 제거 | preprocessing-cost, python-overhead, serialization | 1 |
| [`tile-atomics-to-local-accumulator`](../ontology/techniques/tile-atomics-to-local-accumulator.md) | 쓰기 충돌(WCR) 병렬 맵을 타일링하고 타일마다 임시 배열에 먼저 누적해 전역 원자 연산 횟수를 줄임 | lock-contention, memory-bandwidth | 1 |
| [`tma-reduce-atomic-grad-accum`](../ontology/techniques/tma-reduce-atomic-grad-accum.md) | 어텐션 역전파의 dQ(및 GQA dK/dV) 를 공유메모리 타일에서 TMA 축소 명령(원자 덧셈)으로 전역에 한 번에 누적 — 원소별 atomicAdd 대신 | lock-contention, memory-bandwidth | 1 |
| [`torch-num-threads-control`](../ontology/techniques/torch-num-threads-control.md) | --num-threads 로 PyTorch CPU 스레드 수 지정 | load-imbalance, thread-oversubscription | 1 |
| [`two-phase-slab-scatter`](../ontology/techniques/two-phase-slab-scatter.md) | 셀을 z-슬랩으로 묶어 짝수 슬랩 동시 → 홀수 슬랩 동시, 2단계 scatter-add 로 원자 연산·락 없이 병렬(8색 패스 → join 2회) | cache-miss, load-imbalance, lock-contention | 1 |
| [`values-only-fixed-pattern-assembly`](../ontology/techniques/values-only-fixed-pattern-assembly.md) | 희소 패턴은 메쉬당 1회, 뉴턴 반복마다 값만 쓰는 무원자 조립 | algorithmic-complexity, correctness-risk, lock-contention, memory-roundtrip | 1 |
| [`wake-tree-relay`](../ontology/techniques/wake-tree-relay.md) | 깨어난 작업자가 원하는 깨우기 수(desired_wake)의 일부를 가져가 다른 유휴 작업자를 연쇄로 깨움(한 스레드가 N개를 깨우는 직렬 지연 제거) | latency-bound, thread-oversubscription | 1 |
| [`windows-timer-resolution-1ms`](../ontology/techniques/windows-timer-resolution-1ms.md) | 프로세스 수명 동안 timeBeginPeriod(1) 로 Windows sleep 해상도를 15.6 ms 에서 1 ms 로 | latency-bound, tail-latency | 1 |
| [`work-grain-thread-count`](../ontology/techniques/work-grain-thread-count.md) | 병렬 커널 호출마다 스레드 수 = 평가수/GRAIN(10,000) (최소 1, 점 개수 상한) — 작은 호출은 단일 스레드로 집결 비용 회피 | launch-overhead, thread-oversubscription | 1 |

## preprocessing-reduction

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`pretokenized-memmap-dataset`](../ontology/techniques/pretokenized-memmap-dataset.md) | 토큰화를 학습 전에 끝내 uint16/32 토큰 파일로 저장하고 memmap으로 seq+1 토큰을 순차 읽기, 데이터셋 혼합 인덱스는 시드·가중치 키로 캐시 | dataloader-stall, preprocessing-cost | 5 |
| [`content-hash-solve-cache`](../ontology/techniques/content-hash-solve-cache.md) | 입력 dict 체크섬을 파일명으로 결과를 pickle 캐시 | preprocessing-cost, wallclock-eval-cost | 3 |
| [`offline-sequence-packing`](../ontology/techniques/offline-sequence-packing.md) | 가변 길이 SFT 샘플을 오프라인으로 최대 길이까지 패킹(micro_batch=1)해 패딩 연산과 DP 랭크 간 처리 시간 편차 제거 | load-imbalance, preprocessing-cost, straggler, tensor-core-underuse | 3 |
| [`cheap-feasibility-precheck`](../ontology/techniques/cheap-feasibility-precheck.md) | 외부 공력 해석(XFOIL/MSES) 전에 자기교차·최소 곡률반경·최대 두께·특정 지점 두께·최소 면적·포함 점 검사로 무효 형상을 걸러 비싼 평가 생략 | wallclock-eval-cost | 2 |
| [`convert-once-columnar-cache`](../ontology/techniques/convert-once-columnar-cache.md) | 원본(CSV·엑셀 등)을 한 번 Parquet 로 변환, 있으면 건너뜀, 압축은 lz4(속도)/zstd(크기) 선택 | dataloader-stall, preprocessing-cost, serialization | 2 |
| [`gpu-offload-preprocessing`](../ontology/techniques/gpu-offload-preprocessing.md) | 이미지 디코딩·리사이즈·자르기·정규화·증강을 CPU 에서 GPU 연산자로 옮김(혼합 백엔드 디코더) | dataloader-stall, gpu-idle, preprocessing-cost | 2 |
| [`preprocess-normalize-in-model`](../ontology/techniques/preprocess-normalize-in-model.md) | 입력 정규화(mean/std)·채널 순서 변환을 모델 첫 연산에 넣어 NPU가 uint8 원본 이미지를 바로 받게 | correctness-risk, memory-bandwidth, preprocessing-cost | 2 |
| [`adaptive-token-mask-cache`](../ontology/techniques/adaptive-token-mask-cache.md) | 문법 컴파일 시 파서 상태별로 문맥 무관하게 정해지는 수락·거부 토큰을 미리 계산(작은 쪽만 저장 또는 비트셋), 디코드 때는 문맥 의존 '불확실' 토큰만 검사 | gpu-idle, postprocessing-cost, preprocessing-cost | 1 |
| [`aligned-binary-tensor-format`](../ontology/techniques/aligned-binary-tensor-format.md) | 64B 배수로 정렬된 이진 텐서 청크(tenbin)로 저장해 디코딩 없이 mmap·RDMA 로 바로 사용 | preprocessing-cost, serialization | 1 |
| [`alternating-flip-augmentation`](../ontology/techniques/alternating-flip-augmentation.md) | 무작위 뒤집기 대신 첫 에폭 무작위 후 홀수 에폭마다 전체 반전(교대 뒤집기) | preprocessing-cost, sample-efficiency | 1 |
| [`cache-deterministic-prefix-offline`](../ontology/techniques/cache-deterministic-prefix-offline.md) | 전처리 파이프라인에 placeholder 를 두고 그 앞(결정적) 단계 결과를 오프라인 캐시, 뒤(확률적 증강)는 학습 중 | dataloader-stall, preprocessing-cost | 1 |
| [`compiled-index-builder`](../ontology/techniques/compiled-index-builder.md) | 문서→샘플 인덱스(build_sample_idx)와 데이터셋 혼합 인덱스를 pybind C++로 생성, 결과를 .npy로 캐시 | preprocessing-cost, python-overhead | 1 |
| [`dataloader-init-fast-path`](../ontology/techniques/dataloader-init-fast-path.md) | 인덱스 캐시를 공유 경로에 미리 만들고 fast_cache_load로 파일 존재 검사·랭크 간 배리어 생략, defer_npy_index_mmap으로 mmap을 첫 접근까지 지연, 초기 캐시 구축은 멀티스레드 | host-sync, lock-contention, preprocessing-cost | 1 |
| [`disable-gc-during-import`](../ontology/techniques/disable-gc-during-import.md) | 최상위 import 동안 gc 끄기(SeqIO 등 import 부작용 많을 때 기동 수 분 절약) | developer-time, python-overhead | 1 |
| [`distill-io-cache`](../ontology/techniques/distill-io-cache.md) | 같은 입력·파라미터로 distill 을 다시 부르면 저장해 둔 입출력 numpy 를 재사용해 블록 재실행을 생략 | pcie-transfer, preprocessing-cost | 1 |
| [`fixed-k-heap-observation`](../ontology/techniques/fixed-k-heap-observation.md) | 도로 요소 중 최근접 K개만 크기 K 최대 힙으로 골라(정렬 없음) 고정 크기 관측, 모자라면 0 패딩 | algorithmic-complexity, memory-capacity, preprocessing-cost | 1 |
| [`fp8-weight-cast-cache-microbatch`](../ontology/techniques/fp8-weight-cast-cache-microbatch.md) | 기울기 누적 마이크로배치 중 첫 마이크로배치에서만 가중치를 FP8 로 양자화하고 나머지는 캐시 재사용(is_first_microbatch) | memory-bandwidth, preprocessing-cost | 1 |
| [`full-batch-no-dataloader`](../ontology/techniques/full-batch-no-dataloader.md) | 미니배치 없을 때 데이터 전체를 한 배치로 미리 만들어 매 에폭 재사용(분산 시 랭크별 분할) | dataloader-stall, preprocessing-cost, python-overhead | 1 |
| [`gpu-resident-dataset-augmentation`](../ontology/techniques/gpu-resident-dataset-augmentation.md) | 데이터셋 전체를 GPU 에 uint8 로 올리고 뒤집기·이동·컷아웃을 배치 텐서 마스크 연산으로(DataLoader·CPU 워커 없음) | dataloader-stall, gpu-idle, pcie-transfer, preprocessing-cost | 1 |
| [`gpudirect-storage-read`](../ontology/techniques/gpudirect-storage-read.md) | cuFile(GPUDirect Storage)로 파일을 CPU 바운스 없이 GPU 메모리로 직접 DMA, 미지원 시 핀 바운스 버퍼 호환 모드 | dataloader-stall, memory-roundtrip, pcie-transfer | 1 |
| [`greedy-knapsack-packing-bisect`](../ontology/techniques/greedy-knapsack-packing-bisect.md) | 전처리에서 길이 정렬 후 이분 탐색으로 남은 용량에 맞는 가장 긴 샘플을 골라 채우는 그리디 냅색 패킹 | compute-bound, preprocessing-cost | 1 |
| [`input-pipeline-profile-checklist`](../ontology/techniques/input-pipeline-profile-checklist.md) | 입력 병목 점검표 — 데이터 비동거 IO, 비싼 온라인 전처리(오프라인 1회로), 메트릭 동기화가 prefetch 를 막는 숨은 장벽, 쓰지 않는 특성 조기 제거 | dataloader-stall, host-sync, preprocessing-cost | 1 |
| [`jit-compiled-data-pipeline`](../ontology/techniques/jit-compiled-data-pipeline.md) | 전처리 연산들을 Numba njit(nogil=True, fastmath, parallel prange)로 컴파일해 GIL 없는 스레드에서 배치 단위 실행 | dataloader-stall, preprocessing-cost, python-overhead | 1 |
| [`lazy-set-const-dirty-level`](../ontology/techniques/lazy-set-const-dirty-level.md) | 모델 필드 쓰기를 추적해 필요한 set_const 단계만 실행(변경 없으면 no-op) | preprocessing-cost | 1 |
| [`lookup-table-normalize`](../ontology/techniques/lookup-table-normalize.md) | uint8 픽셀 정규화·dtype 변환을 256x채널 조회표 한 번 접근으로(CPU njit / GPU ElementwiseKernel) | instruction-throughput, preprocessing-cost | 1 |
| [`narrow-dtype-h2d-widen-on-gpu`](../ontology/techniques/narrow-dtype-h2d-widen-on-gpu.md) | input_ids 를 좁은 정수형으로 보내고 GPU 에서 int64 로 변환 — PCIe 전송량 축소 | pcie-transfer | 1 |
| [`offline-pretokenize-shuffle-shards`](../ontology/techniques/offline-pretokenize-shuffle-shards.md) | 토큰화·셔플·고정 길이 패킹을 학습 전에 Ray 로 끝내 tar 샤드로 저장, 학습 루프는 읽기만 | dataloader-stall, gpu-idle, preprocessing-cost | 1 |
| [`on-gpu-data-generation`](../ontology/techniques/on-gpu-data-generation.md) | 학습 샘플(PDE 해)을 Warp 커널로 GPU에서 즉석 생성 — 디스크 I/O·CPU 전처리 없음 | dataloader-stall, pcie-transfer, preprocessing-cost | 1 |
| [`operator-fusion-map-chain`](../ontology/techniques/operator-fusion-map-chain.md) | 연속된 호환 map 연산자를 한 작업으로 융합해 중간 블록 직렬화·객체 저장소 왕복을 없앰 | memory-roundtrip, preprocessing-cost, serialization | 1 |
| [`per-stage-concurrency-pipeline`](../ontology/techniques/per-stage-concurrency-pipeline.md) | 워커 프로세스마다 전체 파이프라인을 도는 대신 단계별로 동시성을 따로 주는 스레드 비동기 파이프라인, 배치는 맨 끝에서 | dataloader-stall, gpu-idle, preprocessing-cost, serialization | 1 |
| [`precompiled-binary-thermo-db`](../ontology/techniques/precompiled-binary-thermo-db.md) | 2000종 이상의 ASCII 열역학·수송 물성 입력(thermo.inp, trans.inp)을 빌드 시 unformatted 이진 DB(thermo.lib, trans.lib)로 사전 컴파일 | preprocessing-cost, serialization | 1 |
| [`precompute-once-augment-cache`](../ontology/techniques/precompute-once-augment-cache.md) | 정규화·뒤집기·반사 패딩을 첫 에폭에 한 번만 계산해 캐시, 이후 에폭은 잘라내기만 | memory-bandwidth, preprocessing-cost | 1 |
| [`precomputed-teacher-cache`](../ontology/techniques/precomputed-teacher-cache.md) | 초안(학생) 학습에 필요한 타깃(교사) 은닉상태·출력을 오프라인으로 한 번 계산해 샤드+인덱스(mmap) 로 저장 — 학습 스텝에서 교사 forward 제거 | compute-bound, preprocessing-cost | 1 |
| [`prefix-bit-bucket-shuffle`](../ontology/techniques/prefix-bit-bucket-shuffle.md) | 정렬을 키 접두 비트로 버킷 셔플 → 파티션 안 정렬 2단계로 나눔(전역 비교 없음) | network-bandwidth, preprocessing-cost | 1 |
| [`pregenerated-task-bank`](../ontology/techniques/pregenerated-task-bank.md) | 수백만 과제를 미리 생성해 압축 저장, 학습 때는 장치 배열 인덱싱으로 샘플 | preprocessing-cost, wallclock-eval-cost | 1 |
| [`preprocess-two-stage-index`](../ontology/techniques/preprocess-two-stage-index.md) | 1단계(SIMD) 에서 구조 문자 위치 색인만 만들고 2단계에서 색인을 따라 해석, ondemand 는 필요한 필드만 지연 파싱 | dataloader-stall, preprocessing-cost | 1 |
| [`preprocessing-result-cache`](../ontology/techniques/preprocessing-result-cache.md) | @tensor_cache 로 같은 cu_seqlens 에 대한 청크 인덱스·오프셋 전처리 결과를 재사용(레이어마다 재계산 안 함) | host-sync, launch-overhead, preprocessing-cost | 1 |
| [`proxy-model-hard-example-selection`](../ontology/techniques/proxy-model-hard-example-selection.md) | 작은 대리모델로 배치 손실 상위 절반만 골라 큰 모델 학습(대리모델은 4스텝에 1번만 역전파) | compute-bound, sample-efficiency | 1 |
| [`regex-validated-bulk-numeric-parse`](../ontology/techniques/regex-validated-bulk-numeric-parse.md) | 정규식으로 숫자 블록만 검증한 뒤 np.fromstring/np.frombuffer 로 일괄 변환 | preprocessing-cost, python-overhead, serialization | 1 |
| [`scan-over-classes-mask-composite`](../ontology/techniques/scan-over-classes-mask-composite.md) | 픽셀 렌더를 블록 종류마다 (index == k) 마스크 × 텍스처를 lax.scan 으로 누적 합성 | branch-divergence, preprocessing-cost | 1 |
| [`segment-parallel-tokenization`](../ontology/techniques/segment-parallel-tokenization.md) | 특수 토큰 바이트 구간을 기록해 두고 그 사이 평문 구간을 added vocab 없는 토크나이저로 encode_batch_fast 병렬 인코딩, 특수 토큰은 ID 직접 삽입 | preprocessing-cost | 1 |
| [`sequence-packing-fixed-shape`](../ontology/techniques/sequence-packing-fixed-shape.md) | 문서를 이어 붙여 고정 길이 청크로 잘라 매 스텝 같은 형상(패딩 마스크 불필요) | dataloader-stall, preprocessing-cost, recompilation | 1 |
| [`shard-to-learner-in-actor`](../ontology/techniques/shard-to-learner-in-actor.md) | 액터 스레드가 궤적을 학습 장치 수로 split 해 device_put_sharded 까지 끝낸 뒤 넘김(학습자 전처리 0) | gpu-idle, pcie-transfer, preprocessing-cost | 1 |
| [`shared-prep-once-broadcast`](../ontology/techniques/shared-prep-once-broadcast.md) | 모든 면이 공유하는 전처리(모서리 샘플링·크기장·시딩, 전체 일의 절반)는 호출 스레드에서 한 번만 하고 결과를 워커에 전송. 큰 파일은 워커를 미리 띄워 파싱과 겹침 | preprocessing-cost, serialization | 1 |
| [`shm-ipc-zero-copy`](../ontology/techniques/shm-ipc-zero-copy.md) | 다중 프로세스 워커 결과 배열을 공유 메모리에 써서 이름만 큐로 넘김(pickle 복사 제거) | memory-roundtrip, serialization | 1 |
| [`streaming-cache-quick-start`](../ontology/techniques/streaming-cache-quick-start.md) | 토큰화 결과를 TensorStore(Zarr) 열 저장 캐시(data+offsets JaggedArray)로 쓰면서 동시에 읽어 캐시 구축 중에도 학습 시작, 원장(ledger)으로 재사용 오류 방지 | dataloader-stall, gpu-idle, preprocessing-cost | 1 |
| [`topk-filter-observation`](../ontology/techniques/topk-filter-observation.md) | 거리 계산 후 lax.top_k 로 최근접 도로점 K개만 남김(무효점은 inf) | memory-bandwidth, preprocessing-cost | 1 |
| [`versioned-table-cache`](../ontology/techniques/versioned-table-cache.md) | 생성한 표를 msgpack+zlib로 디스크 캐시, 해상도 바뀌면 자동 재생성 | preprocessing-cost, wallclock-eval-cost | 1 |
| [`vocab-as-hot-cache`](../ontology/techniques/vocab-as-hot-cache.md) | BPE 결과 LRU 캐시(RwLock) 대신 어휘 테이블 조회 자체를 캐시로 — 조각이 통째 토큰이면 즉시 반환 | lock-contention, preprocessing-cost | 1 |

## postprocessing-reduction

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`async-checkpoint-writer`](../ontology/techniques/async-checkpoint-writer.md) | 최고 모델 체크포인트를 크기 1 큐 데몬 스레드로 비동기 저장 | gpu-idle, host-sync, memory-capacity, postprocessing-cost, serialization | 10 |
| [`async-metrics-bookkeeping`](../ontology/techniques/async-metrics-bookkeeping.md) | 지표를 GPU 텐서로 쌓아 두고 metrics_collect_interval(기본 5)마다 한꺼번에 CPU로 옮겨 별도 CPU 프로세스 그룹 + 스레드풀에서 비동기 all-reduce·로깅 | gpu-idle, host-sync, postprocessing-cost | 2 |
| [`chunked-vocab-logsumexp`](../ontology/techniques/chunked-vocab-logsumexp.md) | 큰 어휘 교차 엔트로피를 어휘 청크별 logsumexp 후 재축약 | activation-memory, low-occupancy, memory-bandwidth, postprocessing-cost, register-pressure | 2 |
| [`decimated-output-io`](../ontology/techniques/decimated-output-io.md) | 저장 주기(save_freq)·저장 시점(save_pts)만 기록, 적분 dt 와 분리 | memory-capacity, postprocessing-cost | 2 |
| [`headless-training-mode`](../ontology/techniques/headless-training-mode.md) | headless=True 면 그림·창·입력 처리와 렌더·저장 헬퍼를 전부 no-op | postprocessing-cost, wallclock-eval-cost | 2 |
| [`multi-tier-emergency-checkpoint`](../ontology/techniques/multi-tier-emergency-checkpoint.md) | 자주 저장하는 로컬(호스트 RAM·로컬 디스크) 체크포인트와 드문 영구 저장 체크포인트를 분리, 장애 시 다른 슬라이스 복제본에서 복구 | postprocessing-cost, straggler, wallclock-eval-cost | 2 |
| [`output-variable-subset`](../ontology/techniques/output-variable-subset.md) | 필요한 출력 변수만 솔버 안에서 계산·저장, 긴 실험은 구간 처음·끝만 저장(store_first_last) | memory-bandwidth, memory-capacity, postprocessing-cost | 2 |
| [`postprocess-in-graph`](../ontology/techniques/postprocess-in-graph.md) | 박스 xywh→xyxy 변환·클래스 최대값(argmax)·점수 곱을 모델 그래프 안에 넣어 가속기에서 실행, 출력 텐서를 작게 | pcie-transfer, postprocessing-cost | 2 |
| [`replicated-tensor-dedup-save`](../ontology/techniques/replicated-tensor-dedup-save.md) | 모든 랭크에 복제된 텐서(DDP 파라미터 등)는 쓰기 부하가 가장 작은 랭크 하나에 배정해 분산 저장 | communication, load-imbalance, network-bandwidth, postprocessing-cost | 2 |
| [`throttled-host-logging`](../ontology/techniques/throttled-host-logging.md) | 이력·로그·체크포인트·결과 파일 쓰기를 log_every/output_every/serialise_every 로 띄엄띄엄 — 그 외 스텝은 손실을 호스트로 안 가져옴 | host-sync, postprocessing-cost | 2 |
| [`atomic-checkpoint-write`](../ontology/techniques/atomic-checkpoint-write.md) | 체크포인트를 임시 파일에 쓰고 os.replace 로 교체, 최근 N 개만 유지 | correctness-risk, postprocessing-cost | 1 |
| [`background-lz4-stream-compression`](../ontology/techniques/background-lz4-stream-compression.md) | 수집 스레드가 고정 프레임 단위로 LZ4 스트림 압축해 전송(호출 스레드와 분리) | network-bandwidth, postprocessing-cost, serialization | 1 |
| [`c-extension-io-parser`](../ontology/techniques/c-extension-io-parser.md) | 큰 CSV·삼각망(.tri) 파일 읽기를 C 확장으로 - 행 수를 먼저 세어 NumPy 배열을 한 번에 할당하고 열별로 채움 | postprocessing-cost, python-overhead | 1 |
| [`case-property-cache`](../ontology/techniques/case-property-cache.md) | 실행 행렬 케이스별 상태(반복 수·완료 여부 등)를 CaseCache 에 메모해 수천 케이스 상태 조회 시 파일 재파싱 방지 | postprocessing-cost | 1 |
| [`compute-io-overlap-async`](../ontology/techniques/compute-io-overlap-async.md) | GPU 계산은 비동기로 걸어 두고 그동안 호스트가 직전 결과를 디스크에 쓰기(출력 후처리를 계산 뒤로 숨김) | gpu-idle, host-sync, postprocessing-cost | 1 |
| [`device-callback-logging`](../ontology/techniques/device-callback-logging.md) | jit 루프 안에서 jax.debug.callback 으로 지표만 호스트에 비동기 전달 | host-sync, postprocessing-cost | 1 |
| [`eval-generation-length-cap`](../ontology/techniques/eval-generation-length-cap.md) | 평가 생성 길이를 max_length·max_new_tokens 중 작은 값으로 제한 | postprocessing-cost, tail-latency, wallclock-eval-cost | 1 |
| [`fuse-small-pre-post-ops`](../ontology/techniques/fuse-small-pre-post-ops.md) | Q-norm·Q-RoPE·어텐션·O-RoPE(켤레)·FP8 캐스트를 한 커널로 융합해 작은 전·후처리 커널 제거 | launch-overhead, memory-roundtrip, postprocessing-cost, preprocessing-cost | 1 |
| [`gpu-batched-rendering`](../ontology/techniques/gpu-batched-rendering.md) | 모든 env 의 카메라를 GPU 배치 렌더(SAPIEN 래스터)로 한 번에, 포즈는 GPU 인덱스로 연결 | gpu-idle, pcie-transfer, postprocessing-cost | 1 |
| [`gumbel-max-fused-sampling`](../ontology/techniques/gumbel-max-fused-sampling.md) | temperature·min-P·범주 표본을 softmax 없이 로짓 한 번 훑기로 — argmax(l/T + Gumbel), min-P 는 l >= max + ln(min_p) | launch-overhead, memory-roundtrip, postprocessing-cost | 1 |
| [`incremental-kmp-stream-parse`](../ontology/techniques/incremental-kmp-stream-parse.md) | 스트리밍 출력에서 구분자를 증분 KMP 로 청크 경계 넘어 매칭, 불완전 UTF-8 은 버퍼 — 앞 텍스트 재스캔 없음 | postprocessing-cost | 1 |
| [`inference-mode-eval`](../ontology/techniques/inference-mode-eval.md) | 평가 루프를 torch.inference_mode + 장치 상주 누적(보상·길이·done 마스크)으로 | host-sync, postprocessing-cost | 1 |
| [`lazy-postprocessing-results`](../ontology/techniques/lazy-postprocessing-results.md) | 출력·이벤트 상태를 시뮬 중 계산하지 않고 상태만 저장, 접근할 때 계산·캐시(LazySimResult) | postprocessing-cost, python-overhead | 1 |
| [`masked-episode-stats`](../ontology/techniques/masked-episode-stats.md) | 에피소드 리턴·길이를 done 곱셈 마스크로 장치에서 누적(파이썬 콜백 없는 통계) | host-sync, postprocessing-cost | 1 |
| [`packed-bitmask-logit-mask-kernel`](../ontology/techniques/packed-bitmask-logit-mask-kernel.md) | 32비트 팩 비트마스크를 로짓에 제자리 적용 — 스레드당 128비트 묶음, 묶음이 전부 허용이면 건너뛰고 전부 금지면 -inf 묶음 하나로 써서 읽기도 생략 | launch-overhead, memory-bandwidth, postprocessing-cost | 1 |
| [`persisted-per-stage-state-cache`](../ontology/techniques/persisted-per-stage-state-cache.md) | 설계 파일에 기능별 결과·상태를 저장해 열 때 타임라인 재평가를 건너뜀, 공유 바디는 한 번만 저장, 크면 상태를 솎음 | memory-capacity, wallclock-eval-cost | 1 |
| [`persistent-output-buffers`](../ontology/techniques/persistent-output-buffers.md) | 측정값을 지속적인 연속 출력 버퍼에 커밋해 반환 텐서 주소를 스텝·리셋 간 고정, 부분 리셋 때는 리셋된 env 측정만 갱신 | memory-roundtrip, postprocessing-cost | 1 |
| [`pipeline-process-split-tokenize-detokenize`](../ontology/techniques/pipeline-process-split-tokenize-detokenize.md) | 토큰화(HTTP 서버)·스케줄(라우터)·추론·디토큰화를 서로 다른 프로세스로 분리해 GIL 경합 없이 전·후처리를 추론과 겹침 | gpu-idle, postprocessing-cost, preprocessing-cost, python-overhead | 1 |
| [`replica-parallel-save`](../ontology/techniques/replica-parallel-save.md) | 여러 장치에 복제된 샤드를 나눌 수 있는 축으로 복제본 수만큼 잘라 각 복제본이 조각 하나만 호스트로 옮겨 저장 | load-imbalance, pcie-transfer, postprocessing-cost | 1 |
| [`sampled-periodic-eval-set`](../ontology/techniques/sampled-periodic-eval-set.md) | 주기 평가는 시간 간격 아닌 스텝 간격, 전체 평가셋 대신 편향 없는 표본 — 평가 배치는 학습 배치 이상(활성값 저장 불필요) | gpu-idle, postprocessing-cost, wallclock-eval-cost | 1 |
| [`separate-eval-job-from-checkpoints`](../ontology/techniques/separate-eval-job-from-checkpoints.md) | 평가를 학습 잡 안(EveryNSteps) 또는 별도 잡(StandaloneEveryCheckpoint: 새 체크포인트마다, 느리면 중간 건너뜀)으로, 여러 평가는 job_group 으로 한 잡에 | gpu-idle, wallclock-eval-cost | 1 |
| [`sequential-loop-cpu-fallback`](../ontology/techniques/sequential-loop-cpu-fallback.md) | 재귀(y[t]가 y[t-1]에 의존) 예측은 작은 벡터 연산이라 GPU 런치 오버헤드가 지배 → 입력을 한 번에 CPU 로 옮겨 NumPy 로 돌리고 결과만 원래 장치·네임스페이스로 반환 | latency-bound, launch-overhead | 1 |
| [`single-consumer-history-queue`](../ontology/techniques/single-consumer-history-queue.md) | 실행 이력 항목을 무한 큐에 넣고 소비자 스레드 하나가 플러그인·파일 기록을 처리 | lock-contention, postprocessing-cost, tail-latency | 1 |
| [`single-step-history-storage`](../ontology/techniques/single-step-history-storage.md) | SMC 중간 세대 기록을 버리고 마지막 세대만 메모리에 유지 | memory-capacity, postprocessing-cost | 1 |
| [`sorting-free-sampling`](../ontology/techniques/sorting-free-sampling.md) | Top-K/Top-P 샘플링을 정렬 없이 — 균등 난수 역CDF 샘플 후 두 피벗 이분으로 거부·재시도(블록 스캔·리덕션) | algorithmic-complexity, host-sync, postprocessing-cost | 1 |
| [`step-continuation-skip-stage`](../ontology/techniques/step-continuation-skip-stage.md) | persistent batch 에서 관측용 mjSTAGE_VEL 계산을 다음 스텝 전반부로 재사용(mj_step2 로 이어하기) — 결과가 전체 스텝과 같을 때만 | postprocessing-cost | 1 |
| [`throttled-solver-callback-strict-fail`](../ontology/techniques/throttled-solver-callback-strict-fail.md) | 반복 콜백은 반복 수만 세고 표시는 제한, 끝나면 비유한·미수렴·breakdown 을 예외로 올림 | correctness-risk, postprocessing-cost | 1 |
| [`tiered-result-archiving`](../ontology/techniques/tiered-result-archiving.md) | 결과 정리를 clean(재시작 파일 등 일부) / archive(그룹·폴더 tar 후 원본 삭제) / skeleton(최소만 남김) 단계로 나눈 보관 정책 | memory-capacity, postprocessing-cost | 1 |
| [`time-and-step-checkpoint-policy`](../ontology/techniques/time-and-step-checkpoint-policy.md) | 최소 시간 간격(save_interval) 임시 체크포인트 + 스텝 정책 영구 체크포인트를 함께, 오래된 임시본 삭제 | postprocessing-cost, serialization | 1 |
| [`version-stamped-derived-cache`](../ontology/techniques/version-stamped-derived-cache.md) | 파생 속성 값을 (소유자, 데이터, 버전) 캐시로 객체에 붙여두고, 하위 속성이 바뀔 때 속성 전역 버전만 올려 다음 조회 때 버전 불일치면 재계산 - 개별 무효화 순회 없음 | algorithmic-complexity, python-overhead | 1 |
| [`worker-columnar-transfer`](../ontology/techniques/worker-columnar-transfer.md) | 로그 파싱을 워커 스레드로, 결과를 필드별 Float64Array 열로 만들어 transfer(무복사) 반환 | postprocessing-cost, serialization | 1 |
| [`zero-copy-serialization`](../ontology/techniques/zero-copy-serialization.md) | 대부분 텐서를 pickle 없이 원시 바이트(memoryview)로 직렬화 | memory-roundtrip, serialization | 1 |

