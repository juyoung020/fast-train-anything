# 기법 카탈로그 (분류별)

`tfa build`가 생성. 저장소 수 = 이 기법이 근거와 함께 확인된 저장소 수.

## diagnose

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`amdahl-split-timing`](../ontology/techniques/amdahl-split-timing.md) | 프로파일로 모델 선택이 87% 임을 찾고 단계별 비용 모델 문서화 | developer-time, measurement-error | 9 |
| [`layered-profiling`](../ontology/techniques/layered-profiling.md) | 함수 데코레이터로 NVTX 범위(@nvtxp)와 MPI 리듀스되는 채널 타이머(@cr, 호출 수·min·max·합) 계측 | developer-time, host-sync, measurement-error, pcie-transfer, python-overhead | 7 |
| [`allocation-count-diagnostics`](../ontology/techniques/allocation-count-diagnostics.md) | 조립 루프를 @allocations 로 감싸 할당 수를 매번 측정·경고(희소 패턴 성장 중·병렬 고정비는 제외) | memory-roundtrip, python-overhead | 1 |
| [`async-activity-buffer-tracing`](../ontology/techniques/async-activity-buffer-tracing.md) | CUPTI 활동 레코드를 고정 크기 비동기 버퍼로 받아 계측 오버헤드 최소화 | host-sync, measurement-error | 1 |
| [`calibration-absmax-hooks`](../ontology/techniques/calibration-absmax-hooks.md) | forward hook 으로 모든 Linear 입력의 채널별 max\|X\| 를 보정 데이터 512개에 걸쳐 누적 | correctness-risk | 1 |
| [`comm-comp-overlap-ratio`](../ontology/techniques/comm-comp-overlap-ratio.md) | 통신 커널 시간 중 계산과 겹친 비율을 누적 상태 스윕으로 계산 | communication | 1 |
| [`copy-volume-sampling`](../ontology/techniques/copy-volume-sampling.md) | memcpy 복사 바이트를 샘플링해 줄별 복사량(MB/s)으로 숨은 데이터 복사 노출 | memory-bandwidth, pcie-transfer, serialization | 1 |
| [`cpu-gpu-correlation-linking`](../ontology/techniques/cpu-gpu-correlation-linking.md) | CPU 런치와 GPU 실행을 correlation id·외부 correlation으로 이어 연산자별 GPU 시간 귀속 | launch-overhead | 1 |
| [`device-choice-benchmark`](../ontology/techniques/device-choice-benchmark.md) | CPU 8코어 대 GPU(A40/A5000) 스텝 시간을 재 전체 런 시간을 환산해 장치 선택 | wallclock-eval-cost | 1 |
| [`dry-run-workload-dump`](../ontology/techniques/dry-run-workload-dump.md) | dry_run 으로 작업량(점유 셀·광선 수)만 덤프해 알고리즘 A/B | developer-time | 1 |
| [`effective-bandwidth-metric`](../ontology/techniques/effective-bandwidth-metric.md) | T_eff = A_eff / t_it (A_eff = 2×갱신 필드 + 고정 필드, 재계산 가능한 필드는 제외) 를 memcopy 상한과 비교 | measurement-error, memory-bandwidth | 1 |
| [`folded-stack-aggregation`](../ontology/techniques/folded-stack-aggregation.md) | 샘플 스택을 'a;b;c 횟수' 한 줄로 접어 도구 간 공통 형식으로 집계 | algorithmic-complexity, python-overhead | 1 |
| [`gil-idle-aware-sampling`](../ontology/techniques/gil-idle-aware-sampling.md) | OS 스레드 상태와 GIL 보유 스레드를 함께 읽어 유휴·GIL 대기 샘플을 분리 | dataloader-stall, python-overhead | 1 |
| [`gpu-idle-time-taxonomy`](../ontology/techniques/gpu-idle-time-taxonomy.md) | GPU 유휴 시간을 호스트 대기·커널 간 지연·기타로 분류 | host-sync, launch-overhead, python-overhead | 1 |
| [`inject-solver-runtime-stats`](../ontology/techniques/inject-solver-runtime-stats.md) | 생성 코드를 정규식으로 패치해 솔버 실행 시간·상태 통계 구조체와 QP 실패 조기 반환 삽입 | correctness-risk, measurement-error | 1 |
| [`kernel-sequence-mining`](../ontology/techniques/kernel-sequence-mining.md) | 자주 반복되는 커널 열을 찾아 융합 후보로 표시 | launch-overhead, memory-roundtrip | 1 |
| [`launch-delay-stats`](../ontology/techniques/launch-delay-stats.md) | CPU 런치 API와 GPU 커널을 correlation id로 짝지어 런치 지연·짧은 커널 통계 | launch-overhead | 1 |
| [`omp-scaling-sweep`](../ontology/techniques/omp-scaling-sweep.md) | OMP_NUM_THREADS 별 하위 프로세스로 실제 병렬 이득 분리 | load-imbalance, measurement-error | 1 |
| [`on-demand-trace-trigger`](../ontology/techniques/on-demand-trace-trigger.md) | 실행 중 작업에 설정 파일·데몬으로 추적을 원격 촉발 | developer-time | 1 |
| [`out-of-process-sampling`](../ontology/techniques/out-of-process-sampling.md) | 대상 프로세스 메모리를 외부에서 읽어 스택 샘플링(계측 코드 없이) | measurement-error, python-overhead | 1 |
| [`per-thread-lockfree-event-queue`](../ontology/techniques/per-thread-lockfree-event-queue.md) | 계측 이벤트를 스레드별 토큰의 무잠금 큐 슬롯에 직접 쓰고 tail만 release로 갱신 | host-sync, measurement-error | 1 |
| [`portability-blockers`](../ontology/techniques/portability-blockers.md) | 핫스팟마다 I/O·난수·전역 상태·엔트리 스크립트 소재 등 이식 차단 사유를 붙이고 헬퍼의 차단 사유를 호출자에 전파 | correctness-risk, developer-time | 1 |
| [`roofline-analysis`](../ontology/techniques/roofline-analysis.md) | 프로파일의 유용 FLOP·바이트 합으로 커널별 루프라인 위치 계산 | compute-bound, measurement-error, memory-bandwidth | 1 |
| [`roofline-cost-model`](../ontology/techniques/roofline-cost-model.md) | 커널 시간 = 첫 읽기(DRAM)+재읽기(캐시 크기에 따라 L2 2.5배·L1 8배)+쓰기, 연산시간과 95% 겹침 가정 + 발사 1µs | compute-bound, launch-overhead, memory-bandwidth | 1 |
| [`signal-deferral-python-native-split`](../ontology/techniques/signal-deferral-python-native-split.md) | 타이머 시그널이 네이티브 호출 동안 지연되는 성질로 줄별 파이썬/네이티브 시간 분리 | python-overhead | 1 |
| [`smallest-layer-first-porting`](../ontology/techniques/smallest-layer-first-porting.md) | GPU 이식은 가속 모드→네이티브 라이브러리→직접 커널 순으로 가장 덜 침습적인 층부터, GPU 네이티브 프레임워크 코드는 그 안에서 최적화 | correctness-risk, developer-time | 1 |
| [`straggler-rank-detection`](../ontology/techniques/straggler-rank-detection.md) | 지배적 통신 커널의 시작 시각 편차로 느린 랭크 찾기 | load-imbalance, straggler | 1 |
| [`threshold-allocation-sampling`](../ontology/techniques/threshold-allocation-sampling.md) | 할당-해제 순변화가 임계(1MB)를 넘을 때만 샘플 기록하는 저비용 메모리 프로파일 | measurement-error, memory-capacity | 1 |
| [`tight-feedback-loop-first`](../ontology/techniques/tight-feedback-loop-first.md) | 고치기 전에 빠르고 결정적이며 실패를 잡을 수 있는 명령 하나부터 만들기 | developer-time, measurement-error | 1 |
| [`trace-critical-path-attribution`](../ontology/techniques/trace-critical-path-attribution.md) | 트레이스로 CPU 연산자·런치·커널 의존 그래프를 만들고 최장 경로로 병목 종류 판정 | communication, dataloader-stall, host-sync, launch-overhead | 1 |

## kernel-structure

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`substeps-in-kernel`](../ontology/techniques/substeps-in-kernel.md) | 제어 한 스텝의 물리 하위 스텝 n 회를 mj_step(model, data, nstep) 한 번의 C 호출로 | launch-overhead, memory-roundtrip, python-overhead | 9 |
| [`lazy-auxiliary-compute`](../ontology/techniques/lazy-auxiliary-compute.md) | 필요 없으면 이상점(ideal point) 계산을 끈다 | algorithmic-complexity, launch-overhead, memory-roundtrip, python-overhead, wallclock-eval-cost | 8 |
| [`split-k-stream-k`](../ontology/techniques/split-k-stream-k.md) | 출력 열을 SM 수에 맞춰 stripe 로 나누고 k 축이 갈라진 곳만 전역 락으로 순차 축약(stream-K 류) | load-imbalance, low-occupancy, tail-latency | 4 |
| [`thread-per-entity`](../ontology/techniques/thread-per-entity.md) | 스레드 1개 = 궤적 1개 | launch-overhead, low-occupancy, memory-roundtrip | 3 |
| [`batched-small-system-team-per-cluster`](../ontology/techniques/batched-small-system-team-per-cluster.md) | 지역 소형 선형계 수천 개를 팀(블록) 하나당 하나로 배치 풀이 | launch-overhead, low-occupancy | 1 |
| [`cyclic-half-sweep-gpu`](../ontology/techniques/cyclic-half-sweep-gpu.md) | GPU 에서 대칭 절반 쌍을 순환 오프셋으로 스레드 균등 분배 + 공유메모리 교환 | branch-divergence, compute-bound, load-imbalance | 1 |
| [`demote-loop-unique-atomics`](../ontology/techniques/demote-loop-unique-atomics.md) | 루프 인덱스로 유일하게 접근되는 주소의 원자 연산을 load-add-store로 강등 | instruction-throughput | 1 |
| [`embed-solver-in-graph`](../ontology/techniques/embed-solver-in-graph.md) | ODE·근 찾기·보간을 계산 그래프 노드로 내장 | launch-overhead, python-overhead | 1 |
| [`entropy-guided-blending`](../ontology/techniques/entropy-guided-blending.md) | 엔트로피 잔차가 양일 때만 안정화 볼륨적분으로 국소 전환 | wallclock-eval-cost | 1 |
| [`gae-thread-per-row-vector-io`](../ontology/techniques/gae-thread-per-row-vector-io.md) | GAE/V-trace 를 행(env)당 스레드 1개 역방향 루프로, 16바이트 벡터 로드·저장 + 언롤 | launch-overhead, memory-bandwidth | 1 |
| [`interaction-list-freeze`](../ontology/techniques/interaction-list-freeze.md) | 상호작용 목록을 매 반복 다시 만들지 않고 지정 반복 이후 고정 | algorithmic-complexity | 1 |
| [`megakernel-whole-solve`](../ontology/techniques/megakernel-whole-solve.md) | linesearch 의 jv·quad·qacc/Ma/Jaref 갱신 융합 + 3개 alpha 동시 평가 + 지연 로드 | launch-overhead, memory-roundtrip, register-pressure | 1 |
| [`moe-token-align-sort`](../ontology/techniques/moe-token-align-sort.md) | MoE 토큰을 전문가별로 히스토그램·워프 스캔으로 정렬하고 블록 크기로 패딩(단일 CTA, 랭크는 레지스터 보관) | launch-overhead, load-imbalance | 1 |
| [`multirate-sensor-update`](../ontology/techniques/multirate-sensor-update.md) | 물리 적분 주기와 추정 필터 갱신 주기를 누산기로 분리 | wallclock-eval-cost | 1 |
| [`persistent-megakernel-taskgraph`](../ontology/techniques/persistent-megakernel-taskgraph.md) | 지속형 메가커널 + 장치 태스크 그래프 스케줄러 | host-sync, launch-overhead, low-occupancy | 1 |
| [`persistent-reduction`](../ontology/techniques/persistent-reduction.md) | 짧은 축소는 한 블록이 축소 축 전체를 레지스터에 올려 루프 없이 한 번에(다중 변형 런타임 선택) | launch-overhead, memory-roundtrip | 1 |
| [`persistent-tile-scheduler`](../ontology/techniques/persistent-tile-scheduler.md) | SM 수만큼 지속 CTA 를 띄우고 타일 스케줄러가 출력 타일을 순회 배정(클러스터·래스터 스위즐) | cache-miss, launch-overhead, load-imbalance | 1 |
| [`scan-unroll`](../ontology/techniques/scan-unroll.md) | lax.scan unroll 인자로 루프 본문 펼치기 | launch-overhead | 1 |
| [`split-reduction-two-stage`](../ontology/techniques/split-reduction-two-stage.md) | 출력이 적은 긴 축소를 두 단계(부분합 → 최종합)로 쪼개 SM을 채움 | load-imbalance, low-occupancy | 1 |
| [`thread-block-cluster-launch`](../ontology/techniques/thread-block-cluster-launch.md) | Hopper 스레드 블록 클러스터(__cluster_dims__) 지정, 블록 수가 클러스터 배수인지 검사 | memory-bandwidth | 1 |
| [`thread-local-reduction`](../ontology/techniques/thread-local-reduction.md) | 오프로드 안의 전역 원자 리덕션(add/max/min)을 스레드 로컬 버퍼 누적 후 스레드당 원자 1번으로 자동 변환 | instruction-throughput, memory-bandwidth | 1 |
| [`tree-level-parallel-sweep`](../ontology/techniques/tree-level-parallel-sweep.md) | 운동학 트리를 레벨별로 훑어 env당 레인 8개가 한 레벨의 링크를 병렬 처리 | latency-bound, load-imbalance | 1 |
| [`two-stage-partial-reduction`](../ontology/techniques/two-stage-partial-reduction.md) | 기울기 열 합을 GROUP_SIZE_M 개 부분 버퍼에 잠금(atomic_cas)으로 누적 후 2단계 커널로 최종 합 | communication, memory-bandwidth | 1 |
| [`warp-aggregated-work-claim`](../ontology/techniques/warp-aggregated-work-claim.md) | 워프 대표 1스레드가 atomic으로 작업 묶음을 받고 shfl로 나눔 | instruction-throughput, load-imbalance | 1 |
| [`warp-per-entity`](../ontology/techniques/warp-per-entity.md) | 큰 상태는 궤적당 워프 1개(opt-in) | register-pressure | 1 |
| [`warp-role-specialization`](../ontology/techniques/warp-role-specialization.md) | 블록 안 워프를 알림(notify)·전송(dispatch) 역할로 나눠 메타데이터 교환과 본 데이터 전송을 동시에 | latency-bound, low-occupancy | 1 |
| [`warp-shuffle-reduce-then-atomic`](../ontology/techniques/warp-shuffle-reduce-then-atomic.md) | 워프가 꽉 찼으면 shfl_down 5단계 리덕션 후 레인 0만 원자 연산, 아니면 그냥 원자 | instruction-throughput, memory-bandwidth | 1 |
| [`warp-shuffle-reduction`](../ontology/techniques/warp-shuffle-reduction.md) | __shfl_xor_sync 워프 축소 → 공유메모리 32칸 → 다시 워프 축소의 2단 블록 축소 | host-sync, memory-roundtrip | 1 |

## memory-layout

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`fixed-capacity-buffers`](../ontology/techniques/fixed-capacity-buffers.md) | 프레임마다 버퍼 재할당 대신 scratch 보존·valid 플래그로 무효화 | correctness-risk, launch-overhead, memory-bandwidth, memory-capacity, memory-roundtrip, recompilation | 11 |
| [`soa-layout`](../ontology/techniques/soa-layout.md) | 필드 마지막 축이 ENVS (env 축이 가장 빠르게 변함), 협력 커널용 배열만 env-first | memory-bandwidth, uncoalesced-access | 5 |
| [`table-interp-search`](../ontology/techniques/table-interp-search.md) | 이득 스케줄링 PID/LQR 이득을 HDF5 격자 + 보간 조회 | algorithmic-complexity, branch-divergence, python-overhead, wallclock-eval-cost | 5 |
| [`shared-memory-stencil-cache`](../ontology/techniques/shared-memory-stencil-cache.md) | 커널 시작에 반복 데이터 디스크립터(IterativeSolveData)를 공유메모리로 복사 | memory-bandwidth, memory-roundtrip | 4 |
| [`smem-swizzle-bank-conflict`](../ontology/techniques/smem-swizzle-bank-conflict.md) | 공유메모리 패딩·선형화(스위즐)로 뱅크 충돌 제거 | instruction-throughput, memory-bandwidth | 4 |
| [`vectorized-128bit-loads`](../ontology/techniques/vectorized-128bit-loads.md) | 정렬 안 맞는 앞부분만 스칼라로 처리하고 나머지는 128비트 벡터 적재 | instruction-throughput, memory-bandwidth, uncoalesced-access | 4 |
| [`objective-memo-cache`](../ontology/techniques/objective-memo-cache.md) | 평가한 점을 해시 키 캐시로 재평가 방지 | wallclock-eval-cost | 3 |
| [`offline-weight-repack`](../ontology/techniques/offline-weight-repack.md) | 가중치를 커널 fragment·텐서코어 레지스터 순서로 미리 재배치해 저장 | instruction-throughput, latency-bound, memory-bandwidth, uncoalesced-access | 3 |
| [`same-input-eval-cache`](../ontology/techniques/same-input-eval-cache.md) | 입력이 같으면 Nexus 재평가 생략 | wallclock-eval-cost | 3 |
| [`arena-allocator-no-malloc-hotpath`](../ontology/techniques/arena-allocator-no-malloc-hotpath.md) | 단일 arena를 head(비영구)·temporary(범위)·tail(영구) 세 구역으로 — 런타임 malloc 없음 | memory-capacity, memory-roundtrip, tail-latency | 2 |
| [`auto-dense-sparse`](../ontology/techniques/auto-dense-sparse.md) | 혼합 dense/sparse 블록 행렬 유틸(libsparse), 선형 UVLM 은 use_sparse 기본 | memory-bandwidth, memory-capacity | 2 |
| [`cache-hint-loads`](../ontology/techniques/cache-hint-loads.md) | 무작위 코드북 조회는 ld.cg(L1 우회, L2 캐시)로 — 재사용 없는 스트리밍이 L1 을 오염시키지 않게(주석상 2배 이상) | cache-miss, correctness-risk, memory-bandwidth | 2 |
| [`static-small-matrices`](../ontology/techniques/static-small-matrices.md) | 소형 상태·야코비안을 StaticArrays(SVector/SMatrix)로 스택 할당 | memory-bandwidth, memory-capacity, python-overhead | 2 |
| [`aa-inplace-streaming`](../ontology/techniques/aa-inplace-streaming.md) | 격자 볼츠만 AA 패턴 — 버퍼 하나로 충돌과 스트리밍을 제자리에서 | memory-bandwidth, memory-capacity | 1 |
| [`ad-prepare-cache`](../ontology/techniques/ad-prepare-cache.md) | DifferentiationInterface prepare_* 로 AD 준비물·작업 버퍼 1회 생성 후 재사용 | memory-capacity, python-overhead | 1 |
| [`aosoa-batch32`](../ontology/techniques/aosoa-batch32.md) | 제약 32개를 한 배치 구조체에 [32] 배열로 넣고 128/256바이트 정렬 — 레인 i가 원소 i | memory-bandwidth, uncoalesced-access | 1 |
| [`atomic-ring-slot-reservation`](../ontology/techniques/atomic-ring-slot-reservation.md) | 공유 링 버퍼 슬롯을 atomicAdd 한 번으로 연속 예약, 마지막 슬롯 가용만 확인 | host-sync, latency-bound | 1 |
| [`binned-memory-pool`](../ontology/techniques/binned-memory-pool.md) | 크기를 지수+상위 비트(가수) 빈으로 나눠 해제 블록을 재사용하는 장치 메모리 풀 | host-sync, memory-capacity | 1 |
| [`cache-hint-loads-stores`](../ontology/techniques/cache-hint-loads-stores.md) | 다시 안 읽을 데이터는 __ldcs/__stcs(streaming), L2에만 둘 데이터는 __stcg로 캐시 오염 방지 | cache-miss, memory-bandwidth | 1 |
| [`cache-rho-at-insertion`](../ontology/techniques/cache-rho-at-insertion.md) | rho=1/s·y 를 쌍 삽입 시 한 번 계산해 순환 버퍼에 저장 | algorithmic-complexity | 1 |
| [`channels-last-cudnn-benchmark`](../ontology/techniques/channels-last-cudnn-benchmark.md) | channels_last 메모리 형식 + cudnn.benchmark (환경변수로 켜는 실험 토글) | memory-bandwidth | 1 |
| [`chunked-assembly`](../ontology/techniques/chunked-assembly.md) | 메모리 상한을 두고 셀을 묶음 단위로 조립 | memory-capacity, python-overhead | 1 |
| [`chunked-broadcast-geometry-queries`](../ontology/techniques/chunked-broadcast-geometry-queries.md) | 점×면 브로드캐스트 계산을 메모리 상한(약 5e5 원소) 크기 덩어리로 나눠 처리 | memory-capacity, python-overhead | 1 |
| [`contact-reduction-binning`](../ontology/techniques/contact-reduction-binning.md) | 메시 접촉을 법선 bin×공간 극단·bin별 최대 깊이·복셀별 최대 깊이 슬롯으로 대표 부분집합만 유지 | algorithmic-complexity, memory-capacity | 1 |
| [`coop-lanes-obs-write`](../ontology/techniques/coop-lanes-obs-write.md) | 시뮬은 lane 0 이 하고 관측 쓰기는 env 당 8 lane 이 나눠 coalesced 기록 | memory-bandwidth, uncoalesced-access | 1 |
| [`csr-row-kernels`](../ontology/techniques/csr-row-kernels.md) | 희소행렬 CSC→CSR 전환 + 행(셀) 기준 커널 | memory-bandwidth, uncoalesced-access | 1 |
| [`device-resident-static-geometry`](../ontology/techniques/device-resident-static-geometry.md) | 정적 장애물 기하를 한 번 텐서화해 장치에 상주, 매 스텝 충돌 검사를 장치에서 | host-sync, pcie-transfer | 1 |
| [`flat-comm-buffer-views`](../ontology/techniques/flat-comm-buffer-views.md) | 랭크별 블록을 64B 정렬된 단일 평탄 버퍼의 view 로 잡아 all_gather_into_tensor 한 번 | communication, launch-overhead | 1 |
| [`float4-pack-spare-lane`](../ontology/techniques/float4-pack-spare-lane.md) | vec3 를 float4 로 저장하고 남는 w 칸에 스칼라(최소 충격량·응답 등)를 넣어 16바이트 벡터 로드 1번으로 | instruction-throughput, memory-bandwidth | 1 |
| [`frequent-directions-sketch`](../ontology/techniques/frequent-directions-sketch.md) | 기울기를 스트리밍으로 받아 frequent directions 스케치(메모리 dim 열) | memory-capacity | 1 |
| [`geometric-result-buffer-growth`](../ontology/techniques/geometric-result-buffer-growth.md) | 결과 버퍼를 남은 시간 비율로 추정해 덩어리로 늘림 | memory-bandwidth | 1 |
| [`gpu-residency-tracking`](../ontology/techniques/gpu-residency-tracking.md) | GPU 텐서 핸들의 상주 여부를 추적해 불필요한 gather(장치→호스트 복사) 회피 | host-sync, pcie-transfer | 1 |
| [`graph-renumbering-locality`](../ontology/techniques/graph-renumbering-locality.md) | SCOTCH k-분할로 정점 재번호화(캐시 지역성) | memory-bandwidth, uncoalesced-access | 1 |
| [`heat-based-tiered-residency`](../ontology/techniques/heat-based-tiered-residency.md) | 측정한 사용 빈도로 가중치를 VRAM/RAM/디스크 계층에 배치(LRU+고정 핫셋) | memory-capacity, pcie-transfer | 1 |
| [`hierarchical-state-views`](../ontology/techniques/hierarchical-state-views.md) | 하위 모델이 부모 평탄 상태 벡터의 뷰를 공유 | memory-roundtrip, python-overhead | 1 |
| [`immediate-mesh-batching`](../ontology/techniques/immediate-mesh-batching.md) | 문자열 전체 글리프를 한 메시로 모아 1회 그리기 | launch-overhead | 1 |
| [`isbits-immutable-outputs`](../ontology/techniques/isbits-immutable-outputs.md) | 출력은 스택 할당 isbits 불변 구조체로 | memory-roundtrip | 1 |
| [`iterative-butterfly-twiddle-rom`](../ontology/techniques/iterative-butterfly-twiddle-rom.md) | 단일 나비 반복 FFT + 1/4파 트위들 ROM + 2의 거듭제곱 보폭을 시프트로 | instruction-throughput, memory-capacity | 1 |
| [`kv-cache-16b-interleaved-layout`](../ontology/techniques/kv-cache-16b-interleaved-layout.md) | K 캐시를 [B,H,Dh/x,L,x](x=16바이트 원소 수)로 두어 스레드마다 16B 벡터 적재 | memory-bandwidth, uncoalesced-access | 1 |
| [`l1-no-allocate-streaming-load`](../ontology/techniques/l1-no-allocate-streaming-load.md) | 한 번만 읽는 원격·스트리밍 데이터는 ld.global.nc.L1::no_allocate 로 L1 오염 없이 적재 | cache-miss, memory-bandwidth | 1 |
| [`l2-evict-first-streaming-loads`](../ontology/techniques/l2-evict-first-streaming-loads.md) | 한 번만 읽는 가중치는 L2 evict_first 캐시 힌트로 읽어 재사용 데이터(활성·출력) 자리를 지킴 | cache-miss, memory-bandwidth | 1 |
| [`lazy-chunked-field-cache`](../ontology/techniques/lazy-chunked-field-cache.md) | 3D 장을 청크 단위로 처음 조회될 때만 계산·캐시(비트셋) | memory-capacity, wallclock-eval-cost | 1 |
| [`lazy-representation-cache`](../ontology/techniques/lazy-representation-cache.md) | 여러 표현(쿼터니언·오일러·회전행렬, int/float)을 상태 비트로 관리해 요청 시에만 변환 | algorithmic-complexity | 1 |
| [`licm-global-loads`](../ontology/techniques/licm-global-loads.md) | 루프 불변 전역 변수 로드를 루프 밖 지역 변수로 끌어올리고 끝에 한 번 저장 | memory-bandwidth, memory-roundtrip | 1 |
| [`linear-in-features-model-matrix`](../ontology/techniques/linear-in-features-model-matrix.md) | 모터 ODE 를 파라미터 변경 시 한 번 만든 상수 행렬과 특징 벡터(ω, i, u, ω·i)의 곱 하나로 평가 | python-overhead | 1 |
| [`locality-renumbering`](../ontology/techniques/locality-renumbering.md) | 요소를 Morton 순서 등으로 재번호해 메모리 지역성 확보, 기존보다 margin 이상 좋을 때만 채택 | memory-bandwidth, uncoalesced-access | 1 |
| [`lru-cache-evict-callback`](../ontology/techniques/lru-cache-evict-callback.md) | 용량 고정 LRU 캐시, 축출 시 콜백으로 GPU 자원 해제 | memory-capacity | 1 |
| [`memory-budgeted-tiling`](../ontology/techniques/memory-budgeted-tiling.md) | 장치 메모리 예산에 맞춘 광선 타일 크기 | memory-capacity, pcie-transfer | 1 |
| [`modid-cache-invalidation`](../ontology/techniques/modid-cache-invalidation.md) | 수정 카운터로 캐시 무효화 | algorithmic-complexity | 1 |
| [`nccl-aligned-bucket-padding`](../ontology/techniques/nccl-aligned-bucket-padding.md) | 파라미터 시작은 64원소 정렬, 버킷 끝은 lcm(DP, 128[, 2^16])로 패딩해 DP 균등 분할과 NCCL 대역폭 확보 | communication, uncoalesced-access | 1 |
| [`nogc-hot-path`](../ontology/techniques/nogc-hot-path.md) | 핫 경로를 @nogc pure 로 표시해 GC 할당 금지 강제 | tail-latency | 1 |
| [`npu-friendly-tensor-layout`](../ontology/techniques/npu-friendly-tensor-layout.md) | 가속기 선호 배치로 변환 — (B,S,C)를 (B,C,1,S)로, Linear를 1x1 Conv2d로 | memory-bandwidth, tensor-core-underuse | 1 |
| [`object-memory-pool`](../ontology/techniques/object-memory-pool.md) | 고정 크기 요소 메모리 풀 | memory-bandwidth | 1 |
| [`offline-weight-prepack-mma-layout`](../ontology/techniques/offline-weight-prepack-mma-layout.md) | 양자화 가중치·스케일을 텐서코어 조각(fragment) 순서로 오프라인 재배열 | instruction-throughput, uncoalesced-access | 1 |
| [`pad-strides-to-alignment`](../ontology/techniques/pad-strides-to-alignment.md) | 텐서 스트라이드·matmul 차원을 128바이트·텐서코어 배수로 패딩 | tensor-core-underuse, uncoalesced-access | 1 |
| [`pad-to-multiple-bound-shapes`](../ontology/techniques/pad-to-multiple-bound-shapes.md) | 시퀀스 길이를 128 배수로 패딩해 커널·캐시 형상 수 제한 | memory-capacity, recompilation | 1 |
| [`per-thread-scratch-buffers`](../ontology/techniques/per-thread-scratch-buffers.md) | 스레드별 작업 버퍼 사전 할당(maxthreadid 개) | memory-bandwidth | 1 |
| [`preallocated-derivative-buffer`](../ontology/techniques/preallocated-derivative-buffer.md) | 미분 벡터 버퍼를 첫 호출에 만들고 이후 슬라이스에 제자리 기록 | python-overhead | 1 |
| [`precomputed-airfoil-maps`](../ontology/techniques/precomputed-airfoil-maps.md) | 2D 익형 공력을 사전 계산 맵에서 보간(점성 결합) | wallclock-eval-cost | 1 |
| [`preflight-memory-budget`](../ontology/techniques/preflight-memory-budget.md) | 할당 전에 필요 메모리를 배열 단위로 계산해 상한·기계 한도와 비교, 거부 메시지에 바꿀 것 제시 | memory-capacity | 1 |
| [`rank-grouped-scatter-add`](../ontology/techniques/rank-grouped-scatter-add.md) | 반복 인덱스 금지 DSL에서 같은 위치 항목을 순위별로 묶어 몇 번의 set으로 조립 | algorithmic-complexity, python-overhead | 1 |
| [`registration-cache-lru`](../ontology/techniques/registration-cache-lru.md) | RDMA 메모리 등록(핀·키 발급)을 구간 트리 + LRU 등록 캐시로 재사용 | latency-bound, pcie-transfer | 1 |
| [`replicate-before-expand`](../ontology/techniques/replicate-before-expand.md) | 한 world 를 만들고 메시 근사·SDF 를 먼저 한 뒤 replicate 로 복제(공유) | developer-time, memory-capacity | 1 |
| [`replicated-smem-table-bank-conflict`](../ontology/techniques/replicated-smem-table-bank-conflict.md) | 공유메모리 조회표를 레인 수만큼 복제 + 257 폭 패딩으로 뱅크 충돌 회피 | cache-miss, instruction-throughput | 1 |
| [`scratch-object-reuse`](../ontology/techniques/scratch-object-reuse.md) | 핫루프 임시 객체 재사용(가변 좌표) | memory-bandwidth, python-overhead | 1 |
| [`scratch-pool-reuse`](../ontology/techniques/scratch-pool-reuse.md) | GIL 해제 후 동시 호출마다 스크래치 버퍼를 풀에서 빌려 쓰고 반납(정상 상태 무할당) | memory-capacity, python-overhead | 1 |
| [`shared-model-params-unbatched`](../ontology/techniques/shared-model-params-unbatched.md) | env마다 같은 모델 상수(링크·DOF 정보)는 env 축 없이 한 벌만 저장, 도메인 랜덤화 때만 배치 | cache-miss, memory-bandwidth | 1 |
| [`simd-element-packing`](../ontology/techniques/simd-element-packing.md) | 채널 축을 SIMD 레지스터 폭(4/8)으로 묶는 elempack 저장 배치 | instruction-throughput, uncoalesced-access | 1 |
| [`smem-codebook-replication-bank-conflict`](../ontology/techniques/smem-codebook-replication-bank-conflict.md) | 작은 코드북(256x8)을 공유메모리에 레인별로 회전 배치해 8벌 복제 — 무작위 인덱스 조회의 뱅크 충돌 제거, 입력 타일은 +1 패딩 | instruction-throughput, memory-bandwidth | 1 |
| [`smem-pad-bank-conflict`](../ontology/techniques/smem-pad-bank-conflict.md) | 공유메모리 2차원 타일에 열 1개 패딩해 뱅크 충돌 제거 | latency-bound, memory-bandwidth | 1 |
| [`sort-by-world-for-locality`](../ontology/techniques/sort-by-world-for-locality.md) | 메가커널 안에서 CUB 원스위프 기수 정렬로 행을 world id 순으로 재배치 | cache-miss, uncoalesced-access | 1 |
| [`space-filling-curve-ordering`](../ontology/techniques/space-filling-curve-ordering.md) | 공간채움곡선 선형 id 로 요소 정렬·저장·분할 | communication, load-imbalance, uncoalesced-access | 1 |
| [`sparse-hierarchical-snode`](../ontology/techniques/sparse-hierarchical-snode.md) | dense/bitmasked/pointer/dynamic 노드를 쌓은 계층 희소 자료구조와 활성 블록 목록 생성(listgen) | algorithmic-complexity, memory-capacity | 1 |
| [`sparse-key-search-over-dense-table`](../ontology/techniques/sparse-key-search-over-dense-table.md) | 조밀 (2^D+1)^3 룩업 대신 정렬 키 탐색 | memory-capacity | 1 |
| [`streaming-no-allocate-access`](../ontology/techniques/streaming-no-allocate-access.md) | 한 번만 지나가는 데이터는 ld.global.L1::no_allocate(비시간적) 적재로 캐시 오염 방지 | cache-miss, memory-bandwidth | 1 |
| [`symmetric-heap-pgas`](../ontology/techniques/symmetric-heap-pgas.md) | 모든 GPU 가 같은 오프셋에 버퍼를 잡는 대칭 힙으로 원격 주소 계산을 오프셋 덧셈으로 | communication, developer-time | 1 |
| [`typed-parameter-buffers`](../ontology/techniques/typed-parameter-buffers.md) | 파라미터를 타입별 버퍼(tunable·constant·discrete·caches)로 나눠 저장 | memory-roundtrip, python-overhead | 1 |
| [`values-only-fixed-pattern-assembly`](../ontology/techniques/values-only-fixed-pattern-assembly.md) | 희소 패턴은 메쉬당 1회, 뉴턴 반복마다 값만 쓰는 무원자 조립 | algorithmic-complexity, correctness-risk, memory-roundtrip | 1 |
| [`vectorized-128bit-tile-copy`](../ontology/techniques/vectorized-128bit-tile-copy.md) | 마지막 축 바이트가 16의 배수·주소 16B 정렬·stride 정렬일 때만 float4 로 전역↔타일 복사(런타임 검사, aligned=True면 컴파일 검사) | instruction-throughput, memory-bandwidth | 1 |
| [`vectorized-reduce-copy-unroll`](../ontology/techniques/vectorized-reduce-copy-unroll.md) | 128비트 팩 단위 휘발성 적재 + 워프 "hunk" 언롤로 다중 소스 감산·다중 목적지 복사를 한 루프에 | instruction-throughput, memory-bandwidth | 1 |
| [`virtual-memory-reserve-grow`](../ontology/techniques/virtual-memory-reserve-grow.md) | 큰 가상주소를 예약해 두고 필요한 만큼만 물리 메모리 매핑해 키우기 | memory-capacity, memory-roundtrip | 1 |
| [`write-into-batch-slot`](../ontology/techniques/write-into-batch-slot.md) | 워커가 최종 배치 배열의 자기 슬롯에 직접 기록(모으기 복사 없음) | memory-roundtrip, serialization | 1 |
| [`zero-alloc-array-wrap`](../ontology/techniques/zero-alloc-array-wrap.md) | 1차원 상태 벡터를 정적 크기 PtrArray 로 무할당 재해석 | memory-bandwidth, python-overhead | 1 |

## registers-occupancy

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`compile-time-dims`](../ontology/techniques/compile-time-dims.md) | 타일 크기·단계 수·그룹 크기를 템플릿 상수로 하고 쓸모 있는 조합만 인스턴스화 | branch-divergence, instruction-throughput, memory-roundtrip, register-pressure | 9 |
| [`register-cap-sweep`](../ontology/techniques/register-cap-sweep.md) | 커널 데코레이터로 launch_bounds·cuda_max_registers(__maxnreg__)·공유메모리 스필 허용 지정 | low-occupancy, register-pressure | 2 |
| [`block-size-specialized-kernels`](../ontology/techniques/block-size-specialized-kernels.md) | 블록 크기(1~6,8)마다 완전 언롤한 BCSR 분해·곱 커널을 따로 둠 | instruction-throughput, memory-bandwidth | 1 |
| [`deferred-register-shuffle`](../ontology/techniques/deferred-register-shuffle.md) | 의존 스톨 생기는 레지스터 재배치를 다른 메모리 요청 발행 뒤로 미뤄 지연 숨김 | latency-bound, memory-roundtrip | 1 |
| [`k-split-intra-block-reduce`](../ontology/techniques/k-split-intra-block-reduce.md) | 출력 타일을 키우지 않고 워프 수를 늘리려 같은 출력 타일을 여러 워프가 k 방향으로 나눠 계산 후 공유메모리 로그 축소 | low-occupancy, register-pressure | 1 |
| [`lane-distributed-triangular-solve`](../ontology/techniques/lane-distributed-triangular-solve.md) | 레인 tid가 tid+i*TILE 행을 레지스터에 들고, 행 j 소유 레인이 풀고 브로드캐스트하는 열 지향 전진·후진 대입 | latency-bound, memory-roundtrip | 1 |
| [`occupancy-sized-launch`](../ontology/techniques/occupancy-sized-launch.md) | 커널 occupancy(최소 grid)에서 world당 스레드 수를 계산(6 waves, 워프 정렬) | load-imbalance, low-occupancy | 1 |
| [`occupancy-sized-persistent-grid`](../ontology/techniques/occupancy-sized-persistent-grid.md) | 사전 컴파일로 레지스터·공유메모리 사용량을 읽어 occupancy 를 계산하고 그리드를 SM×occupancy 로 고정 | launch-overhead, low-occupancy | 1 |
| [`reduction-launch-heuristics`](../ontology/techniques/reduction-launch-heuristics.md) | 축소 블록·워프 수를 크기 힌트에서 계산(스레드당 최소 8원소, r>8192면 최대 32워프) | low-occupancy, register-pressure | 1 |
| [`regcap-from-target-occupancy`](../ontology/techniques/regcap-from-target-occupancy.md) | 목표 블록 수에서 레지스터 상한을 계산해 -maxrregcount와 __launch_bounds__에 박기 | low-occupancy, register-pressure | 1 |
| [`team-size-from-avg-work`](../ontology/techniques/team-size-from-avg-work.md) | 평균 클러스터 크기로 2의 거듭제곱 팀 크기 결정(최소 1워프, 권장 상한) | low-occupancy | 1 |
| [`warp-shuffle-register-lut`](../ontology/techniques/warp-shuffle-register-lut.md) | 16칸 역양자화 표를 레인별 레지스터에 두고 __shfl_sync 로 조회 | cache-miss, memory-bandwidth | 1 |
| [`warpgroup-register-reallocation`](../ontology/techniques/warpgroup-register-reallocation.md) | setmaxnreg 로 생산자 워프 레지스터 반납(40/24)·소비자에 재할당(232/240) | register-pressure | 1 |

## precision

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`fma-control`](../ontology/techniques/fma-control.md) | fmad 스위치(기준은 --fmad=false), CHEAP_CTRL f32 근사 pow | correctness-risk, instruction-throughput, numerical-drift | 3 |
| [`fp32-default`](../ontology/techniques/fp32-default.md) | VLM 패널 좌표·유도속도를 float32 로 | fp64-throughput, memory-bandwidth, memory-capacity | 3 |
| [`mixed-precision-refinement`](../ontology/techniques/mixed-precision-refinement.md) | 정밀도 필요한 양(거리·지연·위상차)만 FP64, 나머지 FP32 | fp64-throughput, memory-bandwidth | 2 |
| [`single-source-dual-precision`](../ontology/techniques/single-source-dual-precision.md) | typedef 하나로 전체 FP32/FP64 빌드 전환 | correctness-risk, fp64-throughput | 2 |
| [`amp-dtype-per-device`](../ontology/techniques/amp-dtype-per-device.md) | CUDA는 fp16+GradScaler, CPU는 bf16(스케일러 없음), MPS는 끔 | correctness-risk, memory-bandwidth | 1 |
| [`amp-gradscaler-optional`](../ontology/techniques/amp-gradscaler-optional.md) | 선택적 AMP(autocast+GradScaler), 스케일러 상태로 클리핑 전 unscale | memory-bandwidth | 1 |
| [`bf16-obs-storage`](../ontology/techniques/bf16-obs-storage.md) | 관측을 bf16 으로 저장(상위 16비트 절단), AVX2 로 8개씩 변환 | memory-bandwidth, pcie-transfer | 1 |
| [`compensated-state-accumulation`](../ontology/techniques/compensated-state-accumulation.md) | 시간 적분 상태 갱신을 TwoSum 보상 합(하이·로 레지스터)으로 | numerical-drift | 1 |
| [`deviation-storage-fp32`](../ontology/techniques/deviation-storage-fp32.md) | 값을 기준값과의 편차로 저장해 FP32 유효숫자 보존(f_q − w_q, T − T0) | numerical-drift | 1 |
| [`eigenvalue-shift-regularization`](../ontology/techniques/eigenvalue-shift-regularization.md) | 랭크 결손 행렬은 최소 고유값만큼 이동 후 epsilon 더해 역근(큰 고유값에 epsilon 흡수 방지) | ill-conditioning, numerical-drift | 1 |
| [`eigh-fp64-fallback`](../ontology/techniques/eigh-fp64-fallback.md) | eigh 실패 시에만 fp64 로 재시도 | fp64-throughput, numerical-drift | 1 |
| [`fast-math-module-option`](../ontology/techniques/fast-math-module-option.md) | 모듈 단위 fast_math·max_unroll·mode(release/debug) 옵션 | instruction-throughput | 1 |
| [`fixed-point-bfp-math`](../ontology/techniques/fixed-point-bfp-math.md) | 물리량별 소수 비트(FRAC) 정한 int32 고정소수점(BFP) 연산 | instruction-throughput | 1 |
| [`fused-broadcast-muladd`](../ontology/techniques/fused-broadcast-muladd.md) | @muladd + @.. 융합 브로드캐스트로 단계 갱신 한 루프·FMA | memory-roundtrip | 1 |
| [`ieee-division-for-parity`](../ontology/techniques/ieee-division-for-parity.md) | CUDA 에서 __fdiv_rn(정확 반올림 나눗셈)로 CPU 와 같은 결과 | correctness-risk, numerical-drift | 1 |
| [`log-sum-exp-weights`](../ontology/techniques/log-sum-exp-weights.md) | 로그 영역 가중치와 log-sum-exp | numerical-drift | 1 |
| [`matmul-precision-scoped`](../ontology/techniques/matmul-precision-scoped.md) | 연산별 fp32 matmul 정밀도 범위 지정 — 고유값 민감 연산은 highest, 누적은 high(TF32), NS 는 bf16 | numerical-drift, tensor-core-underuse | 1 |
| [`polyfit-approx-function`](../ontology/techniques/polyfit-approx-function.md) | 비싼 함수를 구간 다항식 근사로 코드 생성 | fp64-throughput | 1 |
| [`quaternion-norm-control`](../ontology/techniques/quaternion-norm-control.md) | 비단위 쿼터니언 적분용 정규화 제어 항 c_q | numerical-drift | 1 |
| [`relative-coordinates`](../ontology/techniques/relative-coordinates.md) | 격자를 단위 상자로 정규화 후 계산, 끝에 되돌림 | numerical-drift | 1 |
| [`scaled-eps-jitter`](../ontology/techniques/scaled-eps-jitter.md) | (10+n)·eps 대각 지터를 항상 더해 Cholesky 안정화 | ill-conditioning, numerical-drift | 1 |
| [`square-root-qr-covariance`](../ontology/techniques/square-root-qr-covariance.md) | 공분산을 직접 더하지 않고 제곱근 인자 QR 로 합·조건부 역전(수치 안정) | ill-conditioning, numerical-drift | 1 |
| [`switchable-matrix-precision`](../ontology/techniques/switchable-matrix-precision.md) | 조밀 행렬 정밀도 FP64/FP32 전역 전환(sgetrf 로 메모리·시간 절감) | fp64-throughput, memory-capacity | 1 |

## divergence

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`compile-time-branching`](../ontology/techniques/compile-time-branching.md) | 문제 유형(OCP/dense/graph/resto)을 템플릿 인자로 IP 알고리즘을 정적 특수화 | algorithmic-complexity, branch-divergence, developer-time, python-overhead, recompilation, register-pressure | 8 |
| [`fixed-step-integration`](../ontology/techniques/fixed-step-integration.md) | 할당 없는 RK4 + 슈퍼샘플링(내부 스텝) + 입력 1차 홀드 | iteration-count, memory-capacity, python-overhead, tail-latency | 5 |
| [`per-entity-early-exit`](../ontology/techniques/per-entity-early-exit.md) | 속도가 연속 10스텝 임계 이하인 링크는 hibernation(계산 생략) | algorithmic-complexity, load-imbalance, tail-latency | 3 |
| [`mask-instead-of-branch`](../ontology/techniques/mask-instead-of-branch.md) | 비용 판정을 분기 대신 torch.where 마스크로 | branch-divergence, python-overhead | 2 |
| [`batch-with-per-slice-fallback`](../ontology/techniques/batch-with-per-slice-fallback.md) | 일괄 연산 먼저, 실패하면 조각별로 재시도해 불가능 조각만 표시 | correctness-risk, python-overhead | 1 |
| [`early-exit-unconverged`](../ontology/techniques/early-exit-unconverged.md) | 최적화 중엔 운용점 하나라도 미수렴이면 나머지 해석 중단 | wallclock-eval-cost | 1 |
| [`early-stop-partial-sort`](../ontology/techniques/early-stop-partial-sort.md) | 필요한 개수만큼 순위가 매겨지면 정렬 중단(n_stop_if_ranked, n_fronts) | algorithmic-complexity | 1 |
| [`event-aligned-step-clamp`](../ontology/techniques/event-aligned-step-clamp.md) | 다음 이벤트 시각에 스텝 끝을 맞추기 | correctness-risk, iteration-count | 1 |
| [`fixed-iteration-scan-solver`](../ontology/techniques/fixed-iteration-scan-solver.md) | 반복 솔버(Jacobi·다중격자 V-cycle·smoother)를 lax.scan 고정 횟수로, 수렴하면 cond로 건너뜀 | branch-divergence, host-sync | 1 |
| [`host-precompute-stage-inputs`](../ontology/techniques/host-precompute-stage-inputs.md) | RK4 각 단계의 시각·제어 입력을 호스트에서 미리 보간해 배열로 전달(jit 안 데이터 의존 분기 제거) | branch-divergence, recompilation | 1 |
| [`inbounds-after-explicit-check`](../ontology/techniques/inbounds-after-explicit-check.md) | 루프 밖에서 한 번 축 검사 후 @inbounds 전파(전역 bounds-check 끄기 금지) | instruction-throughput | 1 |
| [`island-sleep-skip`](../ontology/techniques/island-sleep-skip.md) | island 분할 솔버 + 잠든 트리 조기 return | algorithmic-complexity | 1 |
| [`launch-coalescing`](../ontology/techniques/launch-coalescing.md) | 독립 빌드 K 개를 한 launch 로 | launch-overhead, tail-latency | 1 |
| [`mask-only-boundary-tiles`](../ontology/techniques/mask-only-boundary-tiles.md) | 인과 마스크를 대각선 블록에만 적용(STAGE 분리) — 비대각 블록은 마스크 없는 빠른 경로 | branch-divergence, instruction-throughput | 1 |
| [`multirate-subsampled-update`](../ontology/techniques/multirate-subsampled-update.md) | 정수 배수 하위 샘플링으로 다중 주기 이산 갱신 | wallclock-eval-cost | 1 |
| [`skip-eval-zero-prior`](../ontology/techniques/skip-eval-zero-prior.md) | 사전확률 0 인 후보는 모델 평가 생략 | wallclock-eval-cost | 1 |
| [`smooth-piecewise-blend`](../ontology/techniques/smooth-piecewise-blend.md) | 구간식 모델(대기층) 경계를 3차 다항식으로 이어 매끄럽게, 마스크로 분기 제거 | branch-divergence, ill-conditioning | 1 |
| [`static-entity-skip`](../ontology/techniques/static-entity-skip.md) | 정적 모델·하위 링크 집합을 유지해 갱신 제외 | wallclock-eval-cost | 1 |
| [`warp-coalesced-requests`](../ontology/techniques/warp-coalesced-requests.md) | 워프 전체가 같은 목적지면 __match_all_sync 로 확인 후 리더 하나가 대표로 요청 발행 | instruction-throughput, latency-bound | 1 |

## launch-sync

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`cuda-graph-capture`](../ontology/techniques/cuda-graph-capture.md) | 학습 스텝의 순전파+역전파만 CUDA 그래프로 캡처, 클리핑·optimizer.step 은 그래프 밖 | host-sync, launch-overhead, python-overhead | 16 |
| [`no-host-sync`](../ontology/techniques/no-host-sync.md) | 최대 64 스텝 묶음 제출, 발산 검사는 묶음 끝에서, 팬 피드백은 장치에서 | host-sync, launch-overhead, pcie-transfer | 4 |
| [`side-streams`](../ontology/techniques/side-streams.md) | 의존 없는 단계(jv 계산 등)를 캡처 중 두 번째 스트림으로 | communication, low-occupancy | 3 |
| [`conditional-graph-nodes`](../ontology/techniques/conditional-graph-nodes.md) | 미수렴 world 수(nsolving)를 장치 배열로 두고 wp.capture_while 로 솔버 반복, sleep 은 capture_if | host-sync, launch-overhead | 2 |
| [`flag-in-data-protocol`](../ontology/techniques/flag-in-data-protocol.md) | 데이터와 깃발을 같은 원자 저장 단위에 넣어 펜스 없이 수신 확인(LL·LL128) | host-sync, latency-bound | 2 |
| [`padded-shape-bucket-cudagraph`](../ontology/techniques/padded-shape-bucket-cudagraph.md) | 배치 크기를 미리 정한 버킷으로 패딩해 버킷별 CUDA Graph 재생(FULL/PIECEWISE) | launch-overhead, python-overhead | 2 |
| [`async-dispatch-no-sync`](../ontology/techniques/async-dispatch-no-sync.md) | 비동기 디스패치로 파이썬 오버헤드 숨기기, 측정은 block_until_ready | host-sync, measurement-error, python-overhead | 1 |
| [`async-output-copy-stream`](../ontology/techniques/async-output-copy-stream.md) | 출력 GPU→CPU 복사를 별도 스트림·고정 메모리 non_blocking 으로, 이벤트로 준비 확인 | host-sync, pcie-transfer | 1 |
| [`device-loop-krylov`](../ontology/techniques/device-loop-krylov.md) | 오른쪽 전처리 GMRES 의 Arnoldi 를 lax.fori_loop, 재시작을 lax.while_loop 로 — 호스트 왕복 없음 | host-sync | 1 |
| [`device-tensor-hyperparams`](../ontology/techniques/device-tensor-hyperparams.md) | lr·step 카운터를 장치 텐서로 두어 스케줄러가 제자리 갱신, 그래프 재생이 최신 값을 읽게 | host-sync, recompilation | 1 |
| [`epoch-flag-double-buffer`](../ontology/techniques/epoch-flag-double-buffer.md) | 호출마다 깃발 값을 1 씩 올리고(세대) 스크래치를 flag%N 으로 번갈아 써 버퍼 초기화·정리 단계 제거 | latency-bound, launch-overhead | 1 |
| [`generated-arg-marshalling`](../ontology/techniques/generated-arg-marshalling.md) | 커널 인자 설정·enqueue 파이썬 코드를 시그니처별로 생성해 영속 캐시(인자당 해석 오버헤드 제거) | launch-overhead, python-overhead | 1 |
| [`graph-capture-device-state`](../ontology/techniques/graph-capture-device-state.md) | 재생 간 바뀌는 값은 장치 메모리에(제어는 assign 으로 제자리 갱신, 카운터는 커널로 증가) | correctness-risk, recompilation | 1 |
| [`group-aggregated-collectives`](../ontology/techniques/group-aggregated-collectives.md) | 여러 집합 통신을 ncclGroupStart/End 로 묶어 한 번에 실행(호출 오버헤드 상각) | latency-bound, launch-overhead | 1 |
| [`hybrid-sleep-spin-timer`](../ontology/techniques/hybrid-sleep-spin-timer.md) | 주기 실행기에서 큰 대기는 sleep, 마지막 1 ms는 yield 스핀으로 정밀 주기 유지 | tail-latency | 1 |
| [`log-interval-host-sync`](../ontology/techniques/log-interval-host-sync.md) | GPU 손실 읽기(.item 동기화)를 N 스텝마다만 | host-sync | 1 |
| [`multi-tensor-apply`](../ontology/techniques/multi-tensor-apply.md) | 여러 텐서 주소·크기를 커널 인자 구조체에 담아(깊이별 최대 110/64/48/36/30개) 하나의 런치로 옵티마이저를 모든 텐서에 적용 | launch-overhead | 1 |
| [`odd-substep-double-buffer-guard`](../ontology/techniques/odd-substep-double-buffer-guard.md) | 이중 버퍼 상태를 홀수 하위스텝으로 캡처하면 매 재생이 낡은 버퍼에서 시작 → 마지막에 assign 또는 짝수 강제 | correctness-risk | 1 |
| [`programmatic-dependent-launch`](../ontology/techniques/programmatic-dependent-launch.md) | PDL(griddepcontrol / cudaGridDependencySynchronize)로 앞 커널 꼬리와 다음 커널 프롤로그를 겹침 | latency-bound, launch-overhead | 1 |
| [`sitl-lockstep`](../ontology/techniques/sitl-lockstep.md) | PX4 SITL 과 lockstep(액추에이터 메시지 올 때까지 물리 대기) | correctness-risk, host-sync | 1 |
| [`whole-sampling-loop-graph`](../ontology/techniques/whole-sampling-loop-graph.md) | 추론 시 모든 역확산 스텝(난수·문맥 임베딩 포함)을 그래프 하나로 캡처 | launch-overhead, python-overhead | 1 |

## jit-compilation

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`jit-whole-step`](../ontology/techniques/jit-whole-step.md) | 함수 전체를 기호 추적해 C++ 계산 그래프로 실행 | host-sync, launch-overhead, python-overhead, recompilation | 7 |
| [`precompile-workload`](../ontology/techniques/precompile-workload.md) | 비강성(Tsit5)·강성(Rodas5P, Robertson) 대표 풀이를 사전 컴파일 | developer-time, recompilation | 5 |
| [`static-args-recompile-guard`](../ontology/techniques/static-args-recompile-guard.md) | 모양·dtype·정적 인자 값으로 그래프 캐시 | recompilation | 3 |
| [`kernel-cache-in-ci`](../ontology/techniques/kernel-cache-in-ci.md) | WARP_CACHE_PATH 를 영속 저장소로, 그라디언트 불필요 커널은 enable_backward=False 로 컴파일 단축 | developer-time, recompilation | 2 |
| [`xla-custom-call-env`](../ontology/techniques/xla-custom-call-env.md) | 환경 send/recv 를 XLA 커스텀 콜로 등록해 jax.jit 루프 안에서 호출 | host-sync, python-overhead | 2 |
| [`adaptive-loop-scan-saveat`](../ontology/techniques/adaptive-loop-scan-saveat.md) | 저장점 축은 scan, 각 구간은 while_loop 거절 루프 + 보간으로 저장점에 정확히 맞춤 | python-overhead, recompilation | 1 |
| [`aot-export-structural-hash-cache`](../ontology/techniques/aot-export-structural-hash-cache.md) | 기호 AST 구조 해시를 키로 jax.export 직렬화 산출물을 디스크 캐시 | developer-time, recompilation | 1 |
| [`cache-key-quantization`](../ontology/techniques/cache-key-quantization.md) | 캐시 키(허용오차)를 10의 거듭제곱으로 내림해 콜드 셋업 방지 | recompilation | 1 |
| [`casadi-jit-helper-functions`](../ontology/techniques/casadi-jit-helper-functions.md) | CasADi 도우미 함수 JIT(-O3, ccache gcc) | python-overhead, recompilation | 1 |
| [`compile-ocp-once-to-function`](../ontology/techniques/compile-ocp-once-to-function.md) | OCP 를 to_function 으로 한 번 함수화해 매 주기 set_value+solve 재구성 비용 제거 | python-overhead | 1 |
| [`compile-step-not-loop`](../ontology/techniques/compile-step-not-loop.md) | 적분 한 스텝만 torch.compile(dynamic=False), 지평선 루프는 파이썬에 두어 커리큘럼에도 재컴파일 없음 | launch-overhead, python-overhead, recompilation | 1 |
| [`compile-time-constant-precompute`](../ontology/techniques/compile-time-constant-precompute.md) | jax.ensure_compile_time_eval로 연산자 상수(고유값·역행렬)를 추적 밖에서 한 번만 계산 | recompilation, wallclock-eval-cost | 1 |
| [`compiled-objective-reactant`](../ontology/techniques/compiled-objective-reactant.md) | 목적함수·도함수를 Reactant(XLA)로 추적 컴파일하고 서명별 thunk 캐시 | launch-overhead, pcie-transfer, python-overhead | 1 |
| [`dependency-slimming-load-time`](../ontology/techniques/dependency-slimming-load-time.md) | 재수출 의존성 정리로 로드 시간 절반 | developer-time, recompilation | 1 |
| [`device-lto-link`](../ontology/techniques/device-lto-link.md) | -dlto + nvJitLink로 장치 코드 전체 링크 타임 최적화 | instruction-throughput, register-pressure | 1 |
| [`fixed-shape-projection`](../ontology/techniques/fixed-shape-projection.md) | 물체가 움직여도 배열 모양이 고정되도록 전 격자에 커널 적용(위상 변화 없는 미분 가능 투영) | recompilation | 1 |
| [`function-barrier-type-stability`](../ontology/techniques/function-barrier-type-stability.md) | Julia 함수 장벽으로 타입 안정성 확보 | python-overhead | 1 |
| [`gpu-pipeline-binary-cache`](../ontology/techniques/gpu-pipeline-binary-cache.md) | Vulkan SPIR-V·드라이버 파이프라인 캐시를 파일로 저장해 콜드 스타트 제거(엄격한 무효화) | recompilation, tail-latency | 1 |
| [`jit-kernel-compile-cache`](../ontology/techniques/jit-kernel-compile-cache.md) | CUDA 커널을 첫 사용 때 형태·dtype 별로 JIT 컴파일하고 디스크 캐시(tvm-ffi) | developer-time, recompilation | 1 |
| [`numba-jit-enumeration`](../ontology/techniques/numba-jit-enumeration.md) | 조합 열거·검증 루프를 numba njit(parallel)로 컴파일하고 사전 워밍업 | python-overhead, recompilation | 1 |
| [`numba-njit-hot-helpers`](../ontology/techniques/numba-njit-hot-helpers.md) | 작은 핫 수식(추력·토크, 회전행렬)만 numba njit 정적 함수로 분리 | python-overhead | 1 |
| [`optional-jit-backend`](../ontology/techniques/optional-jit-backend.md) | numpy/numba/JAX 백엔드 런타임 선택, numba njit(cache=True, parallel=True) 지연 컴파일, JAX 커널은 lru_cache | python-overhead, recompilation | 1 |
| [`persistent-compilation-cache`](../ontology/techniques/persistent-compilation-cache.md) | 디스크 영속 컴파일 캐시(+XLA 퓨전별 오토튠 캐시) | developer-time, recompilation | 1 |
| [`scalar-expression-graph-sx`](../ontology/techniques/scalar-expression-graph-sx.md) | 스칼라 기호(SX) 그래프로 스칼라 위주 연산 가속 | algorithmic-complexity, python-overhead | 1 |
| [`scan-fold-constant-graph`](../ontology/techniques/scan-fold-constant-graph.md) | 루프를 fold 노드 하나로 — 길이와 무관한 고정 크기 그래프 | memory-capacity, recompilation | 1 |
| [`scan-rollout-compile-time`](../ontology/techniques/scan-rollout-compile-time.md) | 파이썬 for 루프 언롤 대신 jax.lax.scan 으로 롤아웃·GAE·에폭·미니배치를 감싸 컴파일 시간 축소 | developer-time, recompilation | 1 |
| [`self-registering-type-dispatch`](../ontology/techniques/self-registering-type-dispatch.md) | defaultdict.__missing__ 로 처음 본 타입만 검사해 처리기를 등록, 이후 같은 타입은 dict 조회 한 번(정적 메서드로 바인딩 비용 제거) | python-overhead | 1 |
| [`skip-backward-codegen`](../ontology/techniques/skip-backward-codegen.md) | 미분 안 쓰는 커널은 enable_backward=False 로 역방향 커널 생성·컴파일 생략 | developer-time, recompilation | 1 |
| [`static-then-dynamic-recompile`](../ontology/techniques/static-then-dynamic-recompile.md) | 처음엔 모든 모양을 정적으로 컴파일, 가드 실패로 흔들린 차원만 동적으로 표시해 한 번 재컴파일 | recompilation | 1 |
| [`torch-compile-fullgraph`](../ontology/techniques/torch-compile-fullgraph.md) | torch.compile(fullgraph=True, dynamic=False)로 그래프 끊김·동적 shape 재컴파일 금지 | python-overhead, recompilation | 1 |
| [`type-erasure-despecialize`](../ontology/techniques/type-erasure-despecialize.md) | 목적함수 타입을 Any 필드 뒤로 숨겨 솔버·AD 캐시 컴파일을 목적함수마다 다시 하지 않음 | recompilation | 1 |

## vectorization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`vmap-batching`](../ontology/techniques/vmap-batching.md) | 하중 케이스(밀도·속도·돌풍 길이·세기) 축을 vmap 으로 묶어 해석 전체를 배치 | iteration-count, low-occupancy, python-overhead, recompilation | 10 |
| [`analytic-gradient-vectorized`](../ontology/techniques/analytic-gradient-vectorized.md) | 불확실성 기울기를 해석식 + einsum 으로 질의점 일괄 계산 | python-overhead | 1 |
| [`batched-cfg-doubling`](../ontology/techniques/batched-cfg-doubling.md) | 분류기 없는 안내(CFG)의 조건·무조건 두 번 평가를 배치 두 배 한 번으로 | launch-overhead | 1 |
| [`batched-element-matrices-einsum`](../ontology/techniques/batched-element-matrices-einsum.md) | 요소별 국소 강성·변환을 루프 대신 (요소, 12, 12) 배치 einsum으로 | python-overhead | 1 |
| [`batched-frequency-linear-solve`](../ontology/techniques/batched-frequency-linear-solve.md) | 주파수 축 전체를 einsum 교차스펙트럼 + 배치 np.linalg.solve 한 번 | python-overhead | 1 |
| [`batched-hyperparameter-population-eval`](../ontology/techniques/batched-hyperparameter-population-eval.md) | 하이퍼파라미터 후보 J개를 쌓아 한 번의 일괄 Cholesky/GLS 로 평가 | python-overhead, wallclock-eval-cost | 1 |
| [`batched-stateless-evaluate`](../ontology/techniques/batched-stateless-evaluate.md) | 인스턴스 상태 변경 없는 배치 평가 경로(fast_evaluate)로 객체 갱신 오버헤드 제거 | python-overhead, wallclock-eval-cost | 1 |
| [`batched-sweep-single-call`](../ontology/techniques/batched-sweep-single-call.md) | 격자 전체 조건을 한 배열로 쌓아 해석 한 번에 평가 | python-overhead | 1 |
| [`conv1d-discounted-return`](../ontology/techniques/conv1d-discounted-return.md) | GAE/TD(λ) 를 궤적 분할·패딩 후 (γλ)^k 필터 conv1d 한 번으로 벡터화 | memory-capacity, python-overhead | 1 |
| [`einsum-vectorized-biot-savart`](../ontology/techniques/einsum-vectorized-biot-savart.md) | einsum·브로드캐스트로 Biot-Savart 영향 행렬 일괄 계산 | python-overhead | 1 |
| [`lane-batched-bitwise-eval`](../ontology/techniques/lane-batched-bitwise-eval.md) | K 레인 배치 평가·배치 접선 스윕 - 레인별 누적 순서를 스칼라와 같게 해 비트 동일 보장, 레인 폭은 테이프 모양으로 비용 모델 선택 | memory-bandwidth, python-overhead | 1 |
| [`pairwise-broadcast-interactions`](../ontology/techniques/pairwise-broadcast-interactions.md) | 다중 에이전트 상호 판정(거리·각도·명중)을 [n,n] 브로드캐스트 한 번으로 | algorithmic-complexity, python-overhead | 1 |
| [`prefix-scan-vectorization`](../ontology/techniques/prefix-scan-vectorization.md) | 순차 재귀를 누적 XOR(scan) 한 번으로 벡터화 | python-overhead | 1 |
| [`simd-stage-pairing`](../ontology/techniques/simd-stage-pairing.md) | 서로 독립인 RK 단계 두 개를 SIMD 벡터 하나로 묶어 RHS 동시 평가 | algorithmic-complexity | 1 |
| [`stack-postfix-program-execution`](../ontology/techniques/stack-postfix-program-execution.md) | 전위 토큰을 역순 스택으로 실행해 데이터 전체에 벡터화 평가 | python-overhead | 1 |
| [`time-vectorized-trajectory`](../ontology/techniques/time-vectorized-trajectory.md) | 시간축 전 노드를 한 벡터로 동시 계산(시간 루프 대신 num_nodes 배열 + 적분 행렬) | algorithmic-complexity, python-overhead | 1 |
| [`vectorized-acquisition-local-search`](../ontology/techniques/vectorized-acquisition-local-search.md) | 여러 국소 탐색의 이웃을 모아 획득함수를 한 번에 배치 평가 | python-overhead | 1 |
| [`vectorized-population-eval`](../ontology/techniques/vectorized-population-eval.md) | 개체군 전체를 한 번에 평가(벡터화 Problem), 원소별은 starmap/joblib/GPU 러너로 | python-overhead, wallclock-eval-cost | 1 |
| [`vectorized-segment-id`](../ontology/techniques/vectorized-segment-id.md) | diff→ne(0)→cum_sum 식 하나로 구간(이벤트) 번호 부여 | python-overhead | 1 |

## cpu-parallel

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`seeded-independent-run-pool`](../ontology/techniques/seeded-independent-run-pool.md) | 시드 고정 독립 실행을 스레드 풀로 | wallclock-eval-cost | 2 |
| [`async-distributed-evaluation`](../ontology/techniques/async-distributed-evaluation.md) | 평가 분산 백엔드(multiprocessing/joblib/dask/ray), 비동기형은 끝나는 대로 처리 | load-imbalance, wallclock-eval-cost | 1 |
| [`async-parallel-trial-workers`](../ontology/techniques/async-parallel-trial-workers.md) | dask 워커에 시행을 비동기 제출, 첫 완료 시 다음 제안 | load-imbalance, wallclock-eval-cost | 1 |
| [`barrier-parallel-postupdate`](../ontology/techniques/barrier-parallel-postupdate.md) | PostUpdate 시스템별 상주 스레드 + 시작/종료 배리어 | launch-overhead | 1 |
| [`batch-fitness-evaluator`](../ontology/techniques/batch-fitness-evaluator.md) | 알고리즘과 분리된 배치 적합도 평가기(bfe) — 결정벡터 묶음을 한 번에 프로세스 풀로 | python-overhead, wallclock-eval-cost | 1 |
| [`block-thread-split`](../ontology/techniques/block-thread-split.md) | 패널을 블록으로 나눠 블록당 std::thread, join 후 부분합 | wallclock-eval-cost | 1 |
| [`colored-partition-parallel-assembly`](../ontology/techniques/colored-partition-parallel-assembly.md) | 격자 파티션을 색칠해 같은 색 파티션끼리만 Threads.@threads 로 동시 조립(쓰기 경쟁 없음) | correctness-risk, wallclock-eval-cost | 1 |
| [`cooperative-time-slicing`](../ontology/techniques/cooperative-time-slicing.md) | 핫루프에서 10 ms 마다 이벤트 루프에 양보 | tail-latency | 1 |
| [`dynamic-schedule-parallel-eval`](../ontology/techniques/dynamic-schedule-parallel-eval.md) | 평가 시간이 들쭉날쭉한 개체 평가를 OpenMP SCHEDULE(DYNAMIC)으로 | load-imbalance | 1 |
| [`dynamic-work-queue-threads`](../ontology/techniques/dynamic-work-queue-threads.md) | 뮤텍스 보호 카운터로 요소를 하나씩 꺼내는 동적 스레드 스케줄링, 요소 버퍼는 스레드별 사전 할당 | load-imbalance | 1 |
| [`hot-loop-batch-class`](../ontology/techniques/hot-loop-batch-class.md) | 항목 배열을 한 번 Rust 로 넘겨 보관하는 FnBatch 클래스 생성, run/rank 가 rayon par_iter 로 모든 코어에서 실행 | launch-overhead, python-overhead | 1 |
| [`lockfree-action-state-queues`](../ontology/techniques/lockfree-action-state-queues.md) | 원자 포인터 링 버퍼 + 경량 세마포어 행동 큐, 슬롯 원자 오프셋 상태 버퍼 | host-sync, python-overhead | 1 |
| [`low-overhead-thread-pool`](../ontology/techniques/low-overhead-thread-pool.md) | 태스크 스케줄러를 우회하는 경량 스레드(Polyester @batch) + 1스레드면 직렬 | launch-overhead | 1 |
| [`mpi-multistart-best-of`](../ontology/techniques/mpi-multistart-best-of.md) | MPI 랭크별 무작위 초기 표본 다중 시작 후 최선 수집 | wallclock-eval-cost | 1 |
| [`mpi-round-robin-population-eval`](../ontology/techniques/mpi-round-robin-population-eval.md) | 개체 i 를 rank = i % size 에 배정해 평가, gather/bcast 로 세대 동기화 | load-imbalance, wallclock-eval-cost | 1 |
| [`mpi-scatter-model-eval`](../ontology/techniques/mpi-scatter-model-eval.md) | 모델 평가만 MPI scatter/allgather | wallclock-eval-cost | 1 |
| [`mpmd-multi-sim-vecenv`](../ontology/techniques/mpmd-multi-sim-vecenv.md) | MPMD 동시 실행으로 외부 솔버 M개를 정책 하나에 연결(step_async/step_wait) | sample-efficiency, wallclock-eval-cost | 1 |
| [`multi-instance-isolated-sims`](../ontology/techniques/multi-instance-isolated-sims.md) | INSTANCE 번호로 도커 네트워크·서브넷·컨테이너 이름을 분리해 병렬 시뮬 | wallclock-eval-cost | 1 |
| [`native-kernel-ctypes-offload`](../ontology/techniques/native-kernel-ctypes-offload.md) | 핫 루프(UVLM·보 솔버)는 C++/Fortran 공유 라이브러리, 파이썬은 ctypes 로 조립만 | python-overhead | 1 |
| [`numa-first-touch`](../ontology/techniques/numa-first-touch.md) | CPU 다중 스레드에서 배열을 쓸 스레드가 먼저 초기화(first-touch) | memory-bandwidth | 1 |
| [`numa-interleave-bandwidth`](../ontology/techniques/numa-interleave-bandwidth.md) | 상주 가중치를 NUMA 노드에 인터리브해 메모리 컨트롤러 둘 다 사용 | memory-bandwidth | 1 |
| [`offthread-native-call`](../ontology/techniques/offthread-native-call.md) | 긴 네이티브 시뮬 호출을 libuv 작업 스레드로(이벤트 루프 비차단) | tail-latency | 1 |
| [`openmp-dynamic-schedule`](../ontology/techniques/openmp-dynamic-schedule.md) | 루프마다 상호작용 목록 길이가 달라 OpenMP schedule(dynamic) + 스레드별 임시 목록 | load-imbalance | 1 |
| [`parallel-input-sets-bit-identical`](../ontology/techniques/parallel-input-sets-bit-identical.md) | 입력 파라미터 집합 여러 개를 rayon 풀로 병렬 풀이, 직렬 루프와 비트 동일 | wallclock-eval-cost | 1 |
| [`parallel-mode-availability-check`](../ontology/techniques/parallel-mode-availability-check.md) | 다중 프로세스 실행 가능·유리 여부를 환경으로 자동 판정, 기본은 비활성 | communication, serialization | 1 |
| [`parallel-population-evaluation`](../ontology/techniques/parallel-population-evaluation.md) | ask-tell 로 한 세대 후보를 프로세스 풀에서 동시 평가 | wallclock-eval-cost | 1 |
| [`parallel-tree-predict`](../ontology/techniques/parallel-tree-predict.md) | 랜덤 포레스트 트리별 예측을 스레드 병렬(sharedmem)로 | python-overhead | 1 |
| [`per-node-parallel-derivatives`](../ontology/techniques/per-node-parallel-derivatives.md) | 지평선 노드별 동역학·비용·미분 계산을 스레드 병렬(parallelFor), 비용 합은 omp simd reduction | wallclock-eval-cost | 1 |
| [`per-thread-duplicate-accumulator`](../ontology/techniques/per-thread-duplicate-accumulator.md) | 스레드별 du 복제본에 누적 후 합산(원자 연산 없는 scatter) | correctness-risk, load-imbalance | 1 |
| [`per-thread-model-data-pool`](../ontology/techniques/per-thread-model-data-pool.md) | 스레드마다 Model/Data 사본을 둔 풀 + OpenMP static 배치 분배 | load-imbalance | 1 |
| [`periodic-lock-yield`](../ontology/techniques/periodic-lock-yield.md) | 긴 탐색 중 2 s 마다 전역 락을 내려 RPC 처리 | tail-latency | 1 |
| [`pluggable-parallel-eval-backend`](../ontology/techniques/pluggable-parallel-eval-backend.md) | 함수 평가 병렬 백엔드(joblib·futures·mpire)를 프로토콜로 교체 | wallclock-eval-cost | 1 |
| [`problem-size-resource-request`](../ontology/techniques/problem-size-resource-request.md) | 현재 메시 정점 수 / 코어당 정점 수로 계산 노드 수를 자동 요청 | load-imbalance, wallclock-eval-cost | 1 |
| [`process-pool-episode-parallel`](../ontology/techniques/process-pool-episode-parallel.md) | 독립 시뮬레이션을 multiprocessing.Pool 로 코어마다 분산(+ torch 스레드 1개) | python-overhead | 1 |
| [`shard-data-generation`](../ontology/techniques/shard-data-generation.md) | 비행 데이터 생성을 --shard i --n-shards N 으로 배열 작업 분할 | wallclock-eval-cost | 1 |
| [`single-writer-snapshot-threads`](../ontology/techniques/single-writer-snapshot-threads.md) | 데이터마다 소유 스레드 1개, 다른 스레드는 불변 스냅샷만 읽고 명령은 큐로 | host-sync | 1 |
| [`spawn-only-process-pool`](../ontology/techniques/spawn-only-process-pool.md) | 플랫폼 무관하게 spawn 시작 방식 강제 + 풀 생성 중 SIGINT 무시 + 전역 공유 풀 | correctness-risk | 1 |
| [`static-rank-partition`](../ontology/techniques/static-rank-partition.md) | rank 별 균등 분할 인덱스(load_balance_inds) | load-imbalance | 1 |
| [`subprocess-eval-pool-timeout`](../ontology/techniques/subprocess-eval-pool-timeout.md) | 평가를 독립 프로세스로 동시 N개 실행, 머신파일 코어 분배, 시간 초과 시 kill하고 폴더 보존 | load-imbalance, tail-latency | 1 |
| [`task-graph-executor`](../ontology/techniques/task-graph-executor.md) | Taskflow 작업 그래프(for_each_index·조건 노드)로 CPU 병렬·GPU 커널 순서화 | launch-overhead, load-imbalance | 1 |
| [`task-parallel-offline-stage`](../ontology/techniques/task-parallel-offline-stage.md) | PyCOMPSs @task 로 축소·보간 오프라인 단계를 작업 병렬 | wallclock-eval-cost | 1 |
| [`thread-affinity-numa-pinning`](../ontology/techniques/thread-affinity-numa-pinning.md) | 워커 스레드 코어 고정 + NUMA 노드별 프로세스 분할 | cache-miss, memory-bandwidth | 1 |
| [`thread-count-invariant-parallelism`](../ontology/techniques/thread-count-invariant-parallelism.md) | 연산 순서를 고정해 스레드 수와 무관하게 비트 동일한 병렬 분해 | correctness-risk, numerical-drift | 1 |
| [`thread-count-sweep-for-packing`](../ontology/techniques/thread-count-sweep-for-packing.md) | 작은 모델은 스레드 1–32 스윕으로 스텝 시간을 재 노드당 여러 런을 채우는 CPU 수 결정 | load-imbalance, wallclock-eval-cost | 1 |
| [`thread-safety-level-declaration`](../ontology/techniques/thread-safety-level-declaration.md) | 문제·알고리즘이 스레드 안전 수준을 선언, 파이썬 객체는 none → 스레드 섬 대신 프로세스 섬 자동 선택 | correctness-risk, python-overhead | 1 |
| [`worker-pool-scatter`](../ontology/techniques/worker-pool-scatter.md) | 워커 풀에 모델 push·훈련집합 scatter 후 병렬 평가 | communication, wallclock-eval-cost | 1 |

## multi-device

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`halo-exchange-overlap`](../ontology/techniques/halo-exchange-overlap.md) | 첫 인덱스 슬랩 분할 + shard_map 안 lax.ppermute 로 2행 헤일로 교환 | communication, memory-capacity | 2 |
| [`custom-allreduce-p2p`](../ontology/techniques/custom-allreduce-p2p.md) | NVLink P2P IPC 버퍼로 작은 메시지는 1단(one-shot), 큰 메시지는 2단(reduce-scatter+all-gather) all-reduce | communication, launch-overhead | 1 |
| [`device-auto-fallback`](../ontology/techniques/device-auto-fallback.md) | CUDA 모듈 하나로 GPU 있으면 GPU, 없거나 구형이면 OpenMP CPU | developer-time | 1 |
| [`lamport-flag-free-allreduce`](../ontology/techniques/lamport-flag-free-allreduce.md) | 수신 버퍼를 -0.0 으로 채워 두고 값이 -0 이 아니게 될 때까지 데이터 자체를 폴링 — 별도 플래그·배리어 없는 one-shot all-reduce, 3중 버퍼 순환 청소 | communication, latency-bound | 1 |
| [`lpt-greedy-block-assignment`](../ontology/techniques/lpt-greedy-block-assignment.md) | 블록을 비용 내림차순 정렬 후 힙으로 가장 덜 찬 랭크에 배정(LPT), 비용은 64B 정렬 메모리 또는 차원 다항식 | load-imbalance, straggler | 1 |
| [`multipath-packet-spraying`](../ontology/techniques/multipath-packet-spraying.md) | 한 흐름을 여러 QP(경로)로 쪼개 흩뿌려 단일 경로 혼잡을 피함 | network-bandwidth, straggler, tail-latency | 1 |
| [`running-stats-delta-merge`](../ontology/techniques/running-stats-delta-merge.md) | 관측 정규화 통계를 랭크 간 '지난 병합 이후 모멘트 델타' 만 all_reduce 로 합산(FP64 버퍼) | communication, numerical-drift | 1 |
| [`shared-memory-offset-array`](../ontology/techniques/shared-memory-offset-array.md) | 노드 내 공유메모리 오프셋 배열 | communication, memory-capacity | 1 |
| [`topology-aware-channel-search`](../ontology/techniques/topology-aware-channel-search.md) | PCIe·NVLink·NIC 토폴로지 그래프를 탐색해 링·트리 경로와 채널 수를 정함 | communication, network-bandwidth | 1 |
| [`weighted-prefix-partition`](../ontology/techniques/weighted-prefix-partition.md) | 요소 가중치 누적합(Exscan)으로 균등 부하 분할 | load-imbalance | 1 |
| [`world-axis-sharding`](../ontology/techniques/world-axis-sharding.md) | 케이스 입력 배열을 1차원 디바이스 메시에 NamedSharding 으로 분배 | low-occupancy | 1 |

## training-loop

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`gpu-resident-rollout`](../ontology/techniques/gpu-resident-rollout.md) | 텐서 관측이면 numpy 변환 없이 ppo_device 로 바로, 행동도 텐서로 env 에 전달 | dataloader-stall, host-sync, pcie-transfer, python-overhead | 3 |
| [`ic-pool-masked-reset`](../ontology/techniques/ic-pool-masked-reset.md) | 초기 qpos/qvel 스냅샷 복원으로 리셋(재로딩 없음) | python-overhead, wallclock-eval-cost | 2 |
| [`auto-reset-in-worker`](../ontology/techniques/auto-reset-in-worker.md) | 종료된 환경은 다음 send 때 워커 안에서 자동 리셋 | host-sync, python-overhead | 1 |
| [`batch-seqlen-schedule`](../ontology/techniques/batch-seqlen-schedule.md) | 배치 크기·최대 시퀀스 길이·어텐션 창을 학습 진행에 따라 키우는 스케줄 | sample-efficiency | 1 |
| [`causal-time-weighting`](../ontology/techniques/causal-time-weighting.md) | 앞선 시간 구간 누적 잔차로 뒷구간 가중 exp(-ε ΣL_j) (인과 학습) | iteration-count, sample-efficiency | 1 |
| [`chunked-cosim-steps`](../ontology/techniques/chunked-cosim-steps.md) | 외부 시뮬과의 왕복을 K 스텝 묶음으로 줄여 IPC 비용 분할 상환 | host-sync, serialization | 1 |
| [`counter-based-rng`](../ontology/techniques/counter-based-rng.md) | 카운터 기반 Philox/Threefry 난수(키+카운터, 상태 저장 없음) | correctness-risk, memory-bandwidth | 1 |
| [`decimated-rendering`](../ontology/techniques/decimated-rendering.md) | 렌더링은 물리보다 낮은 주기로만 | pcie-transfer, wallclock-eval-cost | 1 |
| [`frameskip-substeps`](../ontology/techniques/frameskip-substeps.md) | 에이전트 한 스텝 = 물리 mj_step N 회 후 mj_forward 1회(센서용), N 은 이항분포 표본(기본 결정적 10) | python-overhead, wallclock-eval-cost | 1 |
| [`fused-obs-reward-reset`](../ontology/techniques/fused-obs-reward-reset.md) | Isaac Gym 과제는 보상·비용·리셋을 torch.jit.script 함수와 torch.where 로 전 환경 일괄 계산 | branch-divergence, python-overhead | 1 |
| [`generation-reuse-steps-per-generation`](../ontology/techniques/generation-reuse-steps-per-generation.md) | 생성 배치를 steps_per_generation×num_iterations 번 재사용(생성 빈도 낮추기) | sample-efficiency, wallclock-eval-cost | 1 |
| [`gradient-norm-loss-balancing`](../ontology/techniques/gradient-norm-loss-balancing.md) | 조건별 손실의 파라미터 기울기 노름 비율로 손실 가중을 지수 이동 평균 갱신(NTK식) | ill-conditioning, sample-efficiency | 1 |
| [`jittered-collocation-sampling`](../ontology/techniques/jittered-collocation-sampling.md) | 매 에폭 등간격·체비쇼프 점에 정규 잡음(기본 간격/4)을 더해 재표본 | sample-efficiency | 1 |
| [`loss-spike-skip-update`](../ontology/techniques/loss-spike-skip-update.md) | 손실·기울기 노름의 z-score 이상치면 해당 스텝 갱신을 건너뜀 | numerical-drift | 1 |
| [`manual-gc-between-epochs`](../ontology/techniques/manual-gc-between-epochs.md) | CUDA 그래프 학습 중 gc.disable, 에폭 사이에만 gc.collect | python-overhead, tail-latency | 1 |
| [`multirate-integer-decimation`](../ontology/techniques/multirate-integer-decimation.md) | 물리 주기를 제어·카메라 주기의 정수배로 강제하고 나머지 스텝은 건너뜀 | python-overhead, wallclock-eval-cost | 1 |
| [`paused-lockstep-multistep`](../ontology/techniques/paused-lockstep-multistep.md) | 시뮬을 일시정지 상태로 두고 RL 스텝마다 WorldControl multi_step N 물리스텝 진행 | correctness-risk, tail-latency | 1 |
| [`per-observable-update-interval`](../ontology/techniques/per-observable-update-interval.md) | 관측별 update_interval·delay·buffer_size 로 하위 스텝 중 필요한 시점에만 관측 계산 | wallclock-eval-cost | 1 |
| [`policy-lag-mask`](../ontology/techniques/policy-lag-mask.md) | 오래된 정책 버전 샘플은 valids 마스크로 손실에서 제외 + V-trace 보정 | correctness-risk, sample-efficiency | 1 |
| [`recoverable-hot-reload-loop`](../ontology/techniques/recoverable-hot-reload-loop.md) | 오류를 삼키고 프레임을 건너뛰는 실시간 수정 루프 | developer-time | 1 |
| [`relative-loss-balancing`](../ontology/techniques/relative-loss-balancing.md) | 다항 손실 가중 자동화(ReLoBRaLo·SoftAdapt·LR annealing·증강 라그랑주·PCGrad) | ill-conditioning, iteration-count | 1 |
| [`reset-from-buffer`](../ontology/techniques/reset-from-buffer.md) | 대리 환경 리셋 초기상태를 실제 데이터 버퍼에서 무작위 추출 | sample-efficiency | 1 |
| [`residual-adaptive-collocation`](../ontology/techniques/residual-adaptive-collocation.md) | 잔차 제곱 비례 확률 + 균등 혼합으로 배치점 재표집(RAR) | iteration-count, sample-efficiency | 1 |
| [`residual-adaptive-resampling`](../ontology/techniques/residual-adaptive-resampling.md) | 잔차 큰 점은 남기고 나머지는 새로 뽑는 R3 콜로케이션 재표본(개수 고정) | sample-efficiency | 1 |
| [`reuse-linesearch-evaluation`](../ontology/techniques/reuse-linesearch-evaluation.md) | 라인서치 마지막 평가의 (값, 기울기)를 다음 반복 상태로 그대로 사용 | wallclock-eval-cost | 1 |
| [`rollout-length-curriculum`](../ontology/techniques/rollout-length-curriculum.md) | 학습 롤아웃 길이 T 를 선형으로 늘리는 커리큘럼(T → T-max, curriculum-frac 지점에 도달) | numerical-drift, sample-efficiency | 1 |
| [`rtf-zero-unthrottled`](../ontology/techniques/rtf-zero-unthrottled.md) | 실시간 배수 0 이면 스텝 간 대기 없이 최대 속도 | wallclock-eval-cost | 1 |
| [`sensor-rate-decimation`](../ontology/techniques/sensor-rate-decimation.md) | 센서별 갱신 주기 데코레이터(누적 dt 가 주기 넘을 때만 계산) | wallclock-eval-cost | 1 |
| [`skip-already-evaluated`](../ontology/techniques/skip-already-evaluated.md) | 이미 평가된 개체는 다시 평가하지 않음 | wallclock-eval-cost | 1 |
| [`skip-recompile-when-unchanged`](../ontology/techniques/skip-recompile-when-unchanged.md) | 모델이 안 바뀌면 에피소드마다 MJCF 재컴파일을 건너뜀(recompile_mjcf_every_episode=False) | wallclock-eval-cost | 1 |
| [`skip-trivial-hooks`](../ontology/techniques/skip-trivial-hooks.md) | 엔티티 훅 중 본문이 비어 있는 함수(바이트코드 비교)는 등록에서 빼 호출 오버헤드 제거 | python-overhead | 1 |
| [`snapshot-reset`](../ontology/techniques/snapshot-reset.md) | 초기 ECM 복사본으로 리셋(ResetTo) | wallclock-eval-cost | 1 |
| [`steppable-clock-lockstep`](../ontology/techniques/steppable-clock-lockstep.md) | 실시간 클록과 외부 스텝 클록(ContinueForNBaseSteps·ContinueUntilSimTime)을 분리해 학습 측이 시간을 소유 | host-sync, wallclock-eval-cost | 1 |
| [`subepisode-reference-precompute`](../ontology/techniques/subepisode-reference-precompute.md) | 기준 신호를 하위 에피소드 길이만큼 한꺼번에 생성해 두고 스텝마다 인덱스로 읽음 | python-overhead | 1 |
| [`train-inference-mismatch-is-correction`](../ontology/techniques/train-inference-mismatch-is-correction.md) | 롤아웃 엔진과 학습 엔진의 로그확률 차이를 절단·마스크 중요도 비율로 보정(TIS/MIS) | correctness-risk, numerical-drift | 1 |
| [`unchecked-fast-path-ops`](../ontology/techniques/unchecked-fast-path-ops.md) | 검사 있는 공개 API와 검사 없는 fast_* 핫패스 함수를 분리 | python-overhead | 1 |
| [`vectorized-goal-reward-relabel`](../ontology/techniques/vectorized-goal-reward-relabel.md) | 보상 함수를 (달성 목표, 원하는 목표) 순수 함수로 외부화 — 배치 재라벨링 | python-overhead, sample-efficiency | 1 |

## data-pipeline

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`async-prefetch-overlap`](../ontology/techniques/async-prefetch-overlap.md) | 리플레이 버퍼 다음 배치를 스레드 풀로 미리 샘플(+pin_memory) | dataloader-stall, host-sync, pcie-transfer | 2 |
| [`persistent-disk-result-cache`](../ontology/techniques/persistent-disk-result-cache.md) | 입력 설정 해시 키로 비싼 중간 결과를 디스크(pickle)에 캐시, 버전 문자열로 무효화 | developer-time, wallclock-eval-cost | 2 |
| [`step-checkpoint-restart`](../ontology/techniques/step-checkpoint-restart.md) | 단계별 HDF5 체크포인트와 재시작 | developer-time | 2 |
| [`async-checkpoint-writer`](../ontology/techniques/async-checkpoint-writer.md) | 최고 모델 체크포인트를 크기 1 큐 데몬 스레드로 비동기 저장 | host-sync, serialization | 1 |
| [`async-retry-exponential-backoff`](../ontology/techniques/async-retry-exponential-backoff.md) | 재시도 가능한 오류만 지수 백오프로 재시도 | tail-latency | 1 |
| [`background-lz4-stream-compression`](../ontology/techniques/background-lz4-stream-compression.md) | 수집 스레드가 고정 프레임 단위로 LZ4 스트림 압축해 전송(호출 스레드와 분리) | network-bandwidth, serialization | 1 |
| [`batched-paged-ingestion`](../ontology/techniques/batched-paged-ingestion.md) | 페이지 토큰 단위 배치 수집 + 배치 내 중복 제거 후 일괄 쓰기 | serialization | 1 |
| [`bfd-sequence-packing`](../ontology/techniques/bfd-sequence-packing.md) | Best-Fit Decreasing 빈 패킹으로 여러 시퀀스를 한 행에(넘치면 분할) | activation-memory, compute-bound | 1 |
| [`binary-format-io`](../ontology/techniques/binary-format-io.md) | 필드를 이진(tobytes)으로 쓰기, 압축 선택 | serialization | 1 |
| [`changed-only-sync`](../ontology/techniques/changed-only-sync.md) | 물리 엔진이 보고한 변경 링크만 ECM 에 반영(없으면 전수 비교) | algorithmic-complexity, memory-bandwidth | 1 |
| [`checkpoint-restart-optimizer`](../ontology/techniques/checkpoint-restart-optimizer.md) | 매 배치 평가 결과 pickle 저장 → 이전 결과로 재시작 | wallclock-eval-cost | 1 |
| [`content-hash-build-cache`](../ontology/techniques/content-hash-build-cache.md) | 입력 콘텐츠 해시(+타입·속성)로 빌드 키를 만들어 산출물이 완전하면 재빌드 생략 | wallclock-eval-cost | 1 |
| [`convert-once-columnar-cache`](../ontology/techniques/convert-once-columnar-cache.md) | 원본(CSV·엑셀 등)을 한 번 Parquet 로 변환, 있으면 건너뜀, 압축은 lz4(속도)/zstd(크기) 선택 | serialization | 1 |
| [`evaluation-memoization-cache`](../ontology/techniques/evaluation-memoization-cache.md) | 탐색 위치(정수 인덱스 튜플) 키로 목적값을 캐시해 재평가 생략 | wallclock-eval-cost | 1 |
| [`expiring-token-cache`](../ontology/techniques/expiring-token-cache.md) | 만료 시각 기반 토큰 캐시(필요 시간 여유 포함) | wallclock-eval-cost | 1 |
| [`failed-run-artifact-cleanup`](../ontology/techniques/failed-run-artifact-cleanup.md) | 실패한 실행의 큰 필드 파일은 지우고 로그·수렴 기록만 보존 | memory-capacity | 1 |
| [`fingerprint-metrics-cache`](../ontology/techniques/fingerprint-metrics-cache.md) | 설정·경로를 정규화한 SHA-256 지문으로 벤치 지표 디스크 캐시·무효화 | wallclock-eval-cost | 1 |
| [`freshest-state-first`](../ontology/techniques/freshest-state-first.md) | 링크가 밀리면 상태 메시지는 최신 사본만 먼저 보내고 오래된 것은 버림(+mavlinkX 압축, RADIO_STATUS 흐름제어) | network-bandwidth, tail-latency | 1 |
| [`full-batch-no-dataloader`](../ontology/techniques/full-batch-no-dataloader.md) | 미니배치 없을 때 데이터 전체를 한 배치로 미리 만들어 매 에폭 재사용(분산 시 랭크별 분할) | dataloader-stall, python-overhead | 1 |
| [`hash-delta-sync`](../ontology/techniques/hash-delta-sync.md) | 경로+해시 목록 비교로 추가·삭제·이동만 담은 델타 계산 | communication, serialization | 1 |
| [`input-hash-result-cache`](../ontology/techniques/input-hash-result-cache.md) | 입력 dict 체크섬을 파일명으로 결과를 pickle 캐시 | wallclock-eval-cost | 1 |
| [`lazy-columnar-query`](../ontology/techniques/lazy-columnar-query.md) | LazyFrame 로 필터·열 선택을 계획으로 쌓고 요청 시 한 번 collect | memory-capacity, python-overhead | 1 |
| [`length-bucketed-batching`](../ontology/techniques/length-bucketed-batching.md) | 배치의 몇 배 크기 버킷 안에서만 길이 정렬해 패딩 줄이기 | compute-bound, dataloader-stall | 1 |
| [`memoize-static-data-load`](../ontology/techniques/memoize-static-data-load.md) | 정적 패키지 데이터 파싱을 메모이즈 | serialization | 1 |
| [`multi-disk-mirror-read`](../ontology/techniques/multi-disk-mirror-read.md) | 두 번째 NVMe 사본에서 병렬 읽기 | memory-bandwidth | 1 |
| [`native-segment-tree-per`](../ontology/techniques/native-segment-tree-per.md) | 우선순위 리플레이 합/최소 세그먼트 트리를 C++(및 CUDA) 확장으로 | algorithmic-complexity, python-overhead | 1 |
| [`numpy-inference-no-framework`](../ontology/techniques/numpy-inference-no-framework.md) | 학습은 PyTorch, 추론은 npz 가중치 + 순수 NumPy(의존성 제거) | developer-time, python-overhead | 1 |
| [`offline-artifact-disk-cache`](../ontology/techniques/offline-artifact-disk-cache.md) | 대리모델 학습 데이터를 pickle 로 디스크 캐시 | wallclock-eval-cost | 1 |
| [`output-variable-subset`](../ontology/techniques/output-variable-subset.md) | 필요한 출력 변수만 솔버 안에서 계산·저장, 긴 실험은 구간 처음·끝만 저장(store_first_last) | memory-bandwidth, memory-capacity | 1 |
| [`persistent-shared-eval-store`](../ontology/techniques/persistent-shared-eval-store.md) | SQLite(WAL) 영속 캐시로 프로세스 간 공유·재시작 이어하기, Manager DictProxy 공유 | communication, wallclock-eval-cost | 1 |
| [`pinned-host-staging`](../ontology/techniques/pinned-host-staging.md) | CPU 환경 관측·행동·보상 버퍼를 cudaHostAlloc 고정 메모리로 두고 비동기 복사 | host-sync, pcie-transfer | 1 |
| [`pinned-ring-async-h2d`](../ontology/techniques/pinned-ring-async-h2d.md) | 페이지 고정 호스트 슬롯 16개 링 + 슬롯별 이벤트로 배치 H2D를 진짜 비동기 DMA로 | dataloader-stall, host-sync, pcie-transfer | 1 |
| [`preallocated-decimated-logging`](../ontology/techniques/preallocated-decimated-logging.md) | 시뮬레이션 전 로그 버퍼 사전 할당 및 간격 축소 기록 | memory-bandwidth, memory-capacity | 1 |
| [`regex-validated-bulk-numeric-parse`](../ontology/techniques/regex-validated-bulk-numeric-parse.md) | 정규식으로 숫자 블록만 검증한 뒤 np.fromstring/np.frombuffer 로 일괄 변환 | python-overhead, serialization | 1 |
| [`rendezvous-zero-copy`](../ontology/techniques/rendezvous-zero-copy.md) | eager 임계값 위로는 RTS/RTR 핸드셰이크 후 원격 GET/PUT 제로카피, 같은 주소 공간이면 직접 포인터 복사 | memory-bandwidth, memory-roundtrip | 1 |
| [`restart-from-population-folder`](../ontology/techniques/restart-from-population-folder.md) | 평가마다 폴더·CSV 기록, 재시작 파일에서 최적 개체로 재개 | wallclock-eval-cost | 1 |
| [`shared-memory-index-passing`](../ontology/techniques/shared-memory-index-passing.md) | 궤적 텐서를 공유 메모리에 미리 할당하고 프로세스 간에는 버퍼 인덱스(slice)만 전달 | memory-roundtrip, serialization | 1 |
| [`shared-weights-version-poll`](../ontology/techniques/shared-weights-version-poll.md) | 공유 메모리 정책 버전 번호만 폴링해 바뀔 때만 가중치 복사 | host-sync, pcie-transfer | 1 |
| [`streaming-trace-parse`](../ontology/techniques/streaming-trace-parse.md) | 대형 JSON 트레이스를 C 백엔드 스트리밍 파서(ijson yajl2_c)와 랭크별 다중 프로세스로 읽기 | memory-capacity, serialization | 1 |
| [`transition-chunk-transfer`](../ontology/techniques/transition-chunk-transfer.md) | 워커가 전이를 64개씩 묶어 한 메시지로 전송(드라이버 per-transition 작업 제거) | python-overhead, serialization | 1 |
| [`versioned-shared-job-cache`](../ontology/techniques/versioned-shared-job-cache.md) | 동일 요청 작업 공유 + 입력 메타데이터로 버전 매긴 제한 LRU 캐시 + 동시 실행 상한 | wallclock-eval-cost | 1 |
| [`versioned-table-cache`](../ontology/techniques/versioned-table-cache.md) | 생성한 표를 msgpack+zlib로 디스크 캐시, 해상도 바뀌면 자동 재생성 | wallclock-eval-cost | 1 |
| [`zero-copy-framework-interop`](../ontology/techniques/zero-copy-framework-interop.md) | DLPack 으로 Warp↔JAX↔Torch 를 호스트 경유 없이 연결 | memory-roundtrip, pcie-transfer | 1 |
| [`zmq-ipc-req-rep-bridge`](../ontology/techniques/zmq-ipc-req-rep-bridge.md) | 컨테이너-파이썬 간 ZMQ REQ/REP 를 IPC 소켓으로, 지연 응답 상관 처리 | communication, serialization | 1 |

## codegen

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`codegen-from-model`](../ontology/techniques/codegen-from-model.md) | 운동방정식(쿼터니언 기구학) 기호 유도 → CSE 생성 코드 | algorithmic-complexity, correctness-risk, developer-time, instruction-throughput, memory-capacity, python-overhead, wallclock-eval-cost | 12 |
| [`nvrtc-runtime-cache`](../ontology/techniques/nvrtc-runtime-cache.md) | 통신 커널을 런타임 JIT(DeepJIT) 컴파일 + 디스크 캐시, 스필·로컬메모리 있는 커널 거부 옵션 | developer-time, recompilation, register-pressure | 6 |
| [`template-dsl-backends`](../ontology/techniques/template-dsl-backends.md) | 템플릿 DSL 한 소스에서 백엔드별 커널 생성 | algorithmic-complexity, developer-time, register-pressure | 4 |
| [`model-codegen-compiled-solver`](../ontology/techniques/model-codegen-compiled-solver.md) | acados 생성 C 솔버로 MPC 실행 | python-overhead, wallclock-eval-cost | 3 |
| [`ad-tape-codegen-compiled-lib`](../ontology/techniques/ad-tape-codegen-compiled-lib.md) | CppAD 테이프를 C 소스로 생성해 -Ofast 컴파일한 동적 라이브러리로 평가 | algorithmic-complexity, python-overhead | 1 |
| [`autotune-runtime-feedback`](../ontology/techniques/autotune-runtime-feedback.md) | 자동 튜닝 후보 생성기에 직전 후보의 실측 시간·레지스터·스필을 되먹임 | low-occupancy, register-pressure | 1 |
| [`build-mode-optimization-flags`](../ontology/techniques/build-mode-optimization-flags.md) | 빌드 모드별 최적화 플래그(standard -O1, release -O3, release_native -O3 -march=native) | developer-time | 1 |
| [`common-subexpression-elimination-model`](../ontology/techniques/common-subexpression-elimination-model.md) | YAML 인라인 모델 식을 casadi.cse 로 공통 부분식 제거 | algorithmic-complexity | 1 |
| [`compiled-hotspot-with-python-fallback`](../ontology/techniques/compiled-hotspot-with-python-fallback.md) | 핫 함수는 Cython(C++) 판과 순수 파이썬 판을 같은 이름표로 등록, 자동 선택 | python-overhead | 1 |
| [`constant-matrix-autotune`](../ontology/techniques/constant-matrix-autotune.md) | 상수 연산자 행렬을 코드에 박은 matmul 후보 실측 자동 튜닝(피드백형) | memory-bandwidth, register-pressure | 1 |
| [`cuda-device-rust-nvptx-link`](../ontology/techniques/cuda-device-rust-nvptx-link.md) | 실험적 cuda-device: no_std Rust 장치 함수를 rustc --target=nvptx64-nvidia-cuda 로 PTX→ptxas cubin, nvcc 커널 래퍼와 --device-link 로 cubin 생성(런치 파라미터는 앱이 유지) | developer-time | 1 |
| [`cython-unchecked-indexing`](../ontology/techniques/cython-unchecked-indexing.md) | Cython 경계검사·음수인덱스·0나눗셈 검사 끄기 + C++ vector | python-overhead | 1 |
| [`daveml-to-code`](../ontology/techniques/daveml-to-code.md) | DAVE-ML 공력 데이터·식을 파이썬 모듈로 변환(표는 ndsplines 보간) | correctness-risk, developer-time | 1 |
| [`expression-dag-to-flat-tape`](../ontology/techniques/expression-dag-to-flat-tape.md) | 식 DAG(아레나, u32 id, 자식<부모 불변식)를 고정 크기 명령 테이프 + 단일 스크래치 버퍼 + 상수 풀로 낮춰 인터프리트 | memory-bandwidth, python-overhead | 1 |
| [`generated-simd-kernel`](../ontology/techniques/generated-simd-kernel.md) | @generated 로 변수 수별 손코딩 동등 SIMD(@turbo) 커널 생성 + 원시변수 사전계산 | compute-bound, instruction-throughput | 1 |
| [`generator-safety-checks`](../ontology/techniques/generator-safety-checks.md) | 정적 sparse LU 펼침 + 잔차 검사, 생성 코드 해시 변경 시 최엄격 검사 복귀 | correctness-risk | 1 |
| [`graph-to-c-static-workspace`](../ontology/techniques/graph-to-c-static-workspace.md) | 그래프에서 C 생성 — arg/res/work 구조체 사전 할당, malloc 없음 | memory-capacity, python-overhead | 1 |
| [`native-c-abi-kernels-numpy-reference`](../ontology/techniques/native-c-abi-kernels-numpy-reference.md) | NumPy 구현을 정의로, C 커널을 가속기로 — 버전 붙은 C ABI·ctypes 로딩·컴파일러 없으면 참조로 후퇴 | python-overhead | 1 |
| [`release-build-type-for-generated-code`](../ontology/techniques/release-build-type-for-generated-code.md) | 생성 C 코드를 Debug 대신 Release(Ninja+clang)로 빌드 | developer-time | 1 |
| [`symbolic-prior-model-casadi`](../ontology/techniques/symbolic-prior-model-casadi.md) | CasADi 기호 모델에서 연속·이산 동역학, 야코비안, 비용 헤시안을 함수로 생성 | developer-time, wallclock-eval-cost | 1 |
| [`symbolic-sparse-jacobian-codegen`](../ontology/techniques/symbolic-sparse-jacobian-codegen.md) | 심볼릭 해석 야코비안 + 희소 패턴을 코드로 생성(tearing 그래프에서 패턴 직접) | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`template-source-codegen-exec`](../ontology/techniques/template-source-codegen-exec.md) | 인덱스 템플릿 제약을 한 번 파이썬 소스(for 루프 + linear_indices.append)로 생성·exec 해 모든 인덱스에 재사용 | algorithmic-complexity, python-overhead | 1 |

## linear-algebra

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`factor-apply-split`](../ontology/techniques/factor-apply-split.md) | 전처리 분해는 Newton 스텝당 1회, 적용은 Krylov 반복마다 | algorithmic-complexity, wallclock-eval-cost | 7 |
| [`riccati-structure`](../ontology/techniques/riccati-structure.md) | 일반화 Riccati 역방향 재귀로 OCP KKT 계 풀이(등식 제약은 단계별 LU 랭크 분해로 다음 단계에 전달) | algorithmic-complexity, ill-conditioning | 3 |
| [`matrix-free-newton-krylov`](../ontology/techniques/matrix-free-newton-krylov.md) | 어셈블러 행렬-벡터 곱으로 행렬 없는 연산자 | algorithmic-complexity, memory-capacity | 2 |
| [`randomized-svd-subspace-iteration`](../ontology/techniques/randomized-svd-subspace-iteration.md) | 무작위 QB 분해(RQB) + 거듭제곱 반복 / 무작위 압축 DMD | algorithmic-complexity, memory-capacity | 2 |
| [`small-block-elementwise`](../ontology/techniques/small-block-elementwise.md) | 블록 크기 ≤8 이면 배치 GEMM 대신 브로드캐스트 원소곱+합(XLA 융합) | launch-overhead, memory-bandwidth, tensor-core-underuse | 2 |
| [`sparsity-pattern-from-mesh`](../ontology/techniques/sparsity-pattern-from-mesh.md) | 메시 이웃 관계로 Jacobian 희소 패턴을 직접 만들어 jac_prototype 으로 전달 | algorithmic-complexity, memory-capacity | 2 |
| [`triplet-then-sparse`](../ontology/techniques/triplet-then-sparse.md) | 요소 루프에서 COO 삼중항 배열을 최대 크기로 사전할당 후 sparse() 한 번 | algorithmic-complexity, memory-bandwidth, memory-roundtrip, python-overhead | 2 |
| [`warm-started-eigenbasis-power-iteration`](../ontology/techniques/warm-started-eigenbasis-power-iteration.md) | 이전 고유벡터로 QR 알고리즘 웜스타트, 비대각 노름 기준 이미 충분하면 건너뜀 | algorithmic-complexity, compute-bound | 2 |
| [`approximate-jacobian-preconditioner`](../ontology/techniques/approximate-jacobian-preconditioner.md) | 근사(저차) 야코비안 dRdWTPC 로 ASM+ILU(k) 전처리, GMRES | ill-conditioning, iteration-count, memory-capacity | 1 |
| [`approximate-minimum-degree-ordering`](../ontology/techniques/approximate-minimum-degree-ordering.md) | 블록 그래프에 블록 크기 가중 근사 최소 차수(AMD) 소거 순서, 몫 그래프로 fill 을 명시적으로 만들지 않음 | algorithmic-complexity, memory-capacity | 1 |
| [`block-tridiag-iterative-refinement`](../ontology/techniques/block-tridiag-iterative-refinement.md) | condensed 블록 삼중대각 해에 잔차 기반 반복 정제 | ill-conditioning, numerical-drift | 1 |
| [`dense-lu-cusolver`](../ontology/techniques/dense-lu-cusolver.md) | 조밀 영향행렬 LU 를 cuSOLVER getrf/getrs 로(작업버퍼 1회 할당) | algorithmic-complexity | 1 |
| [`fill-reducing-reordering`](../ontology/techniques/fill-reducing-reordering.md) | 분해 전 AMD/ND/RCM 재번호로 fill-in·대역폭 축소 | algorithmic-complexity, memory-capacity | 1 |
| [`geometric-multigrid-preconditioner`](../ontology/techniques/geometric-multigrid-preconditioner.md) | 옥트리 기하 멀티그리드(Chebyshev-블록 Jacobi 평활) PCG | algorithmic-complexity, iteration-count | 1 |
| [`incremental-cholesky-update`](../ontology/techniques/incremental-cholesky-update.md) | 피벗 하나씩 추가하며 L 과 L^-1 을 블록 rank-1 갱신(실패 시 전체 재계산) | algorithmic-complexity | 1 |
| [`jacobian-reuse-heuristic`](../ontology/techniques/jacobian-reuse-heuristic.md) | Jacobian·W 행렬 재계산을 γdt 변화율·수렴 실패·나이로만 결정 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`lazy-eigendecomposition`](../ontology/techniques/lazy-eigendecomposition.md) | O(n^3) 고유분해를 몇 세대에 한 번만 | algorithmic-complexity | 1 |
| [`lu-symbolic-reuse`](../ontology/techniques/lu-symbolic-reuse.md) | 희소 LU의 기호 분석을 재사용(lu! reuse_symbolic=true), 구조가 바뀌면 처음부터 재분해 | algorithmic-complexity | 1 |
| [`matrix-free-amg-transfer`](../ontology/techniques/matrix-free-amg-transfer.md) | AMG V-cycle 에서 전이 연산자 P/R 을 만들지 않고 응집별 축소/방송(1/sqrt(w)), 거친 A 만 Int32 CSR 로 | memory-bandwidth, memory-capacity | 1 |
| [`matrix-free-preconditioned-gmres`](../ontology/techniques/matrix-free-preconditioned-gmres.md) | 영향행렬을 만들지 않고 상호작용 목록으로 곱 계산 + 블록(MATCON)/Jacobi 전처리 GMRES, 느슨한 잔차 감소(0.1) | iteration-count, memory-capacity | 1 |
| [`multi-rhs-single-factorization`](../ontology/techniques/multi-rhs-single-factorization.md) | 호장법의 두 우변을 한 번의 백슬래시로 같이 풀기 | algorithmic-complexity | 1 |
| [`nested-order-qr-reuse`](../ontology/techniques/nested-order-qr-reuse.md) | 관측행렬을 QR 한 번 분해, 모든 차수 n 은 R[:n,:n] 앞블록으로 풀기 | algorithmic-complexity | 1 |
| [`offline-operator-precompute`](../ontology/techniques/offline-operator-precompute.md) | 분해(QR/LU)와 평가 행렬을 초기화 때 미리 계산, 매 스텝은 적용만 | wallclock-eval-cost | 1 |
| [`parallel-cyclic-reduction`](../ontology/techniques/parallel-cyclic-reduction.md) | 라인 암시적 블록 3중대각 전처리를 Thomas 대신 순환 축소로 | algorithmic-complexity, low-occupancy | 1 |
| [`partial-condensing`](../ontology/techniques/partial-condensing.md) | acados 비교 경로에서 HPIPM partial condensing (qp_solver_cond_N=5) | algorithmic-complexity | 1 |
| [`partial-eigensolve-subset`](../ontology/techniques/partial-eigensolve-subset.md) | 필요한 모드만 부분 고유해(subset_by_index/value) | algorithmic-complexity | 1 |
| [`prior-regularized-reconstruction`](../ontology/techniques/prior-regularized-reconstruction.md) | 특이값 사전분포 + 잡음으로 정칙화한 복원 | ill-conditioning | 1 |
| [`r-only-qr-compression`](../ontology/techniques/r-only-qr-compression.md) | 긴 데이터 Hankel 을 R 인자만 계산(mode="r")해 압축 | algorithmic-complexity, memory-capacity | 1 |
| [`randomized-svd-auto-switch`](../ontology/techniques/randomized-svd-auto-switch.md) | 복잡도 추정으로 무작위 SVD 를 자동 선택 | algorithmic-complexity | 1 |
| [`register-tiled-cholesky`](../ontology/techniques/register-tiled-cholesky.md) | 레인 16/32개 레지스터 타일로 블록 left-looking Cholesky, 공유메모리에 하삼각만 압축 저장 | latency-bound, memory-capacity, register-pressure | 1 |
| [`schur-complement-parallel-solve`](../ontology/techniques/schur-complement-parallel-solve.md) | 프로세서 내부 자유도를 지우고 경계 Schur 보수만 전역으로 푸는 병렬 직접 풀이·다중격자 | algorithmic-complexity, communication | 1 |
| [`static-small-vectors`](../ontology/techniques/static-small-vectors.md) | StaticArrays 고정 크기 벡터·행렬로 소형 선형대수 | memory-roundtrip | 1 |
| [`symbolic-numeric-split`](../ontology/techniques/symbolic-numeric-split.md) | 희소 곱·분해의 기호 단계(패턴) 1회, 수치 단계만 반복 | algorithmic-complexity, memory-roundtrip | 1 |
| [`tile-cholesky-shared-memory`](../ontology/techniques/tile-cholesky-shared-memory.md) | CSR→dense 블록을 tile_load_indexed 로 올려 shared memory tile Cholesky, 큰 행렬은 32×32 블록 Cholesky | launch-overhead, memory-bandwidth | 1 |
| [`time-parallel-condensing`](../ontology/techniques/time-parallel-condensing.md) | 시간 구간별 병렬 condensing 후 블록 삼중대각 시스템 LDL | algorithmic-complexity, load-imbalance | 1 |

## differentiation

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`complex-step-derivative`](../ontology/techniques/complex-step-derivative.md) | 복소수 스텝 미분 | developer-time, numerical-drift | 2 |
| [`jacobian-graph-coloring`](../ontology/techniques/jacobian-graph-coloring.md) | 희소 패턴만으로 열 색칠, 색 수만큼 JVP 로 야코비안 압축(패턴 고정이라 모든 평가에 재사용) | algorithmic-complexity | 2 |
| [`sparse-ad-coloring`](../ontology/techniques/sparse-ad-coloring.md) | 희소성 추적(SparseConnectivityTracer) + 그래프 색칠로 야코비안·헤시안을 적은 방향 미분 수로 계산 | algorithmic-complexity, memory-capacity | 2 |
| [`ad-constraint-jacobians`](../ontology/techniques/ad-constraint-jacobians.md) | 다물체 구속조건 야코비안을 JAX jacfwd/jacrev 로 자동 생성 | correctness-risk, developer-time | 1 |
| [`ad-preparation-reuse`](../ontology/techniques/ad-preparation-reuse.md) | AD 준비물(prepare_gradient/jacobian/hessian)을 한 번 만들어 모든 평가에 재사용 | algorithmic-complexity, python-overhead | 1 |
| [`ad-response-sensitivity`](../ontology/techniques/ad-response-sensitivity.md) | 응답 전체를 JAX AD 로 미분, 유한차분과 대조 검증 | wallclock-eval-cost | 1 |
| [`adjoint-gradient`](../ontology/techniques/adjoint-gradient.md) | 이산 adjoint 로 형상·운용 변수 기울기, 복소 단계 결과와 대조 | wallclock-eval-cost | 1 |
| [`analytic-jacobian-for-stiff-solver`](../ontology/techniques/analytic-jacobian-for-stiff-solver.md) | 모터·부하가 해석적 야코비안을 제공하면 자동으로 암시적(LSODA/Radau/BDF) 솔버에 전달 | ill-conditioning, iteration-count | 1 |
| [`analytic-sparse-partials`](../ontology/techniques/analytic-sparse-partials.md) | 컴포넌트마다 해석적 편미분 + 희소 패턴(rows/cols) 선언 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`analytical-rbd-derivatives`](../ontology/techniques/analytical-rbd-derivatives.md) | 동역학 알고리즘의 해석적 미분(RNEA/ABA/접촉 동역학 미분, 2차 미분) | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`autodiff-objective-gradient`](../ontology/techniques/autodiff-objective-gradient.md) | 추정기 분산을 torch autograd 로 미분해 SLSQP 에 jac 제공 | iteration-count | 1 |
| [`cached-sparse-total-jacobian`](../ontology/techniques/cached-sparse-total-jacobian.md) | 점 집합별 희소 Jacobian(JT)을 캐시하고 설계변수 바뀔 때만 무효화, 여러 목적의 역전파를 행렬곱 한 번에 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`const-jacobian-entry-folding`](../ontology/techniques/const-jacobian-entry-folding.md) | (t, y, ẏ, 입력)과 무관함이 증명된 야코비안 원소는 컴파일 때 상수로 접어 매 평가에서 제외 | algorithmic-complexity | 1 |
| [`dual-backend-autograd`](../ontology/techniques/dual-backend-autograd.md) | NumPy/PyTorch 이중 백엔드(Backend 프로토콜)로 같은 코드에 autograd 보존 | developer-time | 1 |
| [`dual-backend-dispatch`](../ontology/techniques/dual-backend-dispatch.md) | numpy/CasADi 이중 백엔드 디스패치로 물리 코드 하나를 수치·기호 양쪽에 | developer-time, python-overhead | 1 |
| [`forward-mode-dual-ad`](../ontology/techniques/forward-mode-dual-ad.md) | 헤더 전용 전진 모드 이중수 자동미분 | developer-time | 1 |
| [`forward-mode-jacobian-few-params`](../ontology/techniques/forward-mode-jacobian-few-params.md) | 파라미터 수가 적고 출력이 많은 잔차는 jacfwd(순방향)로 정확한 Jacobian | numerical-drift, wallclock-eval-cost | 1 |
| [`forward-reverse-mode-selection`](../ontology/techniques/forward-reverse-mode-selection.md) | 좁은 행은 순방향 접선, 넓은 야코비안 행은 역방향(adjoint, SSA 테이프)으로 조립 | algorithmic-complexity | 1 |
| [`forwarddiff-dual-gradient`](../ontology/techniques/forwarddiff-dual-gradient.md) | ForwardDiff 듀얼수 기울기(소수 파라미터) + 유한차분 대안 | developer-time | 1 |
| [`fused-energy-gradient-single-pass`](../ontology/techniques/fused-energy-gradient-single-pass.md) | 제곱거리로 에너지와 기울기를 한 번에(sqrt 제거) | algorithmic-complexity, memory-roundtrip | 1 |
| [`gauss-newton-forward-exact-adjoint`](../ontology/techniques/gauss-newton-forward-exact-adjoint.md) | 전방 뉴턴은 Gauss-Newton 접선, 수반(adjoint)은 정확 접선 | algorithmic-complexity | 1 |
| [`gpu-kernel-ad-enzyme`](../ontology/techniques/gpu-kernel-ad-enzyme.md) | GPU 커널 자체를 Enzyme autodiff_deferred 로 역방향 미분(커널 단위 AD) | developer-time, memory-capacity | 1 |
| [`graph-adjoint-linear-solve`](../ontology/techniques/graph-adjoint-linear-solve.md) | 전역 K U = F를 그래프의 solve_linear 노드로 두고 역모드(adjoint)로 설계변수 기울기 | algorithmic-complexity | 1 |
| [`implicit-adjoint-component`](../ontology/techniques/implicit-adjoint-component.md) | 선형계를 암시적 컴포넌트로 두고 adjoint 로 미분 | algorithmic-complexity, memory-capacity | 1 |
| [`implicit-function-ad`](../ontology/techniques/implicit-function-ad.md) | 근찾기 반복을 AD로 추적하지 않고 음함수 정리(ImplicitAD.implicit)로 해의 도함수 계산 | memory-capacity, wallclock-eval-cost | 1 |
| [`jacobian-free-adjoint-vjp`](../ontology/techniques/jacobian-free-adjoint-vjp.md) | 역방향 AD 테이프로 [dR/dW]^T·v 를 행렬 없이 계산(MatShell) | algorithmic-complexity, memory-capacity | 1 |
| [`jax-jvp-vjp-in-mdo-component`](../ontology/techniques/jax-jvp-vjp-in-mdo-component.md) | OpenMDAO 컴포넌트의 행렬 없는 편미분을 JAX jvp/vjp로 제공(compute_jacvec_product) | algorithmic-complexity, developer-time | 1 |
| [`local-ad-sparse-assembly`](../ontology/techniques/local-ad-sparse-assembly.md) | 노드·엣지 국소 물리 함수를 순방향 AD(작은 Dual)로 미분해 전역 희소 Jacobian에 덧셈 조립 | algorithmic-complexity, developer-time | 1 |
| [`parallel-fd-gradient`](../ontology/techniques/parallel-fd-gradient.md) | 유한차분·복소스텝 기울기를 설계변수 라운드로빈으로 MPI 분할 | wallclock-eval-cost | 1 |
| [`record-replay-adjoint`](../ontology/techniques/record-replay-adjoint.md) | 적응 스텝 dt 기록 후 고정 길이 scan 재생으로 역전파 | algorithmic-complexity, memory-capacity | 1 |
| [`scalar-input-complex-step`](../ontology/techniques/scalar-input-complex-step.md) | 스칼라 입력만 복소스텝 편미분, 나머지는 해석적 | developer-time | 1 |
| [`shared-kernels-capture-and-ad`](../ontology/techniques/shared-kernels-capture-and-ad.md) | 같은 Warp 커널을 CUDA Graph 경로와 역방향 AD(BPTT) 경로가 공용, 버퍼는 인자로 | developer-time | 1 |
| [`sobolev-jvp-loss`](../ontology/techniques/sobolev-jvp-loss.md) | 출력 민감도(도함수) 데이터를 무작위 방향 JVP 로 맞추는 Sobolev 손실 | sample-efficiency | 1 |
| [`solution-sensitivity-reuse`](../ontology/techniques/solution-sensitivity-reuse.md) | 수렴한 Jacobian을 재사용해 dN/dT, dN/dp 해석 감도를 추가 비용 없이 계산 | wallclock-eval-cost | 1 |
| [`sparse-ad-mode-selection`](../ontology/techniques/sparse-ad-mode-selection.md) | 희소 자동미분 + 전진/역방향 자동 선택 | algorithmic-complexity | 1 |
| [`symbolic-jacobian-codegen`](../ontology/techniques/symbolic-jacobian-codegen.md) | 상태·입력 Jacobian 을 기호 미분 후 코드 생성 | correctness-risk, wallclock-eval-cost | 1 |
| [`tangent-sensitivity-defect-correction`](../ontology/techniques/tangent-sensitivity-defect-correction.md) | 수렴해의 파라미터 미분을 접선 모드로 — 파라미터당 선형 풀이 1회, 솔버 자신의 Newton 선형화를 근사역으로 쓰는 결함 보정 | algorithmic-complexity, ill-conditioning | 1 |
| [`type-generic-ad-friendly-rhs`](../ontology/techniques/type-generic-ad-friendly-rhs.md) | 상태·파라미터 타입을 제네릭(TF)으로 두어 ForwardDiff/ReverseDiff 듀얼 수가 그대로 흐르게 | developer-time | 1 |

## model-reduction

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`dyna-sparse-surrogate-env`](../ontology/techniques/dyna-sparse-surrogate-env.md) | 실제 환경 데이터로 SINDy 동역학·보상 모델을 주기적으로 재적합하고 정책은 대리 환경에서 학습(Dyna) | sample-efficiency, wallclock-eval-cost | 2 |
| [`randomized-svd-basis`](../ontology/techniques/randomized-svd-basis.md) | 무작위 범위 탐색(멱반복 옵션)으로 저랭크 기저 | algorithmic-complexity, memory-capacity | 2 |
| [`active-subspace-reduction`](../ontology/techniques/active-subspace-reduction.md) | 기울기 공분산 고유분해로 능동 부분공간을 찾아 입력 차원 축소 | algorithmic-complexity, sample-efficiency | 1 |
| [`analytical-first-denoise-step`](../ontology/techniques/analytical-first-denoise-step.md) | 가장 시끄러운 첫 스텝은 망 평가 없이 스케줄러 공식으로(eps≈x_T) | algorithmic-complexity | 1 |
| [`empirical-interpolation-restricted-op`](../ontology/techniques/empirical-interpolation-restricted-op.md) | EI-Greedy/DEIM 보간점에서만 비선형 연산자를 제한 평가 | algorithmic-complexity | 1 |
| [`energy-truncation-rank`](../ontology/techniques/energy-truncation-rank.md) | 특이값 잔차 비율(r<1)이나 고정 개수(r≥1)로 절단 랭크 자동 결정 | memory-capacity | 1 |
| [`finite-state-inflow-rom`](../ontology/techniques/finite-state-inflow-rom.md) | 유한상태 동적 유입(Huang–Peters)으로 후류 계산을 소수 상태 ODE 로 대체 | algorithmic-complexity | 1 |
| [`hierarchical-approximate-pod`](../ontology/techniques/hierarchical-approximate-pod.md) | HAPOD - 트리 구조로 스냅샷을 나눠 POD 를 병렬·점진 압축 | algorithmic-complexity, memory-capacity | 1 |
| [`hypersolver-residual-correction`](../ontology/techniques/hypersolver-residual-correction.md) | 큰 스텝 수치 적분기의 국소 오차를 h^(p+1)로 정규화해 작은 신경망이 학습·보정(hypersolver) | iteration-count, wallclock-eval-cost | 1 |
| [`inference-step-count-reduction`](../ontology/techniques/inference-step-count-reduction.md) | 학습 100 스텝, 추론은 num_inference_steps/timesteps 로 줄이거나 다른 스케줄러(DPM-Solver 등)로 교체 | algorithmic-complexity | 1 |
| [`intrinsic-modal-nonlinear-rom`](../ontology/techniques/intrinsic-modal-nonlinear-rom.md) | 선형 FE(K,M) 모드로 투영한 고유(속도·변형률) 좌표 비선형 ODE — 2차 결합 텐서 사전계산 | algorithmic-complexity | 1 |
| [`kpls-reduced-kriging`](../ontology/techniques/kpls-reduced-kriging.md) | KPLS(부분최소제곱)로 크리깅 하이퍼파라미터 차원 축소 | algorithmic-complexity | 1 |
| [`krylov-moment-matching-rom`](../ontology/techniques/krylov-moment-matching-rom.md) | Arnoldi(일방·쌍대·유리·MIMO)로 보간점 모멘트 매칭 ROM, 불안정 시 r-1 재시작 | algorithmic-complexity | 1 |
| [`latent-space-generative-design`](../ontology/techniques/latent-space-generative-design.md) | 형상을 저차원 잠재(오토디코더)로 압축한 뒤 그 공간에서 확산 샘플링 — 설계공간 탐색 비용 축소 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`learned-pressure-operator`](../ontology/techniques/learned-pressure-operator.md) | 압력 포아송 풀이를 신경 연산자로 대체(실행 중 솔버 교체 가능) | iteration-count, wallclock-eval-cost | 1 |
| [`learned-surrogate-evaluator-swap`](../ontology/techniques/learned-surrogate-evaluator-swap.md) | 고비용 해석기(xfoil)를 학습된 신경망 대리모델(neuralfoil)로 교체해 최적화 평가 | wallclock-eval-cost | 1 |
| [`learned-surrogate-replacement`](../ontology/techniques/learned-surrogate-replacement.md) | 반복 풀이(XFoil 점성-비점성 결합)를 작은 MLP 로 대체, 결과 보장·C∞ 연속 | iteration-count, tail-latency, wallclock-eval-cost | 1 |
| [`low-rank-squared-smith-balancing`](../ontology/techniques/low-rank-squared-smith-balancing.md) | 저랭크 제곱 Smith 반복 + SVD 절단으로 그라미안 계산, 균형 절단 ROM | algorithmic-complexity, memory-capacity | 1 |
| [`modal-substructure-reduction`](../ontology/techniques/modal-substructure-reduction.md) | Guyan·Craig-Bampton·모드 절단으로 자유도 축소 | algorithmic-complexity, memory-capacity | 1 |
| [`offline-grid-surrogate`](../ontology/techniques/offline-grid-surrogate.md) | 비싼 해석을 격자에서 미리 돌려 보간 대리모델로 대체 | wallclock-eval-cost | 1 |
| [`offline-online-projection`](../ontology/techniques/offline-online-projection.md) | 파라미터 아핀 분해 연산자를 기저에 미리 투영(오프라인)해 온라인은 작은 밀집 계산만 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`pls-projected-kriging`](../ontology/techniques/pls-projected-kriging.md) | KPLS — PLS 주성분 몇 개로 상관 길이 하이퍼파라미터 수를 d→n_comp 로 축소 | algorithmic-complexity, iteration-count | 1 |
| [`pod-interpolation-rom`](../ontology/techniques/pod-interpolation-rom.md) | 스냅숏 POD + 계수 보간(RBF/GPR/ANN)으로 비침투 대리모델 | wallclock-eval-cost | 1 |
| [`pod-observation-compression`](../ontology/techniques/pod-observation-compression.md) | 고차원 센서 관측을 POD(SVD) 몇 모드(설정 2개)로 투영해 대리 동역학·정책 입력으로 | algorithmic-complexity, sample-efficiency | 1 |
| [`precomputed-aic-linear-correction`](../ontology/techniques/precomputed-aic-linear-correction.md) | VLM 영향계수 행렬(AIC)을 초기화 때 한 번 계산하고 옆미끄럼은 ±1° 차분 보정량을 선형 가산 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`pseudo-lidar-analytic`](../ontology/techniques/pseudo-lidar-analytic.md) | 레이캐스트 대신 물체 위치로 각도 빈에 '가까움' 값을 해석적으로 채우는 의사 라이다(기본), 자연 라이다(mj_ray)는 선택 | wallclock-eval-cost | 1 |
| [`randomized-svd-power-iteration`](../ontology/techniques/randomized-svd-power-iteration.md) | 오버샘플링 + 거듭제곱 반복 q회의 병렬 무작위 SVD로 r개 모드만 계산 | algorithmic-complexity | 1 |
| [`region-atlas-lowrank-table`](../ontology/techniques/region-atlas-lowrank-table.md) | 정의역을 해석적 경계로 영역 분할 후 영역별 표를 저랭크 SVD(r=20) + 모드별 3차 Hermite로 압축, 특이 패치만 원 모델로 | cache-miss, memory-capacity, wallclock-eval-cost | 1 |
| [`residual-riesz-error-estimate`](../ontology/techniques/residual-riesz-error-estimate.md) | 잔차를 축소 공간에 투영한 오프라인 오차추정(ResidualReductor) | wallclock-eval-cost | 1 |
| [`sparse-gp-inducing-points`](../ontology/techniques/sparse-gp-inducing-points.md) | 유도점(FITC/VFE) 희소 GP 로 O(n^3)→O(n m^2) | algorithmic-complexity, memory-capacity | 1 |
| [`sparse-policy-distillation`](../ontology/techniques/sparse-policy-distillation.md) | 학습된 신경망 정책을 희소 다항식 정책으로 증류(해석 가능·저비용 추론) | compute-bound | 1 |
| [`stochastic-reduced-order-model`](../ontology/techniques/stochastic-reduced-order-model.md) | 소수 가중 표본(SROM)으로 확률분포 근사, 모멘트·CDF·상관 오차 최소화 | sample-efficiency, wallclock-eval-cost | 1 |
| [`swappable-physics-fidelity`](../ontology/techniques/swappable-physics-fidelity.md) | 같은 장면에서 물리 백엔드(fast_physics·JSBSim·MATLAB·nonphysics·Unreal)를 설정으로 교체 | wallclock-eval-cost | 1 |
| [`symmetry-averaged-inference`](../ontology/techniques/symmetry-averaged-inference.md) | 거울 대칭 입력을 함께 추론해 평균 — 불변량을 구조적으로 강제 | correctness-risk, sample-efficiency | 1 |

## measurement

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`measure-warmup-batch-sync`](../ontology/techniques/measure-warmup-batch-sync.md) | 첫 실행(컴파일 포함)과 반복 실행을 분리 기록, block_until_ready, 총 시간 상한 | host-sync, measurement-error | 12 |
| [`ci-perf-gate`](../ontology/techniques/ci-perf-gate.md) | 메인 머지마다 짧은 비동기 벤치 실행·커밋 링크 추세 대시보드, 구성 고정 시리즈 분리 | correctness-risk, measurement-error | 11 |
| [`matched-accuracy-benchmark`](../ontology/techniques/matched-accuracy-benchmark.md) | 출판된 수치 기준값(Schäfer–Turek 등)과 비교하는 별도 벤치 스위트 | correctness-risk, measurement-error, sample-efficiency | 7 |
| [`bench-record-provenance`](../ontology/techniques/bench-record-provenance.md) | 캐시 상태·요청 크기·큐 깊이·커밋까지 기록하는 최소 보고서 | measurement-error | 5 |
| [`interleaved-ab-measurement`](../ontology/techniques/interleaved-ab-measurement.md) | 무작위·교차 라운드, BLAS 1스레드, 깨끗한/계측 실행 분리 타이밍 | measurement-error | 4 |
| [`report-health-with-speed`](../ontology/techniques/report-health-with-speed.md) | 빨라진 run 은 NaN 없음·overflow 없음·정확도 허용오차를 먼저 확인 | correctness-risk, measurement-error | 3 |
| [`result-changing-opt-gate`](../ontology/techniques/result-changing-opt-gate.md) | 최적화를 결과 보존형/결과 변경형으로 나누고 변경형은 정확도 지표·수렴 기준 run·물리 한계로 판정 | correctness-risk, measurement-error | 3 |
| [`paired-alternating-ab-bench`](../ontology/techniques/paired-alternating-ab-bench.md) | 변형을 별도 프로세스로 교대 실행해 중앙값 비교 | measurement-error | 2 |
| [`pin-threads-same-core-type`](../ontology/techniques/pin-threads-same-core-type.md) | 병렬 벤치는 같은 코어 종류(P/E)에, 코어당 스레드 1개로 고정 | load-imbalance, measurement-error | 2 |
| [`bus-bandwidth-metric`](../ontology/techniques/bus-bandwidth-metric.md) | 집합 통신 시간을 연산별 계수 2(n-1)/n 등으로 보정한 버스 대역폭으로 보고해 하드웨어 상한과 직접 비교 | communication, measurement-error | 1 |
| [`commit-pinned-bench-options`](../ontology/techniques/commit-pinned-bench-options.md) | 커밋 타임스탬프별로 옵션을 바꿔 과거 릴리스와 같은 장면을 재현하는 벤치 | measurement-error | 1 |
| [`crossing-cost-split`](../ontology/techniques/crossing-cost-split.md) | bench 가 함수별로 원본 ns, 이식본 단독(port_ns), 경계 횡단(crossing_ns)을 나눠 '느린 이식 vs 비싼 횡단'을 구분하고 판정(ship/keep/speed up/port bigger) | launch-overhead, measurement-error | 1 |
| [`differential-flamegraph`](../ontology/techniques/differential-flamegraph.md) | 전후 두 접힌 스택을 합쳐 증감을 색으로 보이는 차분 플레임 그래프(총 샘플 정규화) | measurement-error | 1 |
| [`dof-normalized-perf-index`](../ontology/techniques/dof-normalized-perf-index.md) | 자유도·RHS 호출 수로 정규화한 성능 지표(time/DOF/RHS, PID) | measurement-error | 1 |
| [`eval-generation-length-cap`](../ontology/techniques/eval-generation-length-cap.md) | 평가 생성 길이를 max_length·max_new_tokens 중 작은 값으로 제한 | tail-latency, wallclock-eval-cost | 1 |
| [`exact-count-budget-guard`](../ontology/techniques/exact-count-budget-guard.md) | 잡음 많은 시간 대신 결정적 카운트(할당 수 등) 예산을 회귀 판정 기준으로 | measurement-error | 1 |
| [`gpu-context-warmup`](../ontology/techniques/gpu-context-warmup.md) | 랭크별 GPU 선택(rank % gpu_per_node) + 작은 matmul·QR·SVD로 CUDA 컨텍스트 예열 | launch-overhead, measurement-error | 1 |
| [`gpu-cpu-clock-regression`](../ontology/techniques/gpu-cpu-clock-regression.md) | GPU 타임스탬프를 CPU 시계로 바꿀 때 증분 선형 회귀(Deming) 보정 | measurement-error | 1 |
| [`gpu-partition-mode-sweep`](../ontology/techniques/gpu-partition-mode-sweep.md) | GPU 파티션 모드(SPX/CPX, NPS)별 처리량 실측 후 단일/다중 GPU 다르게 선택 | communication, low-occupancy | 1 |
| [`interleaved-paired-timing`](../ontology/techniques/interleaved-paired-timing.md) | 두 구현을 번갈아 앞뒤로 붙여 재고, 쌍별 비율의 중앙값·범위로 보고 | measurement-error | 1 |
| [`jittered-sampling-interval`](../ontology/techniques/jittered-sampling-interval.md) | 샘플 간격을 지수 분포로 흔들어 주기적 작업과의 에일리어싱 방지, 목표 시각 누적으로 드리프트 보정 | measurement-error | 1 |
| [`l2-flush-benchmark`](../ontology/techniques/l2-flush-benchmark.md) | 반복마다 L2 캐시 비우기 + 추정 시간 기반 warmup/반복 횟수 결정 + 분위수 보고 | measurement-error | 1 |
| [`measured-tuning-constants`](../ontology/techniques/measured-tuning-constants.md) | 작업 분할 상수를 실측으로 정하고 근거(기계·모델·차이%)를 문서에 남김 | load-imbalance, memory-bandwidth | 1 |
| [`mesh-independence-sweep`](../ontology/techniques/mesh-independence-sweep.md) | coarse→medium→fine 자동 재실행, 인접 Cd 차이 2% 이내면 더 거친 격자를 신뢰 | wallclock-eval-cost | 1 |
| [`mfu-accounting`](../ontology/techniques/mfu-accounting.md) | GPU 모델별 이론 FLOPS 표로 MFU 를 매 스텝 출력 | measurement-error | 1 |
| [`model-size-ladder`](../ontology/techniques/model-size-ladder.md) | 크기 8단계 모델로 정확도-속도 절충 선택 | wallclock-eval-cost | 1 |
| [`negative-result-ledger`](../ontology/techniques/negative-result-ledger.md) | 실패 원장(기각 이유 + 재개 조건) 유지 | developer-time | 1 |
| [`opt-merge-requires-benchmark`](../ontology/techniques/opt-merge-requires-benchmark.md) | 최적화 커널은 측정 가능한 벤치 개선을 문서로 보여야 병합, 참조 커널은 일부러 단순 유지 | correctness-risk, developer-time | 1 |
| [`per-call-speed-enable-guard`](../ontology/techniques/per-call-speed-enable-guard.md) | verify 가 호출당 시간을 재고 Rust 가 느리면 enable 거부(--force 만 우회) | launch-overhead | 1 |
| [`perf-budget-gate`](../ontology/techniques/perf-budget-gate.md) | gate-settings.json 의 함수별 max_times_original·max_ms 예산을 같은 이식 버전의 마지막 bench 결과로 gate 에서 검사 | measurement-error | 1 |
| [`pin-gain-with-test`](../ontology/techniques/pin-gain-with-test.md) | 성능 개선은 전후 수치로 증명하고 고정 가능한 수치(상한·인코딩 횟수·캡)는 코드 옆 테스트로 박기 | measurement-error | 1 |
| [`profiler-warmup-active-window`](../ontology/techniques/profiler-warmup-active-window.md) | 워밍업 구간(시간·이터) 뒤 짧은 활성 창만 기록, 시작 이터 반올림으로 랭크 정렬 | measurement-error, memory-capacity | 1 |
| [`scheduling-only-autotune`](../ontology/techniques/scheduling-only-autotune.md) | 품질 무관 스케줄링 손잡이만 결정론적 재생으로 자동 튜닝 | developer-time, measurement-error | 1 |
| [`significance-tested-perf-compare`](../ontology/techniques/significance-tested-perf-compare.md) | 성능 비교에서 두 표본 평균 차를 z 검정(95%, 1.645)으로 유의성 판정, 실행 전 gc.collect 2회, git sha·diff·플랫폼 기록 | measurement-error | 1 |
| [`soak-memory-cap-test`](../ontology/techniques/soak-memory-cap-test.md) | 장시간 소크 실행에서 10초마다 RSS·스레드·FD를 CSV 기록, 상한 초과 시 종료코드 2 | memory-capacity | 1 |
| [`speedup-benchmark-script`](../ontology/techniques/speedup-benchmark-script.md) | 시뮬시간/벽시계 배속·스텝시간·처리량을 반복 평균±표준편차로 출력 | measurement-error | 1 |
| [`structured-run-event-log`](../ontology/techniques/structured-run-event-log.md) | INIT_START·RUN_START·EVAL_ACCURACY·RUN_STOP을 samples_count와 함께 표준 키로 기록 | developer-time, measurement-error | 1 |
| [`tail-latency-budget-report`](../ontology/techniques/tail-latency-budget-report.md) | 제어 주기 예산 대비 평균·중앙·p95·최대 풀이 시간과 비정상 상태 수를 함께 보고 | measurement-error, tail-latency | 1 |
| [`tsc-timestamp-calibrated`](../ontology/techniques/tsc-timestamp-calibrated.md) | 불변 TSC(rdtsc/cntvct)를 직접 읽고 시작 시 벽시계로 배율·최소 해상도 보정 | measurement-error | 1 |
| [`world-count-saturation-sweep`](../ontology/techniques/world-count-saturation-sweep.md) | world 수를 바꿔 처리량·지연·최대 메모리를 측정해 포화점 선택(측정마다 별도 프로세스) | low-occupancy, memory-capacity | 1 |

## verification

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`reference-parity-test`](../ontology/techniques/reference-parity-test.md) | 재구현 결과를 원본과 비교해 불일치 목록으로 반복 개선(Study→Build→Check→Ready) | correctness-risk, measurement-error | 12 |
| [`bit-determinism-test`](../ontology/techniques/bit-determinism-test.md) | 단순화 전후 잔차가 비트 동일한지 실제 모델(DFN 등)에 무작위 입력 스윕으로 검사 | correctness-risk | 4 |
| [`cpu-build-of-gpu-source`](../ontology/techniques/cpu-build-of-gpu-source.md) | 같은 커널을 CPU(LLVM x64/arm64) 백엔드로 실행 | correctness-risk, developer-time | 3 |
| [`bagged-ensemble-validation`](../ontology/techniques/bagged-ensemble-validation.md) | 부트스트랩 SINDy 앙상블(20개) + 검증 데이터 MSE 로 발산 멤버 제외, 평균/중앙값/무작위 계수 선택 | correctness-risk, sample-efficiency | 2 |
| [`complex-step-derivative-check`](../ontology/techniques/complex-step-derivative-check.md) | 복소 스텝 빌드(TacsScalar=complex)로 기계 정밀도 미분 검증 | correctness-risk | 2 |
| [`held-out-replay-cases`](../ontology/techniques/held-out-replay-cases.md) | 기록 호출의 5번째마다(k%5==4) 에이전트에게 숨기고 verify 때만 재생, 실패 시 값은 '(held out) f(…)' 로 가림 | correctness-risk | 2 |
| [`negative-verification`](../ontology/techniques/negative-verification.md) | selftest — 일부러 틀린 이식 17종(no-op, 항상 예외, 기록값 표, 원본 호출, cases 포함 등)을 심어 diff/gate 가 각각 거부하는지 확인 | correctness-risk | 2 |
| [`parity-assert-before-bench`](../ontology/techniques/parity-assert-before-bench.md) | 속도 비교 전 컴파일판·GPU판이 일반판과 출력·기울기가 같은지 assert | correctness-risk | 2 |
| [`peak-relative-tolerance`](../ontology/techniques/peak-relative-tolerance.md) | 원소별 비교 대신 기대 신호 피크 대비 상대 오차 허용 | correctness-risk, numerical-drift | 2 |
| [`recorded-call-replay-parity`](../ontology/techniques/recorded-call-replay-parity.md) | 원본을 생성 입력+실제 호출로 돌려 결과·예외·변경된 인자·stdout 을 cases.jsonl 로 기록하고 이식본에 재생해 대조 | correctness-risk | 2 |
| [`reversible-marked-block-swap`](../ontology/techniques/reversible-marked-block-swap.md) | 원본 모듈 끝에 표시 블록을 덧붙여 함수를 교체, disable 은 바이트 단위 원복(BOM 보존), FAST_ANYTHING_DISABLE=1 로 1회 원본 실행 | developer-time | 2 |
| [`agent-rules-file`](../ontology/techniques/agent-rules-file.md) | 사용자 교정을 rust/RULES.md 에 한 문장 규칙으로 쌓아 모든 에이전트 프롬프트에 포함, 정체(stall) 감지 시 멈추고 사용자에게 질문 | correctness-risk, developer-time | 1 |
| [`anti-cheat-port-checks`](../ontology/techniques/anti-cheat-port-checks.md) | 기록값 하드코딩·원본 실행·다른 프로그램 실행·기록 파일 읽기·테스트/assert 감소·unwrap/panic·과대 줄 수를 gate 에서 거부 | correctness-risk, developer-time | 1 |
| [`atomic-order-nondeterminism-budget`](../ontology/techniques/atomic-order-nondeterminism-budget.md) | GPU atomicAdd 순서 차이는 ~1e-15 로 허용, 비트 일치는 별도 빌드 옵션 | correctness-risk | 1 |
| [`bagging-ensemble-sparse-regression`](../ontology/techniques/bagging-ensemble-sparse-regression.md) | 데이터 배깅·라이브러리 앙상블로 희소 모델 강건화 | correctness-risk | 1 |
| [`beat-baseline-perf-test`](../ontology/techniques/beat-baseline-perf-test.md) | 성능 회귀 테스트 = 감싼 기준 알고리즘보다 큰 여유로 더 좋아야 통과 | correctness-risk, measurement-error | 1 |
| [`bit-accurate-python-golden-model`](../ontology/techniques/bit-accurate-python-golden-model.md) | RTL 고정소수점 연산을 파이썬 정수로 그대로 흉내 낸 비트 정확 참조 모델로 공동 시뮬레이션 | correctness-risk | 1 |
| [`bootstrap-uncertainty-ranges`](../ontology/techniques/bootstrap-uncertainty-ranges.md) | 부트스트랩으로 고유값·부분공간 거리 신뢰 구간 | correctness-risk | 1 |
| [`check-out-of-bound-debug`](../ontology/techniques/check-out-of-bound-debug.md) | 디버그 모드에서 컴파일러가 모든 전역 인덱스에 범위 검사 삽입 | correctness-risk | 1 |
| [`dataset-checksum-verify`](../ontology/techniques/dataset-checksum-verify.md) | 데이터셋 내려받기 후 md5/sha256 체크섬으로 입력 동일성 검증 | correctness-risk | 1 |
| [`derivative-check-utility`](../ontology/techniques/derivative-check-utility.md) | 사용자 기울기·Hessian 을 유한차분과 대조하는 유틸 | correctness-risk | 1 |
| [`deterministic-atomics-scatter-sort`](../ontology/techniques/deterministic-atomics-scatter-sort.md) | 부동소수 원자 누적은 scatter-sort-reduce로, 카운터 할당 원자는 기록→정렬→scan→실행 2패스로 바꿔 실행마다 비트 동일 | correctness-risk, numerical-drift | 1 |
| [`deterministic-per-particle-rng`](../ontology/techniques/deterministic-per-particle-rng.md) | 병렬 영역에서 입자별 결정론적 난수 생성기(기본 시드 파생) | correctness-risk | 1 |
| [`deterministic-reduction`](../ontology/techniques/deterministic-reduction.md) | 전역 합을 블록 1개로만 수행해 원자연산 순서 비결정성 제거(기울기 노름) | correctness-risk | 1 |
| [`deterministic-tree-reduce`](../ontology/techniques/deterministic-tree-reduce.md) | atomicAdd 대신 공유메모리 블록 트리 축소 + 2단 reduce 로 비트 결정적 합 | correctness-risk, numerical-drift | 1 |
| [`device-counter-rng`](../ontology/techniques/device-counter-rng.md) | 이름별 결정적 시드(sha256) + 장치 틱 카운터로 그래프 안전 난수 | correctness-risk | 1 |
| [`differential-fuzzing`](../ontology/techniques/differential-fuzzing.md) | 새 시드로 원본과 이식본을 동시에 돌려 기록이 놓친 불일치를 찾고 --keep 으로 케이스에 추가 | correctness-risk | 1 |
| [`doc-snippet-regression-test`](../ontology/techniques/doc-snippet-regression-test.md) | 문서(스킬 참고자료) 코드 블록을 AST로 추출해 CPU 가짜 객체로 회귀 테스트 | correctness-risk | 1 |
| [`dual-backend-env-switch`](../ontology/techniques/dual-backend-env-switch.md) | numpy/순수 파이썬 배열 백엔드를 환경변수로 강제 선택해 양쪽 모두 테스트 | correctness-risk | 1 |
| [`equivalent-param-remap-hook`](../ontology/techniques/equivalent-param-remap-hook.md) | 최적화 모듈이 원본 가중치를 그대로 받도록 state_dict 로드 훅으로 파라미터 변환 | correctness-risk | 1 |
| [`file-end-marker-sync`](../ontology/techniques/file-end-marker-sync.md) | 외부 프로그램이 쓴 파일을 크기 안정 + 끝 표식 둘 다로 완료 판정 | correctness-risk | 1 |
| [`fixed-order-reduction-determinism`](../ontology/techniques/fixed-order-reduction-determinism.md) | 축약 순서를 모든 rank·배치에서 고정해 비트 동일 결과 보장 | correctness-risk, numerical-drift | 1 |
| [`float-relative-tolerance-parity`](../ontology/techniques/float-relative-tolerance-parity.md) | 부동소수는 \|e-a\| <= tol*max(\|e\|,\|a\|,1) 로만 느슨하게, 1e-6 초과는 명시 허가, 정수·문자열·3 vs 3.0 은 정확히 | correctness-risk, numerical-drift | 1 |
| [`formal-verification-cdc`](../ontology/techniques/formal-verification-cdc.md) | SymbiYosys 형식 검증으로 클록 도메인 교차·제어 FSM 속성 증명 | correctness-risk | 1 |
| [`formally-verified-profiler-core`](../ontology/techniques/formally-verified-profiler-core.md) | 샘플러·귀속 로직을 Lean으로 형식 증명하고 추출 코드와 대조 | correctness-risk | 1 |
| [`graph-address-census`](../ontology/techniques/graph-address-census.md) | CUDA Graph가 구운 모든 텐서의 data_ptr·shape를 리셋 전후로 조사해 재바인딩(p.data=...)을 단언으로 차단 | correctness-risk | 1 |
| [`graph-vs-eager-equivalence-test`](../ontology/techniques/graph-vs-eager-equivalence-test.md) | 같은 시간 동안 eager 와 graph 재생을 돌리며 제어를 바꾸고 위치·속도·솔버 이력 대조 | correctness-risk | 1 |
| [`kernel-static-analyzer`](../ontology/techniques/kernel-static-analyzer.md) | Warp 커널 AST 분석기(LSP/VSCode, pre-commit)로 atomic 등 위험 패턴 표시 | correctness-risk, developer-time | 1 |
| [`known-failures-ratchet`](../ontology/techniques/known-failures-ratchet.md) | known-failures.txt 에 넣은 케이스가 통과하기 시작하면 gate 실패(줄 삭제 요구) — 목록은 줄기만 함 | correctness-risk | 1 |
| [`local-rng-streams`](../ontology/techniques/local-rng-streams.md) | 전역 RNG 대신 호출마다 지역 생성기 | correctness-risk | 1 |
| [`no-silent-skip-bench`](../ontology/techniques/no-silent-skip-bench.md) | 필요한 장치가 없거나 설정 실패 시 벤치·테스트가 통과로 둔갑하지 않게 | measurement-error | 1 |
| [`ood-confidence-mahalanobis`](../ontology/techniques/ood-confidence-mahalanobis.md) | 학습 입력분포 마할라노비스 거리로 신뢰도 출력 보정 | correctness-risk | 1 |
| [`physics-divergence-guard`](../ontology/techniques/physics-divergence-guard.md) | MuJoCo 경고(발산)를 예외로 바꾸고 리셋 실패 시 재시도 | correctness-risk | 1 |
| [`reference-convergence-points`](../ontology/techniques/reference-convergence-points.md) | 배치 크기별 다중 시드 기준 수렴점(RCP) 로그로 제출 수렴 속도의 정상 범위 판정 | correctness-risk, sample-efficiency | 1 |
| [`seeded-bit-reproducible-stochastic`](../ontology/techniques/seeded-bit-reproducible-stochastic.md) | 모든 확률적 진입점에 seed, 고정 seed 면 비트 재현 | correctness-risk, measurement-error | 1 |
| [`shadow-dual-run`](../ontology/techniques/shadow-dual-run.md) | 원본과 이식본을 나란히 돌려 원본 결과를 반환하고 불일치만 저널에 기록(MODE=old\|shadow\|new, 단위별 킬 스위치) | correctness-risk | 1 |
| [`source-fingerprint-staleness`](../ontology/techniques/source-fingerprint-staleness.md) | 기록 시점 원본 소스 해시(sha256)를 state.json 에 두고 바뀌면 stale 경고·enable/check 실패 | correctness-risk | 1 |
| [`validation-case-folder`](../ontology/techniques/validation-case-folder.md) | validation/cases 마다 case.json·numerical.json·reference.json(출처·허용오차·격자 레벨), 솔버는 케이스를 모름 | correctness-risk | 1 |
| [`zero-allocation-step-test`](../ontology/techniques/zero-allocation-step-test.md) | 스텝 함수 할당 0 을 테스트로 강제 | memory-roundtrip, tail-latency | 1 |

## algo-selection

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`alpha-beta-cost-model-select`](../ontology/techniques/alpha-beta-cost-model-select.md) | 프로토콜 후보마다 성능 함수(지연+크기/대역폭)를 추정해 크기 구간별로 최적 프로토콜 선택 | communication, latency-bound, network-bandwidth | 2 |
| [`cheap-model-budget-matching`](../ontology/techniques/cheap-model-budget-matching.md) | 예산에 맞춰 대리모델 종류 선택(작은 예산=RBF, 비싼 평가=Kriging) | algorithmic-complexity, wallclock-eval-cost | 2 |
| [`problem-class-algorithm-dispatch`](../ontology/techniques/problem-class-algorithm-dispatch.md) | 문제 유형(목적 수, 이산/연속)별 알고리즘 적용표 | algorithmic-complexity, developer-time | 2 |
| [`adam-then-bfgs-polyalgorithm`](../ontology/techniques/adam-then-bfgs-polyalgorithm.md) | 결정론적 손실이면 Adam으로 거칠게 → BFGS로 마무리하는 폴리알고리즘 | ill-conditioning, iteration-count | 1 |
| [`adaptive-mesh-refinement`](../ontology/techniques/adaptive-mesh-refinement.md) | 필요한 곳만 정밀화하는 적응 격자 | algorithmic-complexity, memory-capacity | 1 |
| [`algo-selection-optimize-vs-rootfind`](../ontology/techniques/algo-selection-optimize-vs-rootfind.md) | 정방계면 fsolve, 아니면 SLSQP 로 임무 풀이 선택 | iteration-count | 1 |
| [`algo-variant-per-size`](../ontology/techniques/algo-variant-per-size.md) | 메시지 크기·토폴로지별로 all-pair 패킷 / NVLS / rsag 파이프라인 / zero-copy 변형 커널을 따로 둠 | communication, latency-bound | 1 |
| [`auto-stiffness-switching`](../ontology/techniques/auto-stiffness-switching.md) | 고유값 추정으로 강성 감지해 양해↔음해 솔버 자동 전환(연속 횟수 히스테리시스) | algorithmic-complexity, iteration-count | 1 |
| [`batch-size-kernel-switch`](../ontology/techniques/batch-size-kernel-switch.md) | 배치가 작으면 압축 가중치에서 바로 matvec, 크면(학습·프리필) 한 번 역양자화 후 cuBLAS matmul 로 런타임 자동 전환 | compute-bound, memory-bandwidth | 1 |
| [`coarse-probe-then-dense`](../ontology/techniques/coarse-probe-then-dense.md) | 거친 각도 격자 탐침 후 점유 셀만 조밀 광선 | algorithmic-complexity | 1 |
| [`conv-algorithm-variants`](../ontology/techniques/conv-algorithm-variants.md) | 같은 층에 여러 구현(6중 루프, im2col+GEMM nn/nt/tn/tt, 채널 블록 직접, 간접 GEMM, Winograd F(2,2,3,3))을 두고 versions로 선택 | cache-miss, compute-bound | 1 |
| [`delegate-to-native-library`](../ontology/techniques/delegate-to-native-library.md) | 비지배 정렬·하이퍼볼륨을 C 라이브러리(moocore)에 위임, 한도 밖만 자체 구현 | algorithmic-complexity, python-overhead | 1 |
| [`dense-output-root-search`](../ontology/techniques/dense-output-root-search.md) | 재적분 없이 조밀 출력 보간 위에서 1차원 최소화(Brent) | wallclock-eval-cost | 1 |
| [`edge-hash-adjacency`](../ontology/techniques/edge-hash-adjacency.md) | 정점 쌍 해시(KA·a+KB·b)로 인접 관계 O(N) 구성 | algorithmic-complexity | 1 |
| [`encoder-auto-selection-timeboxed`](../ontology/techniques/encoder-auto-selection-timeboxed.md) | 후보 인코딩을 시간 상한 안에서 시험해 최적 인코더 자동 선택 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`fast-vs-complete-analyzer`](../ontology/techniques/fast-vs-complete-analyzer.md) | 정확한 분석기와 빠른 근사 분석기 두 가지(크기에 따라 선택) | algorithmic-complexity | 1 |
| [`fsal-reuse`](../ontology/techniques/fsal-reuse.md) | FSAL(마지막 단계 f를 다음 스텝 첫 단계로 재사용) | wallclock-eval-cost | 1 |
| [`golden-section-1d`](../ontology/techniques/golden-section-1d.md) | 1차원 황금분할 탐색 | iteration-count | 1 |
| [`gp-hedge-portfolio`](../ontology/techniques/gp-hedge-portfolio.md) | 여러 획득함수를 softmax 이득으로 고르는 포트폴리오 | sample-efficiency | 1 |
| [`harmonic-balance-periodic`](../ontology/techniques/harmonic-balance-periodic.md) | 주기 정상 응답을 시간 전진 대신 조화균형(푸리에 계수)으로 풀이 | iteration-count | 1 |
| [`ipopt-options-tuning`](../ontology/techniques/ipopt-options-tuning.md) | IPOPT adaptive mu + fast_step_computation, 선택적 CasADi jit·expand | iteration-count, python-overhead | 1 |
| [`layernorm-pqn-no-replay`](../ontology/techniques/layernorm-pqn-no-replay.md) | 리플레이 버퍼·타깃망 없이 LayerNorm + Q(λ) + 다수 병렬 env 로 안정화한 PQN | memory-capacity, sample-efficiency | 1 |
| [`linear-state-space-exact-sim`](../ontology/techniques/linear-state-space-exact-sim.md) | 선형 구조계를 상태공간으로 바꿔 lsim(이산 정확해)로 적분 | iteration-count | 1 |
| [`mixed-integer-de-then-polish`](../ontology/techniques/mixed-integer-de-then-polish.md) | 혼합 정수 공간은 시드 넣은 차분진화 후 연속 변수만 국소 다듬기 | iteration-count | 1 |
| [`model-subset-selection`](../ontology/techniques/model-subset-selection.md) | 모델 부분집합 전수 탐색으로 최소 분산 조합 선택 | sample-efficiency | 1 |
| [`paired-explicit-rk`](../ontology/techniques/paired-explicit-rk.md) | 안정성 다항식 최적화로 만든 PERK(쌍 명시 RK) 다중률 적분 | iteration-count | 1 |
| [`pivoted-qr-greedy-selection`](../ontology/techniques/pivoted-qr-greedy-selection.md) | 열 피벗 QR 한 번으로 센서(행) 순위를 탐욕 선택 | algorithmic-complexity | 1 |
| [`point-octree-neighbor-query`](../ontology/techniques/point-octree-neighbor-query.md) | 점 옥트리로 삽입 후보 근접 거리 검사 | algorithmic-complexity | 1 |
| [`scalar-residual-bracketed-root`](../ontology/techniques/scalar-residual-bracketed-root.md) | 연립 유도계수 반복 대신 유입각 φ 1변수 잔차로 재정식화, 사분면 순서대로 괄호 찾고 Brent로 근 찾기(수렴 보장) | branch-divergence, correctness-risk, iteration-count | 1 |
| [`sequential-thresholded-least-squares`](../ontology/techniques/sequential-thresholded-least-squares.md) | 릿지 회귀 → 작은 계수 0 → 남은 열만 재회귀, 지지집합이 안 바뀌면 종료 | algorithmic-complexity, iteration-count | 1 |
| [`spectral-poisson-fft`](../ontology/techniques/spectral-poisson-fft.md) | 주기/디리클레/노이만 경계에 FFT·DCT·DST로 포아송 직접 풀이 | algorithmic-complexity, iteration-count | 1 |
| [`strassen-cost-gated-recursion`](../ontology/techniques/strassen-cost-gated-recursion.md) | 메모리 읽기·쓰기 비용 모델로 이득일 때만 Strassen 한 단계 재귀 | compute-bound, memory-bandwidth | 1 |
| [`stratified-resampling`](../ontology/techniques/stratified-resampling.md) | 층화 재표집 | sample-efficiency | 1 |
| [`two-stage-gradient-then-simplex`](../ontology/techniques/two-stage-gradient-then-simplex.md) | SLSQP(기울기) 후 그 해에서 Nelder-Mead(벌점) 다듬기 | ill-conditioning, iteration-count | 1 |
| [`winograd-tile-selection`](../ontology/techniques/winograd-tile-selection.md) | 채널 수·옵션에 따라 Winograd F(2,3)/F(4,3)/F(6,3)·im2col-GEMM·직접 합성곱 선택 | compute-bound, numerical-drift | 1 |

## problem-structure

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`decision-variable-scaling`](../ontology/techniques/decision-variable-scaling.md) | 파라미터를 초기값 크기로 나눈 무차원 공간에서 최적화(diff_step·경계도 같은 공간) | ill-conditioning, iteration-count | 3 |
| [`hoist-invariant-precompute`](../ontology/techniques/hoist-invariant-precompute.md) | 탐색 변수와 무관한 중간량(성분별 차이)을 한 번만 계산해 재사용 | algorithmic-complexity, memory-roundtrip | 3 |
| [`pem-kalman-residual-sysid`](../ontology/techniques/pem-kalman-residual-sysid.md) | 칼만 필터 혁신을 잔차로 쓰는 예측오차법(PEM) | iteration-count, numerical-drift, sample-efficiency | 2 |
| [`symmetry-in-kernel`](../ontology/techniques/symmetry-in-kernel.md) | 지면 효과·대칭을 거울 위치 평가로 처리(대칭 패널을 만들지 않음) | algorithmic-complexity, memory-capacity | 2 |
| [`active-set-species-pruning`](../ontology/techniques/active-set-species-pruning.md) | 몰분율이 임계(-log tolMoles) 아래인 미량종을 반복 중 계에서 제거해 행렬 축소 | algorithmic-complexity, ill-conditioning | 1 |
| [`acv-multifidelity-allocation`](../ontology/techniques/acv-multifidelity-allocation.md) | 근사 제어변량(ACV)·MLMC·MFMC — 모델 비용·공분산으로 고/저충실도 표본 수를 예산 하 분산 최소화로 배분 | sample-efficiency, wallclock-eval-cost | 1 |
| [`agglomerated-multipole-interaction`](../ontology/techniques/agglomerated-multipole-interaction.md) | 격자 응집 계층을 내려가며 충분히 먼 루프는 거친 레벨 하나로 영향 계산(AGMP) | algorithmic-complexity | 1 |
| [`biobjective-sorted-sweep`](../ontology/techniques/biobjective-sorted-sweep.md) | 2목적은 사전식 정렬 후 두 번째 목적 최소값 스윕으로 전선 배정 | algorithmic-complexity | 1 |
| [`block-triangular-decomposition`](../ontology/techniques/block-triangular-decomposition.md) | Dulmage-Mendelsohn·블록 삼각화로 방정식계를 강연결 성분으로 나눠 작은 블록부터 순차 풀이 | algorithmic-complexity, ill-conditioning | 1 |
| [`cholesky-gls-likelihood`](../ontology/techniques/cholesky-gls-likelihood.md) | 상관행렬 촐레스키 한 번 + 삼각 풀이·경제형 QR 로 축약 우도 계산, 조건수 검사 | algorithmic-complexity, ill-conditioning | 1 |
| [`constant-kkt-prefactor`](../ontology/techniques/constant-kkt-prefactor.md) | KKT 행렬이 설계변수와 무관하면 설정 시 한 번 역행렬, 이후 matvec 한 번으로 내부 문제 풀이(뉴턴 0회) | algorithmic-complexity, iteration-count | 1 |
| [`declared-sparse-partials`](../ontology/techniques/declared-sparse-partials.md) | 희소 편미분 패턴(rows/cols) 사전 선언 + 중복 인덱스 제거 | algorithmic-complexity, memory-capacity | 1 |
| [`discrete-kernel-transform`](../ontology/techniques/discrete-kernel-transform.md) | 정수·범주 변수를 커널 안에서 반올림·원핫 변환 | sample-efficiency | 1 |
| [`equation-oriented-simultaneous-solve`](../ontology/techniques/equation-oriented-simultaneous-solve.md) | 중첩 반복 대신 방정식 전체 동시 풀이 | iteration-count, wallclock-eval-cost | 1 |
| [`error-indicator-adaptive-refinement`](../ontology/techniques/error-indicator-adaptive-refinement.md) | 유동 지표 × 셀 길이(V^(1/3))로 세분화 대상 선택 — 계산 자원을 필요한 곳에만 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`exact-hessian-injection-qp`](../ontology/techniques/exact-hessian-injection-qp.md) | 이차 목적·선형 제약이면 라그랑주 헤시안=2W를 직접 넣어 AD 스윕 없이 뉴턴 1회 수렴 | algorithmic-complexity, iteration-count | 1 |
| [`explicit-equality-flags`](../ontology/techniques/explicit-equality-flags.md) | 제약마다 등식 여부 리스트를 솔버에 넘겨 구조 감지 돕기 | developer-time | 1 |
| [`goal-oriented-adjoint-adaptation`](../ontology/techniques/goal-oriented-adjoint-adaptation.md) | 수반(adjoint) 기반 목표 지향 메시 적응(관심 출력 오차에 기여하는 곳만 세분화) | algorithmic-complexity | 1 |
| [`grammar-prior-action-masking`](../ontology/techniques/grammar-prior-action-masking.md) | 물리 단위·길이·중첩·관계 사전을 행동 확률 마스크로 적용해 무효 후보 생성 차단 | sample-efficiency, wallclock-eval-cost | 1 |
| [`graph-coloring-partitions`](../ontology/techniques/graph-coloring-partitions.md) | 같은 물체를 건드리지 않는 제약끼리 파티션(색)으로 묶어 파티션 안은 원자 연산 없이 병렬, 파티션 사이는 순차 | correctness-risk, memory-roundtrip | 1 |
| [`hard-constraint-reparam`](../ontology/techniques/hard-constraint-reparam.md) | 초기·경계조건을 출력 재매개화(u0 + (1-e^{-(t-t0)})·N)로 정확히 만족시켜 조건 손실 제거 | ill-conditioning, sample-efficiency | 1 |
| [`hierarchical-x-correction-imputation`](../ontology/techniques/hierarchical-x-correction-imputation.md) | 계층 설계벡터를 유효값으로 보정하고 비활성 변수 대체해 중복 평가 제거 | wallclock-eval-cost | 1 |
| [`imputation-ratio-encoding-metric`](../ontology/techniques/imputation-ratio-encoding-metric.md) | 설계벡터 낭비율(imputation ratio)·거리 상관으로 인코딩 품질 채점 | iteration-count, sample-efficiency | 1 |
| [`incremental-distance-update`](../ontology/techniques/incremental-distance-update.md) | 지역 탐색에서 바뀐 좌표만으로 거리 행렬 증분 갱신 | algorithmic-complexity | 1 |
| [`integer-epsilon-strict-bound`](../ontology/techniques/integer-epsilon-strict-bound.md) | 정수 목적의 강부등식을 ε=1 로 바꾸고 nadir+1 로 상한 | correctness-risk | 1 |
| [`jacobian-coloring`](../ontology/techniques/jacobian-coloring.md) | 거리-2 그래프 색칠로 희소 야코비안을 색 수만큼의 섭동으로 계산 | algorithmic-complexity | 1 |
| [`kinematic-tree-sparsity`](../ontology/techniques/kinematic-tree-sparsity.md) | 운동학 트리 희소성(부모 배열·서브트리 크기)으로 관성행렬 분해·곱 비용 축소 | algorithmic-complexity | 1 |
| [`kronecker-ssm-factorisation`](../ontology/techniques/kronecker-ssm-factorisation.md) | 상태공간 공분산을 isotropic(스칼라×공유 행렬)·blockdiag(차원별 블록 vmap)·matfree 로 분해 | algorithmic-complexity, memory-capacity | 1 |
| [`ks-constraint-aggregation`](../ontology/techniques/ks-constraint-aggregation.md) | 다수 제약을 오버플로 안전 Kreisselmeier-Steinhauser 매끄러운 최대로 집계 | algorithmic-complexity, ill-conditioning | 1 |
| [`linear-constraint-separation`](../ontology/techniques/linear-constraint-separation.md) | 선형 제약을 사용자 함수에서 빼고 상수 야코비안으로 | wallclock-eval-cost | 1 |
| [`linear-problem-matrix-operator`](../ontology/techniques/linear-problem-matrix-operator.md) | 선형 PDE 는 du/dt=Au+b 를 미리 조립해 MatrixOperator 로(우변 함수 호출 제거) | algorithmic-complexity, python-overhead | 1 |
| [`mass-splitting-reference-count`](../ontology/techniques/mass-splitting-reference-count.md) | 물체가 활성 슬랩 몇 개에 참여하는지 비트맵 popc 로 세어 질량을 나눠(Jacobi식 평균) 병렬 갱신 | correctness-risk, iteration-count | 1 |
| [`min-discrete-dt-as-max-step`](../ontology/techniques/min-discrete-dt-as-max-step.md) | 이산 하위시스템 최소 dt 를 연속 적분기의 max_step 으로 | correctness-risk | 1 |
| [`minimum-snap-linear-solve`](../ontology/techniques/minimum-snap-linear-solve.md) | 구간 다항식(8계수) 경계조건을 선형계 A c = b 하나로 모아 최소 제곱으로 풀이 | algorithmic-complexity | 1 |
| [`multifidelity-sample-allocation`](../ontology/techniques/multifidelity-sample-allocation.md) | 모델 비용·상관으로 충실도별 표본 수를 최적 배분(MFMC 닫힌 꼴) | sample-efficiency, wallclock-eval-cost | 1 |
| [`partition-of-unity-localization`](../ontology/techniques/partition-of-unity-localization.md) | 전역 RBF 보간을 겹치는 지역 클러스터로 분할(분할단위) 후 가중 합성 | algorithmic-complexity, memory-capacity | 1 |
| [`pseudospectral-mission-discretization`](../ontology/techniques/pseudospectral-mission-discretization.md) | 체비쇼프 미분·적분 행렬로 구간 전체를 대수 방정식화 | algorithmic-complexity, iteration-count | 1 |
| [`qr-reorthonormalized-lyapunov`](../ontology/techniques/qr-reorthonormalized-lyapunov.md) | 접선 공간을 매 스텝 QR 로 재직교화하고 R 대각 로그 누적(리아푸노프 스펙트럼) | numerical-drift | 1 |
| [`replicate-global-parameter-per-stage`](../ontology/techniques/replicate-global-parameter-per-stage.md) | 전역 변수(최종 시간 T)를 단계마다 복제하고 T_{k+1}=T_k 등식으로 묶기 | algorithmic-complexity | 1 |
| [`scc-block-nonlinear-solve`](../ontology/techniques/scc-block-nonlinear-solve.md) | 비선형계를 강연결성분(SCC) 블록으로 쪼개 순차 풀이 | algorithmic-complexity, ill-conditioning | 1 |
| [`semilinear-split-codegen`](../ontology/techniques/semilinear-split-codegen.md) | RHS 를 선형 A·x + 2차 xᵀBx + 나머지 C 로 분해해 IMEX/분할 적분기에 넘김 | algorithmic-complexity | 1 |
| [`separable-fft-tridiagonal-poisson`](../ontology/techniques/separable-fft-tridiagonal-poisson.md) | 분리 가능한 Poisson 연산자를 수평 FFT + 수직 3중대각(Thomas, lax.scan)으로 직접 풀이 | ill-conditioning, iteration-count | 1 |
| [`separable-lowrank-covariance`](../ontology/techniques/separable-lowrank-covariance.md) | 대각(sep-CMA)·저랭크(VD/VkD) 공분산으로 선형 시간 | algorithmic-complexity, memory-capacity | 1 |
| [`sequential-variable-split`](../ontology/techniques/sequential-variable-split.md) | 표본 위치는 무작위 시험, 확률 가중만 최적화(순차) vs 공동 최적화 선택 | iteration-count | 1 |
| [`smooth-surrogate-functions`](../ontology/techniques/smooth-surrogate-functions.md) | max/min/abs 를 hardness 조절 softmax 류로 매끈하게 | ill-conditioning, iteration-count | 1 |
| [`sparse-jacobian-wrt`](../ontology/techniques/sparse-jacobian-wrt.md) | 제약별 의존 변수(wrt)와 고정 희소 패턴으로 야코비안 조립 | algorithmic-complexity, memory-capacity | 1 |
| [`sparse-variational-ode-compaction`](../ontology/techniques/sparse-variational-ode-compaction.md) | 상태천이행렬 Φ·B_d·C_d 의 구조적 비영 원소만 변분 방정식에 넣어 적분 | algorithmic-complexity, memory-bandwidth | 1 |
| [`stagewise-variable-ordering-for-structure-detection`](../ontology/techniques/stagewise-variable-ordering-for-structure-detection.md) | 결정변수를 단계 순서(X_k, T_k, U_k)로 끼워 넣어 OCP 블록 구조를 자동 감지시키기 | algorithmic-complexity | 1 |
| [`steady-state-gain-precompute`](../ontology/techniques/steady-state-gain-precompute.md) | 정상상태 칼만 이득을 DARE로 한 번 풀어 고정 이득으로 사용 | algorithmic-complexity | 1 |
| [`structural-tearing-alias-elimination`](../ontology/techniques/structural-tearing-alias-elimination.md) | 구조 변환(별칭 제거·tearing·지표 축소)으로 미지수 수를 줄인 뒤 코드 생성 | algorithmic-complexity, iteration-count | 1 |
| [`structure-exploiting-gpu-modeler`](../ontology/techniques/structure-exploiting-gpu-modeler.md) | 반복되는 지지점 구조를 ExaModels 로 넘겨 모델·AD 시간 단축, MadNLPGPU 로 GPU 풀이 | python-overhead, wallclock-eval-cost | 1 |
| [`svd-identifiability-truncation`](../ontology/techniques/svd-identifiability-truncation.md) | Jacobian SVD 로 조건수·약식별 방향을 찾아 공분산을 잘라내고 경고 | correctness-risk, ill-conditioning | 1 |
| [`symmetric-pair-flux-halving`](../ontology/techniques/symmetric-pair-flux-halving.md) | 대칭 2점 플럭스로 절반만 계산 + 대각 생략 | compute-bound | 1 |
| [`time-resolution-quantization`](../ontology/techniques/time-resolution-quantization.md) | 미래 자원 지도를 60 s 해상도로 양자화 | algorithmic-complexity | 1 |
| [`tlsq-denoising`](../ontology/techniques/tlsq-denoising.md) | 전체 최소제곱(TLSQ) 투영으로 잡음 편향 제거 | numerical-drift | 1 |
| [`tridiagonal-state-parametrization`](../ontology/techniques/tridiagonal-state-parametrization.md) | A 를 삼중대각(modal) 형태로 파라미터화해 변수 수 축소 | algorithmic-complexity, ill-conditioning | 1 |
| [`unit-rhs-superposition`](../ontology/techniques/unit-rhs-superposition.md) | 단위 우변 6개만 풀고 비행 조건마다 선형 결합 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`weak-form-integration-by-parts`](../ontology/techniques/weak-form-integration-by-parts.md) | 시험함수 적분+부분적분으로 미분을 시험함수에 옮겨 잡음 데이터 미분 회피 | numerical-drift, sample-efficiency | 1 |

## gradient-based

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`analytic-gradient-for-scipy`](../ontology/techniques/analytic-gradient-for-scipy.md) | SSE 목적함수의 해석 기울기를 scipy minimize 에 제공 | iteration-count | 1 |
| [`batched-lbfgs-free-constants`](../ontology/techniques/batched-lbfgs-free-constants.md) | 후보 식의 자유 상수를 torch L-BFGS 소수 스텝·초저 허용오차로 맞춤 | iteration-count, wallclock-eval-cost | 1 |
| [`discrete-adjoint-gradient`](../ontology/techniques/discrete-adjoint-gradient.md) | 설계 변수 수와 무관한 비용의 이산 수반 기울기 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`gradient-guided-sampling`](../ontology/techniques/gradient-guided-sampling.md) | 확산 역과정 매 스텝 x0 예측에 제약 에너지 기울기를 적용(분류기 없는 재학습 불필요 조건화) | sample-efficiency | 1 |
| [`lm-unconstrained-first-qp-fallback`](../ontology/techniques/lm-unconstrained-first-qp-fallback.md) | LM 스텝은 촐레스키 무제약 먼저, 경계 위반 때만 웜스타트 QP | iteration-count, wallclock-eval-cost | 1 |
| [`multi-round-lbfgs-resample`](../ontology/techniques/multi-round-lbfgs-resample.md) | L-BFGS 예산을 여러 라운드로 쪼개 라운드마다 배치 재표집·이력 초기화 | iteration-count, memory-capacity | 1 |
| [`multistart-acq-optimization`](../ontology/techniques/multistart-acq-optimization.md) | 무작위 대량 표본 → 상위 시드에서 L-BFGS-B 다중 시작 | algorithmic-complexity, iteration-count | 1 |
| [`nonmonotone-linesearch`](../ontology/techniques/nonmonotone-linesearch.md) | 이동평균 기준 비단조 Armijo 선탐색 + 필터 선탐색 | iteration-count | 1 |
| [`panoc-lbfgs-forward-backward`](../ontology/techniques/panoc-lbfgs-forward-backward.md) | 사영이 쉬운 제약 위에서 전진-후진 고정점 잔차에 L-BFGS 방향 + 선탐색(PANOC) | iteration-count | 1 |
| [`preconditioned-two-loop-center`](../ontology/techniques/preconditioned-two-loop-center.md) | Hessian 대각 전처리는 two-loop 의 중심(H0)에만 적용, 없으면 gamma 스케일 | ill-conditioning, iteration-count | 1 |
| [`reduced-newton-gibbs-minimization`](../ontology/techniques/reduced-newton-gibbs-minimization.md) | Gibbs 최소화를 원소 라그랑주 승수로 축약한 Newton(로그 변수·이완·대칭 linsolve)으로 풀이 | ill-conditioning, iteration-count | 1 |
| [`relative-curvature-guard`](../ontology/techniques/relative-curvature-guard.md) | L-BFGS 쌍 채택을 s·y > eps·\|s\|·\|y\| 상대 기준으로(절대·과격한 cautious 기준 폐기) | iteration-count, numerical-drift | 1 |
| [`screen-then-polish-multistart`](../ontology/techniques/screen-then-polish-multistart.md) | 넓게 표본→싼 목적값만으로 선별→상위 몇 개만 기울기 하강 | iteration-count, wallclock-eval-cost | 1 |
| [`self-scaled-quasi-newton`](../ontology/techniques/self-scaled-quasi-newton.md) | 자가 스케일 BFGS/Broyden(SSBFGS·SSBroyden) 밀집 역헤시안 + strong-Wolfe | ill-conditioning, iteration-count | 1 |
| [`smooth-max-min-approximation`](../ontology/techniques/smooth-max-min-approximation.md) | max/min을 매끄러운 근사로 바꿔 기울기 연속 | iteration-count | 1 |
| [`smooth-penalty-mellowmax`](../ontology/techniques/smooth-penalty-mellowmax.md) | 부등식 제약을 mellowmax로 매끄럽게 활성화하는 선형·이차 벌칙 | ill-conditioning | 1 |
| [`variable-projection-lm`](../ontology/techniques/variable-projection-lm.md) | 변수 투영(VarPro) + Levenberg–Marquardt 로 지수 피팅 | ill-conditioning, iteration-count | 1 |

## gradient-free

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`constant-liar-batch`](../ontology/techniques/constant-liar-batch.md) | Constant Liar 로 비동기 병렬 제안 | wallclock-eval-cost | 1 |
| [`failed-eval-penalty-value`](../ontology/techniques/failed-eval-penalty-value.md) | 실패·발산한 시뮬은 목적값을 큰 값(value_if_failed)으로 두어 진화에서 자연 도태 | correctness-risk, wallclock-eval-cost | 1 |
| [`fisher-information-experiment-design`](../ontology/techniques/fisher-information-experiment-design.md) | Fisher 정보 log det(D-최적)·trace(A-최적)를 차분진화로 최대화해 다음 시험 기동 설계 | sample-efficiency, wallclock-eval-cost | 1 |
| [`global-then-local-optimization`](../ontology/techniques/global-then-local-optimization.md) | 전역(DIRECT-L) 탐색 후 국소(BOBYQA) 다듬기 | iteration-count | 1 |
| [`inertia-schedule-profiles`](../ontology/techniques/inertia-schedule-profiles.md) | PSO 관성 계수 감소 일정(quick/exhaustive 프로파일) | iteration-count | 1 |
| [`interleaved-random-configs`](../ontology/techniques/interleaved-random-configs.md) | 대리모델 제안 사이에 무작위 설정을 확률적으로 끼워 넣기 | sample-efficiency | 1 |
| [`island-model-parallel-evolution`](../ontology/techniques/island-model-parallel-evolution.md) | 비동기 섬 모델 — 섬마다 독립 진화, 토폴로지 따라 이주(병렬성과 다양성을 동시에) | load-imbalance, wallclock-eval-cost | 1 |
| [`mirrored-sampling`](../ontology/techniques/mirrored-sampling.md) | 거울 표본(±z)으로 분산 감소 | sample-efficiency | 1 |
| [`restart-increasing-population`](../ontology/techniques/restart-increasing-population.md) | IPOP/BIPOP 재시작(인구 2배씩) | iteration-count | 1 |
| [`speculative-parallel-eval-cancel`](../ontology/techniques/speculative-parallel-eval-cancel.md) | 후보점 투기적 병렬 평가 + 불필요분 취소 + 값 캐시 | wallclock-eval-cost | 1 |

## multi-objective

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`ensemble-acq-pareto-batch`](../ontology/techniques/ensemble-acq-pareto-batch.md) | 여러 획득함수를 다목적으로 두고 파레토에서 배치 제안 | wallclock-eval-cost | 1 |
| [`nsga2-dedup-front-cap`](../ontology/techniques/nsga2-dedup-front-cap.md) | NSGA-II 에서 설계벡터 중복 제거 후 정렬 + 1전선 점유 상한(기본 0.5 N_pop)으로 다양성 붕괴 방지 | sample-efficiency | 1 |
| [`tolerance-dominance-filter`](../ontology/techniques/tolerance-dominance-filter.md) | atol 기반 지배 판정·정렬로 사실상 같은 해 제거 | correctness-risk, numerical-drift | 1 |

## surrogate-optimization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`candidate-subsampling-acquisition`](../ontology/techniques/candidate-subsampling-acquisition.md) | SMBO 획득함수는 전체 격자 대신 표본 후보(기본 random 1,000,000, max_sample_size)에서만 최대화 | algorithmic-complexity | 1 |
| [`cost-aware-adaptive-refinement`](../ontology/techniques/cost-aware-adaptive-refinement.md) | 희소격자 적응 세분 우선순위 = 잉여(surplus)/점당 비용 | wallclock-eval-cost | 1 |
| [`hidden-constraint-pov`](../ontology/techniques/hidden-constraint-pov.md) | 실패 평가(숨은 제약)를 분류기로 예측해 유효 확률로 획득 제약 | sample-efficiency, wallclock-eval-cost | 1 |
| [`log-scaled-cost-transform`](../ontology/techniques/log-scaled-cost-transform.md) | 비용을 [0,1] 선형 스케일 후 로그 변환해 대리모델 학습 | ill-conditioning | 1 |
| [`multi-fidelity-kriging`](../ontology/techniques/multi-fidelity-kriging.md) | 저충실도 표본 다수 + 고충실도 소수로 자기회귀 다충실도 크리깅(MFK) | sample-efficiency, wallclock-eval-cost | 1 |
| [`space-filling-initial-design`](../ontology/techniques/space-filling-initial-design.md) | 대리모델·탐색 초기점을 maximin LHS 로, 기존 점 회피 증분 설계 | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-archive-cap-clustering`](../ontology/techniques/surrogate-archive-cap-clustering.md) | O(n³) 대리모델 적합을 막기 위해 아카이브를 LHS 중심 군집으로 n_max_doe 개만 사용 | algorithmic-complexity, wallclock-eval-cost | 1 |
| [`surrogate-assisted-infill`](../ontology/techniques/surrogate-assisted-infill.md) | 진짜 평가 전에 대리모델 위에서 alpha 토너먼트·beta 세대 선행 탐색 | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-inner-generations`](../ontology/techniques/surrogate-inner-generations.md) | 대리 신경망 위에서 여러 세대를 먼저 진화시킨 뒤 실제 평가는 한 번만(NSGA-III ML) | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-rank-gate`](../ontology/techniques/surrogate-rank-gate.md) | 2차 대리모델 + Kendall τ 검사로 실제 평가 수 줄이기(lq-CMA-ES) | sample-efficiency, wallclock-eval-cost | 1 |
| [`surrogate-retrain-amortization`](../ontology/techniques/surrogate-retrain-amortization.md) | 대리모델 재학습을 N개 제안마다 한 번 | algorithmic-complexity | 1 |
| [`weak-greedy-error-estimator`](../ontology/techniques/weak-greedy-error-estimator.md) | 값싼 오차추정기로 훈련 집합 최대 오차 파라미터를 골라 기저 확장 | sample-efficiency, wallclock-eval-cost | 1 |

## hyperparameter-optimization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`amortize-model-selection`](../ontology/techniques/amortize-model-selection.md) | 모델 선택(교차검증 격자)은 끄거나 k 세대마다만 | wallclock-eval-cost | 1 |
| [`multi-fidelity-successive-halving`](../ontology/techniques/multi-fidelity-successive-halving.md) | 연속 반감(SH)·Hyperband로 적은 예산에서 대부분 탈락 | sample-efficiency, wallclock-eval-cost | 1 |
| [`population-based-training`](../ontology/techniques/population-based-training.md) | ray tune PBT 로 Dyna 학습 하이퍼파라미터를 학습 중 탐색 | wallclock-eval-cost | 1 |
| [`racing-intensification`](../ontology/techniques/racing-intensification.md) | 경주(racing) — 도전자를 N=1,2,4… 인스턴스/시드로 두 배씩 늘리며 incumbent와 비교 | measurement-error, wallclock-eval-cost | 1 |
| [`warm-start-hpo-from-previous-trials`](../ontology/techniques/warm-start-hpo-from-previous-trials.md) | 이전 시도들을 CMA-ES 표본기에 넣어 HPO 재개(warm start) | sample-efficiency, wallclock-eval-cost | 1 |

## warm-start-continuation

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`solver-warm-start`](../ontology/techniques/solver-warm-start.md) | 장벽 초기값 mu_init 을 낮춰 좋은 초기 추정에서 출발 | iteration-count, tail-latency | 5 |
| [`shifted-warm-start-mpc`](../ontology/techniques/shifted-warm-start-mpc.md) | 이전 해를 한 칸 밀어 다음 MPC 풀이 초기값으로 | iteration-count, tail-latency | 3 |
| [`neighbor-solution-warm-start`](../ontology/techniques/neighbor-solution-warm-start.md) | 이전 탐색 데이터(DataFrame)로 캐시·SMBO 학습 데이터를 웜스타트 | iteration-count, sample-efficiency | 2 |
| [`warm-start-iterative-solve`](../ontology/techniques/warm-start-iterative-solve.md) | 반복 압력 풀이를 직전 해로 warm start, 허용오차·초기값엔 기울기 차단 | iteration-count | 2 |
| [`adaptive-step-continuation`](../ontology/techniques/adaptive-step-continuation.md) | 갱신 크기 기반 적응 Δt·파라미터 임베딩(성공 ×1.2, 실패 ×0.5), Newton 감쇠 1.0에서 ×1.2 성장 | ill-conditioning, iteration-count | 1 |
| [`analytic-initial-guess`](../ontology/techniques/analytic-initial-guess.md) | 진공(무항력) 해석해로 초기값 → LM 소수 반복 | iteration-count | 1 |
| [`arc-length-continuation`](../ontology/techniques/arc-length-continuation.md) | 원통형/지라섹 호장 연속법 + 판별식 음수 시 호장 반감 | correctness-risk, iteration-count | 1 |
| [`bagging-warm-start-parallel`](../ontology/techniques/bagging-warm-start-parallel.md) | BOP-DMD 부트스트랩 시도를 초기 해로 warm start, Dask 로 병렬 | iteration-count, wallclock-eval-cost | 1 |
| [`coarse-solve-then-refine-restart`](../ontology/techniques/coarse-solve-then-refine-restart.md) | 거친 메시 1차 풀이 → 장(field) 매핑 → 세분화 → 재스냅 후 2차 풀이 | iteration-count, wallclock-eval-cost | 1 |
| [`complexity-continuation-schedule`](../ontology/techniques/complexity-continuation-schedule.md) | 메시 복잡도를 단계별로 고정→점진 전이(2배)하는 연속법 일정 | correctness-risk, iteration-count | 1 |
| [`dynamically-consistent-cold-guess`](../ontology/techniques/dynamically-consistent-cold-guess.md) | 냉시작 추정은 직선 보간보다 '제자리 정지'(동역학적으로 일관된) 궤적 | correctness-risk, iteration-count | 1 |
| [`feasibility-driven-multiple-shooting`](../ontology/techniques/feasibility-driven-multiple-shooting.md) | 다중 사격 갭을 남긴 채 시작해 선탐색으로 갭과 비용을 함께 줄이는 FDDP(+ 스레드 수 기반 하이브리드 사격 구간) | ill-conditioning, iteration-count | 1 |
| [`first-step-normalization`](../ontology/techniques/first-step-normalization.md) | 곡률 정보 없는 첫 스텝은 1/\|d\|, 이후는 alpha=1 로 시작 | iteration-count, wallclock-eval-cost | 1 |
| [`freeze-variables-as-parameters`](../ontology/techniques/freeze-variables-as-parameters.md) | 변수 범주 동결을 파라미터로 — 재구성 없이 값만 교체 | developer-time, recompilation | 1 |
| [`history-hotstart-replay`](../ontology/techniques/history-hotstart-replay.md) | 이력 파일로 핫스타트 — 이전 실행의 평가를 순서대로 재생 | wallclock-eval-cost | 1 |
| [`hotstart-coldstart-freshstart-api`](../ontology/techniques/hotstart-coldstart-freshstart-api.md) | 생성 C API 에 hotstart/coldstart/freshstart 세 가지 초기화 경로 | iteration-count | 1 |
| [`incremental-persistent-update`](../ontology/techniques/incremental-persistent-update.md) | 영속 솔버 인터페이스가 추가·삭제·변경된 제약/변수/파라미터만 솔버에 반영(검사 항목별 끄기 옵션) | serialization, wallclock-eval-cost | 1 |
| [`lagged-term-extrapolation`](../ontology/techniques/lagged-term-extrapolation.md) | 과도 해석에서 플럭스·점성 등 지연 항을 CN 이면 이전 두 스텝에서 외삽해 비선형 반복 대신 사용 | iteration-count | 1 |
| [`lhs-initial-guess-screening`](../ontology/techniques/lhs-initial-guess-screening.md) | 라틴 하이퍼큐브 표본 중 잔차가 가장 작은 것을 초기값으로 | correctness-risk, iteration-count | 1 |
| [`load-continuation-step-halving`](../ontology/techniques/load-continuation-step-halving.md) | 하중 계수 σ를 0→1로 올리는 연속법, 수렴 실패 시 스텝 반감·이전 상태 복원, 최소 스텝에서 정지 | correctness-risk, iteration-count | 1 |
| [`miqp-warm-start`](../ontology/techniques/miqp-warm-start.md) | 혼합정수 최적 부분집합 선택(MIOSR)을 이전 계수로 웜스타트 | iteration-count | 1 |
| [`ml-warm-start-solver`](../ontology/techniques/ml-warm-start-solver.md) | ML 대리모델 예측을 포텐셜 유동과 섞어 고충실도 솔버 초기값으로(하이브리드 초기화) | iteration-count | 1 |
| [`multistart-lhs-hyperparam`](../ontology/techniques/multistart-lhs-hyperparam.md) | 하이퍼파라미터 최적화를 LHS 다중 시작(n_start)·실패 시 최고 기록 복귀 | iteration-count | 1 |
| [`nearest-solution-warm-start`](../ontology/techniques/nearest-solution-warm-start.md) | 가장 가까운 이미 푼 운전점의 해를 초기값으로 | iteration-count | 1 |
| [`param-sweep-warm-start`](../ontology/techniques/param-sweep-warm-start.md) | 파라미터 스윕에서 직전 해로 다음 풀이 웜스타트(연속법) | iteration-count | 1 |
| [`persistent-backend-parameter-update`](../ontology/techniques/persistent-backend-parameter-update.md) | 재풀이 시 모델·솔버를 재구성하지 않고 MOI.Parameter 값만 갱신(지속 백엔드) | recompilation, wallclock-eval-cost | 1 |
| [`persistent-subproblem-modify-rhs`](../ontology/techniques/persistent-subproblem-modify-rhs.md) | 부분문제 제약을 한 번만 추가하고 우변만 바꿔 재사용 | iteration-count, wallclock-eval-cost | 1 |
| [`picard-then-newton`](../ontology/techniques/picard-then-newton.md) | Picard 몇 번 후 Newton 으로 전환 + 완화 계수 스케줄 | ill-conditioning, iteration-count | 1 |
| [`preconditioner-reuse-rebuild-threshold`](../ontology/techniques/preconditioner-reuse-rebuild-threshold.md) | AMG 계층을 재사용하다 반복 수가 문턱을 넘으면 재구축 | algorithmic-complexity, iteration-count | 1 |
| [`quasi-newton-coupling-reuse`](../ontology/techniques/quasi-newton-coupling-reuse.md) | 고정점 결합 반복을 IQN-ILS 준뉴턴 + 과거 시간창 열 재사용 + QR 필터로 가속 | ill-conditioning, iteration-count | 1 |
| [`search-direction-heuristic`](../ontology/techniques/search-direction-heuristic.md) | 운전 조건(Vx, Vy 부호)에 따라 사분면 탐색 순서·괄호 탐색 방향을 바꿔 첫 사분면에서 근을 찾게 함 | iteration-count | 1 |
| [`skip-rebuild-when-unchanged`](../ontology/techniques/skip-rebuild-when-unchanged.md) | 메쉬 불변·위상 유지 스텝은 재구축 생략, 셋업 재사용 | algorithmic-complexity | 1 |
| [`solver-cache-reinit`](../ontology/techniques/solver-cache-reinit.md) | init으로 만든 솔버 캐시를 reinit!(u0, p, 경계)로 재사용해 반복 풀이·웜스타트 | iteration-count, python-overhead | 1 |
| [`solver-warm-start-reuse`](../ontology/techniques/solver-warm-start-reuse.md) | 연속 운용점 사이 경계층 해를 이어 쓰고 필요할 때만 재초기화 | iteration-count | 1 |
| [`subspace-warm-start-pem`](../ontology/techniques/subspace-warm-start-pem.md) | 부분공간 식별(N4SID) 해를 PEM 비선형 최적화 초기값으로 | ill-conditioning, iteration-count | 1 |
| [`time-window-marching`](../ontology/techniques/time-window-marching.md) | 시간 영역을 창으로 나눠 순차 학습, 앞 창 끝 예측을 다음 창 초기조건으로 | ill-conditioning, iteration-count | 1 |
| [`warm-start-from-previous-solution`](../ontology/techniques/warm-start-from-previous-solution.md) | 이전 해를 다음 풀이 시작값으로(warmstart_backend_start_values) | iteration-count | 1 |

## convergence-control

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`objective-based-convergence`](../ontology/techniques/objective-based-convergence.md) | 힘 잔차·변위 증분·반복 상한 3중 수렴 판정 | iteration-count, wallclock-eval-cost | 6 |
| [`optimal-hard-threshold-rank`](../ontology/techniques/optimal-hard-threshold-rank.md) | SVHT(Gavish–Donoho)로 SVD 랭크 자동 결정 | algorithmic-complexity | 2 |
| [`polar-express-per-iteration-coefficients`](../ontology/techniques/polar-express-per-iteration-coefficients.md) | 반복마다 다른 최적 다항 계수(Polar Express)로 같은 반복 수에서 더 정확한 직교화 | iteration-count | 2 |
| [`acceptance-ratio-trust-region-autotune`](../ontology/techniques/acceptance-ratio-trust-region-autotune.md) | 실제/예측 감소 비율 4구간으로 근접(trust-region) 가중치를 순수 함수로 자동 조정 | iteration-count | 1 |
| [`adaptive-penalty-update`](../ontology/techniques/adaptive-penalty-update.md) | ADMM 벌점 rho를 스펙트럼(최대·최소 고유값)/OSQP/선형 규칙으로 적응 갱신 | ill-conditioning, iteration-count | 1 |
| [`adaptive-proposal-scaling`](../ontology/techniques/adaptive-proposal-scaling.md) | 수락률에 따라 제안 공분산 자동 조정 | sample-efficiency | 1 |
| [`adaptive-tempering-ess-bisection`](../ontology/techniques/adaptive-tempering-ess-bisection.md) | ESS 목표로 다음 템퍼링 지수를 이분법 선택 | iteration-count, sample-efficiency | 1 |
| [`alm-penalty-tolerance-schedule`](../ontology/techniques/alm-penalty-tolerance-schedule.md) | 증강 라그랑지안/페널티 외부 루프 — 페널티 ×5 증가, 내부 허용오차 ε←max(ε, βε) 점진 강화 | iteration-count | 1 |
| [`anderson-acceleration`](../ontology/techniques/anderson-acceleration.md) | 고정점 반복(ADMM)에 Anderson 가속 + 악화 시 이력 리셋 안전장치 | iteration-count | 1 |
| [`bcl-tolerance-schedule`](../ontology/techniques/bcl-tolerance-schedule.md) | 증강 라그랑지안 외부 루프의 BCL식 허용오차·벌점 스케줄 | iteration-count | 1 |
| [`bounded-search-budget`](../ontology/techniques/bounded-search-budget.md) | 한 주기 검사 작업 수·시간 상한(bf_max_job_test=500, bf_max_time) | algorithmic-complexity, tail-latency | 1 |
| [`converged-quantity-triggered-refinement`](../ontology/techniques/converged-quantity-triggered-refinement.md) | 관심 출력(CD·CL 등)이 직전 2단계 대비 상대 1 % 안에 들면 다음 해상도로(최대 단계 수 상한) | iteration-count, wallclock-eval-cost | 1 |
| [`defect-and-change-tolerance`](../ontology/techniques/defect-and-change-tolerance.md) | 잔차·해 변화 두 기준 동시 종료 판정 | iteration-count | 1 |
| [`design-variable-scaling`](../ontology/techniques/design-variable-scaling.md) | 변수·제약·목적 스케일링으로 조건수 개선 | ill-conditioning, iteration-count | 1 |
| [`embedded-rk-fsal-dense`](../ontology/techniques/embedded-rk-fsal-dense.md) | Dormand–Prince 임베디드 오차 + FSAL + 조밀 출력 | iteration-count, wallclock-eval-cost | 1 |
| [`eval-budget-domain-error`](../ontology/techniques/eval-budget-domain-error.md) | 평가 예산·정의역 오류를 명시적 예외로 처리 | correctness-risk, wallclock-eval-cost | 1 |
| [`event-root-finding`](../ontology/techniques/event-root-finding.md) | 이벤트 함수 부호 변화 감지 후 brentq 로 정확한 불연속 시점 탐색 | correctness-risk | 1 |
| [`exploration-decay-schedule`](../ontology/techniques/exploration-decay-schedule.md) | UCB kappa·EI xi 탐색 계수 감쇠 | sample-efficiency | 1 |
| [`extreme-barrier-failed`](../ontology/techniques/extreme-barrier-failed.md) | 실패 평가에 극단값 장벽 대입 | correctness-risk | 1 |
| [`fp32-noise-aware-tolerance`](../ontology/techniques/fp32-noise-aware-tolerance.md) | f32 잡음 바닥(_ALPHA_NOISE_EPS·\|q1\|)을 수렴·수락 허용오차 하한으로 | iteration-count, numerical-drift | 1 |
| [`gram-prescale-skip-iteration`](../ontology/techniques/gram-prescale-skip-iteration.md) | Gram 행렬 행 노름(AOL)으로 사전 스케일하고 그 Gram 을 첫 반복에 재사용해 5회→4회 | compute-bound, iteration-count | 1 |
| [`hp-mesh-refinement`](../ontology/techniques/hp-mesh-refinement.md) | 구간 중점 잔차 기반 hp 적응 격자 세분 (직교 배치) | iteration-count | 1 |
| [`infeasible-as-inf-objective`](../ontology/techniques/infeasible-as-inf-objective.md) | 불가능한 후보는 예외 대신 무한대 목적값으로 점수화 | correctness-risk | 1 |
| [`jacobian-column-equilibration`](../ontology/techniques/jacobian-column-equilibration.md) | 야코비안 열 노름으로 수치 좌표 평형화(단조 감소 계수) | ill-conditioning, iteration-count | 1 |
| [`jacobian-update-skipping`](../ontology/techniques/jacobian-update-skipping.md) | 수렴률(이전/현재 잔차)이 임계 이상이면 구조·공력 야코비안 갱신을 따로 생략하는 Newton chord | iteration-count, wallclock-eval-cost | 1 |
| [`layered-termination-criteria`](../ontology/techniques/layered-termination-criteria.md) | 다중 종료 조건(tolfun·tolx·정체·조건수·발산·timeout) | iteration-count, wallclock-eval-cost | 1 |
| [`levenberg-regularization-schedule`](../ontology/techniques/levenberg-regularization-schedule.md) | 정규화 μ를 스텝 길이에 따라 ×10 증가 / ÷5 감소 | ill-conditioning, iteration-count | 1 |
| [`limit-solve-time`](../ontology/techniques/limit-solve-time.md) | 솔버 최대 시간을 샘플 주기 Ts 로 제한 | tail-latency | 1 |
| [`lipschitz-backtracking-step`](../ontology/techniques/lipschitz-backtracking-step.md) | 국소 Lipschitz 추정으로 초기 γ, 하강 조건 위반 시 L×2·γ÷2 백트래킹 | ill-conditioning, iteration-count | 1 |
| [`multi-criteria-adaptive-dt`](../ontology/techniques/multi-criteria-adaptive-dt.md) | 물리 한계 여러 개의 최솟값으로 dt 고르기 | iteration-count, numerical-drift | 1 |
| [`multi-solver-multi-guess-fallback`](../ontology/techniques/multi-solver-multi-guess-fallback.md) | 초기값 여러 개 x 풀이기 여러 개 순차 재시도 | correctness-risk, iteration-count | 1 |
| [`nonfinite-guard-early-return`](../ontology/techniques/nonfinite-guard-early-return.md) | NaN/Inf 에 도달하면 마지막 유한 상태 반환해 무한 반복 방지 | correctness-risk, iteration-count | 1 |
| [`partial-convergence-acceptance`](../ontology/techniques/partial-convergence-acceptance.md) | 최대 반복에서 잔차 대부분이 공력 상태에 있으면 부분 수렴으로 인정하고 진행(선택) | tail-latency | 1 |
| [`perturbed-retry-on-nonconvergence`](../ontology/techniques/perturbed-retry-on-nonconvergence.md) | 미수렴 점을 Re 1% 낮춰 재시도, 이상치 검출 | correctness-risk, iteration-count | 1 |
| [`physical-sanity-early-abort`](../ontology/techniques/physical-sanity-early-abort.md) | 최대 속도가 자유류의 10배를 넘으면 비물리 해로 판정(시작 과도 구간 이후에만) | correctness-risk, wallclock-eval-cost | 1 |
| [`pi-step-controller`](../ontology/techniques/pi-step-controller.md) | PI/PID 스텝 크기 제어(직전 오차 기억, 차수로 지수 스케일) | iteration-count | 1 |
| [`pi-step-controller-learned-dtmax`](../ontology/techniques/pi-step-controller-learned-dtmax.md) | PI 오차 제어 + 거부 이력으로 안정 dt 상한을 학습(탐침·후퇴) | iteration-count, wallclock-eval-cost | 1 |
| [`pi-stepsize-controller`](../ontology/techniques/pi-stepsize-controller.md) | 시간 클리핑 PI 스텝 크기 제어기(safety 0.95, factor 0.2~10, 지수 0.3/0.4) | iteration-count | 1 |
| [`pid-adaptive-dt`](../ontology/techniques/pid-adaptive-dt.md) | 발산 오차 기반 PID 시간 간격 제어 + 비유한 시 dt 절반(lax.cond) | iteration-count, numerical-drift | 1 |
| [`precision-aware-tolerance`](../ontology/techniques/precision-aware-tolerance.md) | float32 반복해의 잔차 바닥을 고려한 허용오차·정체 판정 | iteration-count, numerical-drift | 1 |
| [`rank-revealing-pivot-threshold`](../ontology/techniques/rank-revealing-pivot-threshold.md) | 피벗 QR 의 수치 랭크 판정을 1e-6×최대피벗으로 엄격히 | correctness-risk, ill-conditioning | 1 |
| [`sequential-domain-reduction`](../ontology/techniques/sequential-domain-reduction.md) | 진동·이동 감지로 탐색 범위 순차 축소(SDR) | iteration-count | 1 |
| [`sliding-window-termination`](../ontology/techniques/sliding-window-termination.md) | x·f·제약위반 변화량을 기간(period) 동안 관찰하는 견고한 종료 | iteration-count | 1 |
| [`time-budget-propagation`](../ontology/techniques/time-budget-propagation.md) | 남은 시간 예산을 내부 솔버에 전달 | tail-latency, wallclock-eval-cost | 1 |
| [`two-tier-event-dt`](../ontology/techniques/two-tier-event-dt.md) | 임계 사건 근접 구간에서만 세밀 시간스텝(dt_fine)으로 전환 | numerical-drift, wallclock-eval-cost | 1 |
| [`unbias-refit`](../ontology/techniques/unbias-refit.md) | 지지집합 확정 후 비정칙화 최소제곱으로 계수 편향 제거 | numerical-drift | 1 |
| [`variable-scale-log-transform`](../ontology/techniques/variable-scale-log-transform.md) | 변수 스케일 지정 + 양수 변수 로그 변환 | ill-conditioning, iteration-count | 1 |
| [`wallclock-budget-schedule`](../ontology/techniques/wallclock-budget-schedule.md) | 남은 시간 예산에 맞춰 단계 크기 키우기 | wallclock-eval-cost | 1 |

## kernel-fusion

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`epilogue-fusion`](../ontology/techniques/epilogue-fusion.md) | 에필로그 융합 — 누산기 레지스터에서 바로 스케일·바이어스·활성화·보조 출력(EVT 비지터 트리) | launch-overhead, memory-bandwidth, memory-roundtrip | 4 |
| [`fused-cross-entropy`](../ontology/techniques/fused-cross-entropy.md) | 온라인 softmax로 최대·합을 한 번에 구하고 손실과 dlogits를 같은 커널에서 써서 정규화된 확률 텐서를 만들지 않음 | activation-memory, memory-bandwidth, memory-roundtrip | 2 |
| [`chunked-lm-head-logprob`](../ontology/techniques/chunked-lm-head-logprob.md) | 은닉→어휘 투영을 어휘 타일별로 하며 온라인 logsumexp 통계만 누적(전체 로짓 미생성) | activation-memory, memory-bandwidth | 1 |
| [`chunked-vocab-logsumexp`](../ontology/techniques/chunked-vocab-logsumexp.md) | 큰 어휘 교차 엔트로피를 어휘 청크별 logsumexp 후 재축약 | activation-memory, memory-bandwidth, register-pressure | 1 |
| [`cost-model-priority-fusion`](../ontology/techniques/cost-model-priority-fusion.md) | 생산자를 모든 소비자에 융합했을 때 절약되는 예상 실행시간(unfused-fused)을 우선순위로 탐욕 융합, 이웃 우선순위 동적 갱신 | launch-overhead, memory-bandwidth, memory-roundtrip | 1 |
| [`custom-kernel-dsl`](../ontology/techniques/custom-kernel-dsl.md) | Pallas 로 블록 단위 사용자 커널(+비용 추정) | launch-overhead, memory-roundtrip | 1 |
| [`device-side-channel-primitives`](../ontology/techniques/device-side-channel-primitives.md) | 통신 연결을 장치 핸들로 커널에 넘겨 put/signal/wait 을 커널 안에서 호출(계산·통신 한 커널) | communication, host-sync, launch-overhead | 1 |
| [`elementwise-chain-fusion`](../ontology/techniques/elementwise-chain-fusion.md) | 배열 연산 사슬을 하나의 GPU 셰이더(WGSL)로 융합, 리덕션·matmul 경계에서 끊기 | launch-overhead, memory-roundtrip | 1 |
| [`epilogue-quantize-dual-layout`](../ontology/techniques/epilogue-quantize-dual-layout.md) | 다음 GEMM이 필요로 하는 FP8 피연산자(행 우선 + 전치)를 레지스터에 타일이 있을 때 에필로그에서 바로 써서 별도 양자화·전치 패스 제거 | memory-bandwidth, memory-roundtrip | 1 |
| [`fold-norm-into-linear`](../ontology/techniques/fold-norm-into-linear.md) | 정규화층의 채널 스케일(·편향)을 바로 뒤 Linear 가중치에 접어 넣어 실행 연산 제거 | memory-roundtrip, numerical-drift | 1 |
| [`fuse-reset-into-kernel`](../ontology/techniques/fuse-reset-into-kernel.md) | du 0 초기화 커널을 없애고 볼륨 커널이 직접 쓰기(set) | launch-overhead, memory-roundtrip | 1 |
| [`fused-allreduce-norm-quant`](../ontology/techniques/fused-allreduce-norm-quant.md) | all-reduce + 잔차 더하기 + RMSNorm + FP8/FP4 양자화를 한 커널로 | launch-overhead, memory-roundtrip | 1 |
| [`fused-lora-autograd`](../ontology/techniques/fused-lora-autograd.md) | LoRA MLP/QKV 블록 순·역전파를 손으로 유도한 autograd.Function 하나로 융합 | activation-memory, memory-roundtrip, python-overhead | 1 |
| [`fused-moe-grouped-gemm-permute`](../ontology/techniques/fused-moe-grouped-gemm-permute.md) | MoE 전문가 루프를 grouped GEMM 한 커널로, 토큰 재배치를 프롤로그·에필로그에 융합 | launch-overhead, load-imbalance, memory-roundtrip | 1 |
| [`fusion-by-saved-bytes`](../ontology/techniques/fusion-by-saved-bytes.md) | 생산자-소비자·형제 노드 융합을 절약되는 메모리 접근 바이트 점수 순으로 탐욕 결합 | launch-overhead, memory-bandwidth, memory-roundtrip | 1 |
| [`generated-term-fusion`](../ontology/techniques/generated-term-fusion.md) | 방정식 항 튜플(시간+대류+확산…)을 생성 함수로 컴파일 타임에 펼쳐 셀당 커널 하나로 조립 | launch-overhead, memory-roundtrip | 1 |
| [`horizontal-fusion-small-kernels`](../ontology/techniques/horizontal-fusion-small-kernels.md) | 서로 독립인 작은 커널 여러 개(옵티마이저 갱신 등)를 하나로 묶어 발사 오버헤드 제거(인자 수 상한) | launch-overhead | 1 |
| [`kernel-fusion-pattern-rewrite`](../ontology/techniques/kernel-fusion-pattern-rewrite.md) | 그래프 패턴 매칭으로 Conv+BatchNorm 가중치 접기, 활성화·MatMul+Add·Sigmoid*Mul 융합 | memory-roundtrip | 1 |
| [`mingru-fused-scan`](../ontology/techniques/mingru-fused-scan.md) | minGRU 게이트·하이웨이·리셋을 융합한 순방향/역방향 스캔 커널(타일 공유메모리 변형 포함) | launch-overhead, memory-roundtrip | 1 |
| [`multi-tensor-fused-optimizer-step`](../ontology/techniques/multi-tensor-fused-optimizer-step.md) | 스칼라 파라미터 업데이트를 multi-tensor-apply 융합 커널(_fused_adamw_) 하나로 | launch-overhead, memory-roundtrip | 1 |
| [`triton-gae-kernel`](../ontology/techniques/triton-gae-kernel.md) | (env, value) 쌍마다 Triton 프로그램 하나가 지평선을 커널 안에서 역방향 스캔 | launch-overhead, python-overhead | 1 |
| [`wgrad-accumulate-into-main-grad`](../ontology/techniques/wgrad-accumulate-into-main-grad.md) | 기울기 누적 융합 — wgrad GEMM이 FP32 main_grad 버퍼에 바로 누적(beta=1), 별도 grad 텐서·덧셈 커널 없음 | memory-capacity, memory-roundtrip | 1 |

## attention-kernels

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`gqa-head-packing-mma`](../ontology/techniques/gqa-head-packing-mma.md) | 디코드 어텐션에서 K/V 헤드 하나를 공유하는 Q 헤드 묶음(GQA 그룹)을 MMA 의 M 축으로 쌓아 텐서코어 사용 | memory-bandwidth, tensor-core-underuse | 1 |
| [`online-softmax-flash-tiling`](../ontology/techniques/online-softmax-flash-tiling.md) | 온라인 softmax(행 최대·합 누적 재스케일) 로 QK^T 를 HBM 에 쓰지 않는 타일 어텐션, exp2+log2e 스케일 | activation-memory, memory-bandwidth, memory-roundtrip | 1 |
| [`split-kv-multiblock-decode`](../ontology/techniques/split-kv-multiblock-decode.md) | 긴 KV 를 여러 CTA 가 나눠 부분 softmax(max, sum)를 만들고 마지막에 병합(멀티블록·flash-decoding) | latency-bound, low-occupancy | 1 |

## tensor-cores

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`symmetric-gram-half-compute`](../ontology/techniques/symmetric-gram-half-compute.md) | X·Xᵀ 같은 대칭 결과는 대각선 한쪽 타일만 계산하고 전치해 거울 저장 | compute-bound | 2 |
| [`fused-dequant-mma-gemm`](../ontology/techniques/fused-dequant-mma-gemm.md) | 4비트 가중치를 공유메모리 타일 적재 중에 역양자화, ldmatrix + mma.sync m16n8k16 이중 버퍼 GEMM | memory-bandwidth, memory-roundtrip, tensor-core-underuse | 1 |
| [`symmetric-gram-triangle-gemm`](../ontology/techniques/symmetric-gram-triangle-gemm.md) | X·Xᵀ 같은 대칭 출력은 대각선 위 타일만 계산하고 레지스터 타일을 전치 저장으로 아래 삼각형 채움(GEMM 일 절반) | compute-bound | 1 |
| [`tensor-core-mma-fragments`](../ontology/techniques/tensor-core-mma-fragments.md) | ldmatrix(LDSM) 로 공유메모리→레지스터 조각 적재 후 mma.sync(16x8x16) | instruction-throughput, tensor-core-underuse | 1 |
| [`w4a4-int4-tensorcore-gemm`](../ontology/techniques/w4a4-int4-tensorcore-gemm.md) | 활성을 실행 중 토큰별 대칭 INT4 로 양자화·니블 패킹 후 CUTLASS int4b_t 텐서코어 GEMM(INT32 누적) + 행·열 스케일 역양자화 | compute-bound, memory-bandwidth | 1 |
| [`wgmma-async-warpgroup-mma`](../ontology/techniques/wgmma-async-warpgroup-mma.md) | Hopper wgmma — 128스레드 워프그룹이 smem 기술자로 비동기 MMA, commit/wait 로 겹치기 | register-pressure, tensor-core-underuse | 1 |

## simd-intrinsics

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`register-blocked-microkernel`](../ontology/techniques/register-blocked-microkernel.md) | 누산기로 벡터 레지스터 파일을 거의 다 채우는 MRxNR 마이크로커널(외적형 lane FMA) | cache-miss, compute-bound, instruction-throughput, memory-bandwidth, register-pressure | 3 |
| [`chunked-aosoa-autovec`](../ontology/techniques/chunked-aosoa-autovec.md) | 고정 폭(8) 청크 배열(AoSoA) + 패딩으로 컴파일러 자동 벡터화 유도 | instruction-throughput, memory-bandwidth | 1 |
| [`inorder-dual-issue-scheduling`](../ontology/techniques/inorder-dual-issue-scheduling.md) | 인오더 코어(Cortex-A53/A55)용 64비트 분할 로드·FMLA 교차 배치 | instruction-throughput, latency-bound | 1 |
| [`isa-feature-tiered-kernels`](../ontology/techniques/isa-feature-tiered-kernels.md) | 연산자마다 순수 C·DSP·MVE(·SME) 판을 두고 컴파일/실행 시 ISA 기능으로 선택 | developer-time, instruction-throughput | 1 |
| [`ispc-simd-kernels`](../ontology/techniques/ispc-simd-kernels.md) | ISPC 로 CPU SIMD 커널 작성(uniform/varying 오버로드) | instruction-throughput | 1 |
| [`lut-based-lowbit-gemv`](../ontology/techniques/lut-based-lowbit-gemv.md) | 입력 묶음 x 모든 코드북 항목 내적을 먼저 표(LUT)로 계산하고 출력은 코드로 표를 찾아 더하기만(CPU) | compute-bound, memory-bandwidth | 1 |
| [`overlapping-tail-copy`](../ontology/techniques/overlapping-tail-copy.md) | 꼬리 바이트를 앞·뒤에서 겹치는 두 번의 넓은 적재·저장으로 처리(바이트 루프 제거) | branch-divergence, instruction-throughput | 1 |
| [`simd-macro-portable-kernel`](../ontology/techniques/simd-macro-portable-kernel.md) | SIMD_LOAD/FMA/SQRT 매크로를 AVX512·AVX256·NEON별로 정의하고 span(1/4/8) 언롤 템플릿 + 꼬리는 좁은 span으로 내려가는 CPU 옵티마이저 | instruction-throughput, memory-bandwidth | 1 |
| [`size-threshold-memcpy-dispatch`](../ontology/techniques/size-threshold-memcpy-dispatch.md) | 복사 크기별로 memcpy(작음) / rep movsb(ERMS) / 비시간 저장(큰 전송) 경로를 고르는 디스패치 | cache-miss, memory-bandwidth | 1 |
| [`sxtb16-dual-mac`](../ontology/techniques/sxtb16-dual-mac.md) | int8 4개를 SXTB16으로 16비트 2쌍으로 펼쳐 SMLAD 한 번에 MAC 2개(DSP 확장) | instruction-throughput | 1 |
| [`vector-math-library`](../ontology/techniques/vector-math-library.md) | 초월함수를 SLEEF 벡터 버전(AVX2 4폭/SSE4 2폭)으로 | instruction-throughput | 1 |

## cache-blocking

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`hierarchical-tiling-block-warp-thread`](../ontology/techniques/hierarchical-tiling-block-warp-thread.md) | 블록·워프·스레드 3단 타일링과 레지스터 외적 누적 | instruction-throughput, memory-bandwidth, tensor-core-underuse | 2 |
| [`l2-tile-rasterization-swizzle`](../ontology/techniques/l2-tile-rasterization-swizzle.md) | GROUP_SIZE_M 묶음 프로그램 순서(그룹 래스터)로 L2 적중률 향상 | cache-miss, memory-bandwidth | 2 |
| [`tile-swizzle-grouped-ordering`](../ontology/techniques/tile-swizzle-grouped-ordering.md) | 프로그램 ID를 GROUP_SIZE_M 묶음으로 swizzle 해 L2 재사용 | cache-miss, memory-bandwidth | 2 |
| [`cache-size-tile-selection`](../ontology/techniques/cache-size-tile-selection.md) | 실행 시 읽은 L2 캐시 크기로 GEMM 타일 M/N/K 결정, K는 균등 분할 | cache-miss, memory-bandwidth | 1 |
| [`grouped-tile-swizzle-l2`](../ontology/techniques/grouped-tile-swizzle-l2.md) | 프로그램 id를 GROUP_SIZE_M 묶음 순서로 재배치(tl.swizzle2d)해 같은 A 행 타일을 연속 블록이 공유, L2 적중률 향상 | cache-miss, memory-bandwidth | 1 |
| [`mesh-locality-reorder`](../ontology/techniques/mesh-locality-reorder.md) | 셀 번호를 RCM 또는 Morton 순으로 재정렬, 이웃 평균 인덱스 거리 10 % 이상 줄 때만 적용 | cache-miss, uncoalesced-access | 1 |
| [`register-blocked-outer-product-gemm`](../ontology/techniques/register-blocked-outer-product-gemm.md) | 스레드마다 BM×BN 출력 부분 타일을 레지스터에 두고 K 를 따라 외적 누적, 부분 타일 크기를 활용률 75%·연산 강도로 컴파일 시 선택 | low-occupancy, memory-bandwidth, register-pressure | 1 |

## autotuning

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`autotune-config-sweep`](../ontology/techniques/autotune-config-sweep.md) | 타일 상수 격자 탐색 자동 튜닝(유효 조건 사전 필터) | developer-time, low-occupancy | 3 |
| [`wave-quantization-tile-select`](../ontology/techniques/wave-quantization-tile-select.md) | 블록 수가 SM 수의 1 웨이브 미만이면 타일을 줄여 점유 회복 | load-imbalance, low-occupancy, tail-latency | 2 |
| [`analytic-search-space-pruning`](../ontology/techniques/analytic-search-space-pruning.md) | GEMM 타일 탐색 공간을 레지스터 용량(최대 출력 타일)·공유메모리(최대 K 타일·단계)·산술강도 대비 ridge point(워프 수)로 잘라 측정 후보를 줄임 | developer-time, low-occupancy, register-pressure | 1 |
| [`analytic-sm-qp-count`](../ontology/techniques/analytic-sm-qp-count.md) | 통신 커널이 쓸 SM 수·QP 수를 토폴로지와 통신량으로 해석적으로 계산(자동 튜닝 제거) | compute-bound, developer-time | 1 |
| [`benchmark-gated-fusion`](../ontology/techniques/benchmark-gated-fusion.md) | 융합 후보를 실제로 컴파일·측정해 빨라질 때만 융합(템플릿 에필로그 포함) | correctness-risk, register-pressure | 1 |
| [`coordinate-descent-autotune`](../ontology/techniques/coordinate-descent-autotune.md) | 휴리스틱 최선 설정에서 출발해 블록 크기·워프·단계를 한 축씩 이웃값으로 바꿔 0.1% 이상 빨라질 때만 이동 | developer-time, low-occupancy | 1 |
| [`kernel-variant-tuning-knob`](../ontology/techniques/kernel-variant-tuning-knob.md) | 정확산술상 동일한 커널 변형(HalfSweep/FullSweep/FullSweepGlobal)을 설정으로 선택 | low-occupancy, memory-capacity | 1 |
| [`per-arch-measured-tile-table`](../ontology/techniques/per-arch-measured-tile-table.md) | GPU 세대(compute capability)별 실측 블록 크기·워프 수 표 | cache-miss, low-occupancy, register-pressure | 1 |

## quantization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`hadamard-rotation-incoherence`](../ontology/techniques/hadamard-rotation-incoherence.md) | 직교(무작위 아다마르) 회전으로 은닉 상태의 이상치를 퍼뜨려 저비트 양자화 오차를 줄임 — 오프라인 회전은 가중치에 흡수, 일부는 온라인 FWHT | compute-bound, numerical-drift | 2 |
| [`hessian-obs-error-compensation`](../ontology/techniques/hessian-obs-error-compensation.md) | 층별 Hessian(2XX^T) 역행렬의 상삼각 Cholesky 인자로 열 단위 양자화·가지치기 후 남은 열에 오차 보정(OBS), 128열 블록 지연 갱신 | algorithmic-complexity, correctness-risk | 2 |
| [`lop3-magic-number-dequant`](../ontology/techniques/lop3-magic-number-dequant.md) | int4/int8 → fp16/bf16 변환을 LOP3·PRMT 와 지수 비트 매직 넘버로 몇 개 명령에 | compute-bound, instruction-throughput, memory-bandwidth | 2 |
| [`accuracy-driven-int8-quantization`](../ontology/techniques/accuracy-driven-int8-quantization.md) | 정확도 기준 자동 튜닝 INT8 양자화(Intel Neural Compressor, QDQ) | compute-bound, memory-bandwidth | 1 |
| [`additive-codebook-quantization`](../ontology/techniques/additive-codebook-quantization.md) | 가중치 묶음(in_group 8)을 M개 코드북 항목의 합으로 표현하고 코드는 빔서치로(가중치 MSE 또는 XᵀX 가중 활성 MSE) 최적화 | memory-bandwidth, memory-capacity | 1 |
| [`double-quant-absmax`](../ontology/techniques/double-quant-absmax.md) | 블록 스케일(absmax)을 다시 8비트로 양자화(이중 양자화) + offset | memory-capacity | 1 |
| [`fixed-point-requantize`](../ontology/techniques/fixed-point-requantize.md) | int32 누산을 Q31 배율(multiplier)·시프트로 int8로 재양자화(doubling high mul + 반올림 시프트) | correctness-risk, instruction-throughput | 1 |
| [`lattice-vector-codebook`](../ontology/techniques/lattice-vector-codebook.md) | E8 격자(+1/4 이동) 기반 8차원 벡터 코드북 — 절댓값 256개만 저장하고 부호 7비트·패리티는 비트 연산으로 복원(2^16 코드를 1KB 테이블로) | cache-miss, memory-bandwidth | 1 |
| [`nf4-blockwise-quant`](../ontology/techniques/nf4-blockwise-quant.md) | 정규분포 분위수 4비트 코드북(NF4) 블록별 absmax 양자화 | memory-bandwidth, memory-capacity | 1 |
| [`per-token-per-channel-absmax-scaling`](../ontology/techniques/per-token-per-channel-absmax-scaling.md) | 활성은 토큰별(행), 가중치는 출력 채널별 absmax 대칭 스케일 — INT8 GEMM 바깥에서 행·열 스케일로 복원 | numerical-drift | 1 |
| [`post-quant-finetune-continuous-params`](../ontology/techniques/post-quant-finetune-continuous-params.md) | 양자화로 고정된 코드 외의 연속 파라미터(부호 벡터·스케일·정규화)를 층 단위 → 종단 순으로 미세조정해 층간 상호작용 보정 | correctness-risk | 1 |
| [`smoothquant-outlier-migration`](../ontology/techniques/smoothquant-outlier-migration.md) | 활성 이상치를 채널 스케일로 가중치에 옮기는 동등 변환(앞 LayerNorm 에 접어 넣어 실행 비용 0) | compute-bound, numerical-drift | 1 |
| [`straight-through-pv-tuning`](../ontology/techniques/straight-through-pv-tuning.md) | PV-tuning — 연속 파라미터(코드북·스케일)는 역전파, 이산 코드는 역양자화 가중치의 갱신 방향으로 빔서치 재할당(직선 통과 추정과 혼합 가능) | correctness-risk, sample-efficiency | 1 |
| [`zero-point-folding-into-bias`](../ontology/techniques/zero-point-folding-into-bias.md) | 입력 영점 기여(lhs_offset x 가중치 행 합)를 바이어스에 미리 접어 내부 루프에서 영점 덧셈 제거 | instruction-throughput | 1 |

## sparsity

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`semi-structured-2-4-sparsity`](../ontology/techniques/semi-structured-2-4-sparsity.md) | n:m(2:4) 반구조 희소 마스크를 m열마다 OBS 점수 w²/[H⁻¹]²_ii 최소 n개로 선택 | compute-bound, memory-bandwidth | 1 |
| [`sparsity-pattern-precompute`](../ontology/techniques/sparsity-pattern-precompute.md) | 요소 연결로 야코비안·관성 희소 패턴을 미리 만들어 재사용 | algorithmic-complexity, memory-capacity | 1 |

## parallelism-data

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`zero-redundancy-optimizer`](../ontology/techniques/zero-redundancy-optimizer.md) | 옵티마이저 상태를 rank 간 분할(ZeroRedundancyOptimizer) | communication, compute-bound, memory-capacity, optimizer-state-memory | 5 |
| [`round-robin-param-compute-allgather`](../ontology/techniques/round-robin-param-compute-allgather.md) | 행렬 단위 업데이트 계산을 랭크별 라운드로빈 분담 후 all_gather | communication, compute-bound, optimizer-state-memory | 2 |
| [`case-sharded-eval`](../ontology/techniques/case-sharded-eval.md) | 평가 케이스를 (rank, world_size) 로 나눠 실행 후 결과 dict 병합 | wallclock-eval-cost | 1 |
| [`ddp-no-sync-grad-accumulation`](../ontology/techniques/ddp-no-sync-grad-accumulation.md) | 기울기 누적 중간 스텝은 DDP no_sync 로 all-reduce 생략 | communication | 1 |
| [`ring-allreduce-bandwidth-optimal`](../ontology/techniques/ring-allreduce-bandwidth-optimal.md) | 링 all-reduce(reduce-scatter + all-gather)로 랭크 수와 무관하게 2(n-1)/n 바이트만 전송 | communication, network-bandwidth | 1 |
| [`tsqr-tree-reduction`](../ontology/techniques/tsqr-tree-reduction.md) | 행 분산 키 큰 행렬의 TSQR(로컬 QR → R 블록 log2(P) 단계 트리 병합) 후 n×n 작은 SVD로 POD | communication, memory-capacity | 1 |

## parallelism-model

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`expert-parallel-all-to-all`](../ontology/techniques/expert-parallel-all-to-all.md) | MoE 토큰을 전문가별로 permute 후 all-to-all(또는 DeepEP/HybridEP)로 디스패치·결합, 퓨즈드 permute와 공유 전문가 겹침 | communication, load-imbalance | 1 |
| [`interleaved-1f1b-pipeline`](../ontology/techniques/interleaved-1f1b-pipeline.md) | 파이프라인 1F1B(워밍업 PP-rank-1개 정방향 후 1정방향1역방향) + 가상 단계 인터리브로 버블 축소 | load-imbalance, memory-capacity | 1 |
| [`sequence-parallelism`](../ontology/techniques/sequence-parallelism.md) | TP의 all-reduce를 reduce-scatter + all-gather로 쪼개 LayerNorm·dropout 구간 활성을 시퀀스 축으로 분할 | activation-memory | 1 |
| [`tensor-parallel-newton-schulz`](../ontology/techniques/tensor-parallel-newton-schulz.md) | 텐서 병렬로 쪼갠 행렬의 직교화 — 분산 Frobenius 노름 all_reduce, duplicated/distributed 모드 | communication, compute-bound | 1 |
| [`tensor-parallelism`](../ontology/techniques/tensor-parallelism.md) | Linear 가중치를 열/행으로 나눠(Column/RowParallelLinear) GPU 간 all-reduce 한 번으로 MLP·어텐션 블록 분할 | communication, memory-capacity | 1 |
| [`vocab-parallel-cross-entropy`](../ontology/techniques/vocab-parallel-cross-entropy.md) | 어휘 차원을 TP 랭크로 나눈 로짓에서 최대·합·정답 로짓만 all-reduce해 전체 로짓 gather 없이 CE 계산 | activation-memory, communication | 1 |

## memory-saving

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`static-memory-arena-planning`](../ontology/techniques/static-memory-arena-planning.md) | 실행 전 수명 기반으로 모든 중간 텐서 오프셋을 한 덩어리 arena에 배치(지연 할당) | memory-capacity, memory-roundtrip | 3 |
| [`liveness-buffer-reuse`](../ontology/techniques/liveness-buffer-reuse.md) | 위상 정렬 실행 순서에서 텐서 생존 구간으로 버퍼 인덱스를 재사용(최소 버퍼 수) | memory-bandwidth, memory-capacity | 2 |
| [`selective-activation-recompute`](../ontology/techniques/selective-activation-recompute.md) | 어텐션 코어 등 메모리 크고 FLOP 적은 부분만 재계산(recompute-granularity selective), RNG 상태 추적기로 dropout 재현 | activation-memory, memory-capacity | 2 |
| [`activation-checkpoint-cpu-offload`](../ontology/techniques/activation-checkpoint-cpu-offload.md) | 그래디언트 체크포인트 경계 활성을 CPU 로 비동기 내리고 역전파 때 올리기 | activation-memory, memory-capacity | 1 |
| [`activation-offload-saved-tensor-hooks`](../ontology/techniques/activation-offload-saved-tensor-hooks.md) | saved_tensors_hooks 로 활성을 CPU 로 내리고 별도 스트림으로 전송 겹치기 | activation-memory, pcie-transfer | 1 |
| [`blockwise-8bit-optimizer-state`](../ontology/techniques/blockwise-8bit-optimizer-state.md) | Adam 1·2차 모멘트를 블록별 동적 분위수 8비트로 저장하고 커널 안에서 풀고 다시 양자화 | memory-bandwidth, optimizer-state-memory | 1 |
| [`buffer-donation`](../ontology/techniques/buffer-donation.md) | donate_argnums 로 입력 버퍼를 출력에 재사용 | memory-capacity, memory-roundtrip | 1 |
| [`cpu-offload-optimizer`](../ontology/techniques/cpu-offload-optimizer.md) | FP32 마스터·Adam 상태를 핀 CPU 메모리(또는 NVMe)에 두고 CPU Adam으로 갱신, BF16 사본만 GPU로 복사 | memory-capacity, optimizer-state-memory, pcie-transfer | 1 |
| [`dequant-scratch-buffer-reuse`](../ontology/techniques/dequant-scratch-buffer-reuse.md) | 4비트 가중치 역양자화를 장치별 전역 버퍼 하나에 덮어쓰기 | launch-overhead, memory-capacity | 1 |
| [`dora-detached-norm-cache`](../ontology/techniques/dora-detached-norm-cache.md) | DoRA 가중치 열 노름을 기울기 그래프에서 떼고 캐시 | activation-memory, compute-bound | 1 |
| [`expandable-segments-allocator`](../ontology/techniques/expandable-segments-allocator.md) | PYTORCH_CUDA_ALLOC_CONF=expandable_segments 로 장기 학습 단편화 억제 | memory-capacity | 1 |
| [`inplace-depthwise-channel-buffer`](../ontology/techniques/inplace-depthwise-channel-buffer.md) | depthwise 합성곱을 채널 하나씩 임시 버퍼로 복사 후 출력을 입력 자리에 덮어쓰기 | memory-capacity | 1 |
| [`lora-low-rank-adapter`](../ontology/techniques/lora-low-rank-adapter.md) | 기반 가중치를 얼리고 W + (alpha/r)·B·A 저랭크 어댑터만 학습 | memory-capacity, optimizer-state-memory | 1 |
| [`memmap-storage`](../ontology/techniques/memmap-storage.md) | LazyMemmapStorage - 디스크 메모리맵 텐서 리플레이 저장소 | memory-capacity | 1 |
| [`merge-adapter-for-inference`](../ontology/techniques/merge-adapter-for-inference.md) | 추론 전 어댑터를 기반 가중치에 병합해 추가 지연 0 | latency-bound, launch-overhead | 1 |
| [`mmap-weights-low-memory`](../ontology/techniques/mmap-weights-low-memory.md) | 가중치·KV 캐시를 mmap으로 두어 메모리 부족 시 디스크로 넘김 | memory-capacity | 1 |
| [`offline-memory-plan`](../ontology/techniques/offline-memory-plan.md) | 호스트에서 계산한 텐서 오프셋을 모델 메타데이터·C 구조체로 넣어 런타임 플래너 제거 | developer-time, memory-capacity | 1 |
| [`paged-optimizer-unified-memory`](../ontology/techniques/paged-optimizer-unified-memory.md) | 옵티마이저 상태를 cudaMallocManaged 통합 메모리에 두고 필요 시 prefetch | memory-capacity, pcie-transfer | 1 |
| [`patch-based-inference`](../ontology/techniques/patch-based-inference.md) | 메모리 많이 쓰는 앞 단계를 공간 패치 단위로 실행(수용 영역만큼 겹쳐 재계산) | activation-memory, memory-capacity | 1 |
| [`per-head-attention-chunking`](../ontology/techniques/per-head-attention-chunking.md) | 다중 헤드 어텐션을 헤드별 einsum으로 쪼개 큰 중간 텐서를 작은 조각으로 | cache-miss, memory-capacity | 1 |
| [`pipeline-output-pseudo-free`](../ontology/techniques/pipeline-output-pseudo-free.md) | 다음 단계로 보낸 출력 텐서의 .data를 1원소로 바꿔 메모리 해제하고, C++ autograd 엔진을 직접 호출해 shape 검사 우회 | activation-memory | 1 |
| [`remat-policy`](../ontology/techniques/remat-policy.md) | jax.checkpoint 정책으로 저장/재계산/CPU 오프로드 선택 | activation-memory | 1 |
| [`rematerialize-to-peak-memory`](../ontology/techniques/rematerialize-to-peak-memory.md) | 살아 있는 값 총량(최대 메모리)이 한도를 넘으면 값을 저장 대신 사용 직전 재계산 | activation-memory, memory-capacity | 1 |
| [`rollout-sleep-offload`](../ontology/techniques/rollout-sleep-offload.md) | 학습 단계 동안 생성 엔진(vLLM) 가중치·KV 캐시를 CPU 로 재우고 생성 직전 깨우기 | kv-cache-memory, memory-capacity | 1 |
| [`save-rstd-recompute-norm`](../ontology/techniques/save-rstd-recompute-norm.md) | RMSNorm 은 행당 역표준편차 스칼라만 저장하고 역전파에서 정규화 값 재계산 | activation-memory, memory-bandwidth | 1 |
| [`selective-activation-checkpoint`](../ontology/techniques/selective-activation-checkpoint.md) | 체크포인트 중 어텐션 출력만 저장하고 나머지 재계산 | activation-memory, compute-bound | 1 |
| [`selective-log-softmax-loop`](../ontology/techniques/selective-log-softmax-loop.md) | log_softmax→gather 를 행 루프·logsumexp 로 바꿔 피크 메모리 축소 | activation-memory | 1 |
| [`sequential-layer-calibration-offload`](../ontology/techniques/sequential-layer-calibration-offload.md) | 보정을 층 하나씩 GPU 에 올려 수행, 첫 층 입력은 Catcher 로 가로채고 압축된 층의 출력을 다음 층 입력으로(나머지는 CPU) | correctness-risk, memory-capacity | 1 |

## communication-overlap

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`flat-grad-single-allreduce`](../ontology/techniques/flat-grad-single-allreduce.md) | 모든 파라미터 기울기를 하나의 평탄 버퍼로 cat 해 all_reduce 1회 | communication, launch-overhead | 2 |
| [`gpu-initiated-rdma`](../ontology/techniques/gpu-initiated-rdma.md) | GPU 스레드가 NIC 작업 큐 항목(WQE)을 직접 쓰고 도어벨 레지스터를 울림(IBGDA) | communication, host-sync, latency-bound | 2 |
| [`all-to-all-megabatch-unshard`](../ontology/techniques/all-to-all-megabatch-unshard.md) | 샤딩된 행렬 묶음을 all-to-all 한 번으로 '모으기+분배' 하고 랭크마다 다른 행렬 전체를 계산 | communication, compute-bound | 1 |
| [`bucketed-grad-reduce-overlap`](../ontology/techniques/bucketed-grad-reduce-overlap.md) | 파라미터·기울기를 연속 버퍼로 두고 버킷 단위로 기울기가 준비되는 즉시 async reduce-scatter/all-reduce 발행(_coalescing_manager) | communication, launch-overhead | 1 |
| [`collective-combine-threshold`](../ontology/techniques/collective-combine-threshold.md) | all-gather/reduce-scatter/all-reduce 결합 임계 바이트 조정 | communication, launch-overhead | 1 |
| [`collective-pipeliner-next-iter`](../ontology/techniques/collective-pipeliner-next-iter.md) | 층 반복 while 루프에서 집합통신을 다음 반복으로 밀어 다음 층 계산 전체와 겹침(루프 peeling) | communication | 1 |
| [`comm-compute-reorder`](../ontology/techniques/comm-compute-reorder.md) | 컴파일러 스케줄러가 집합통신을 앞당기고 wait 를 늦춰 독립 계산과 겹침(최대 메모리 증가 시 중단) | communication, memory-capacity | 1 |
| [`deferred-epilogue-overlap`](../ontology/techniques/deferred-epilogue-overlap.md) | 통신을 먼저 발행하고 결과가 필요한 지점에서 wait 할 때 에필로그(복사·감산)를 실행 | communication, host-sync | 1 |
| [`generator-async-comm-overlap`](../ontology/techniques/generator-async-comm-overlap.md) | 파이썬 제너레이터 yield 를 통신 지점으로 써서 여러 배치의 계산·통신을 교차 실행 | communication, host-sync | 1 |
| [`latency-hiding-scheduler`](../ontology/techniques/latency-hiding-scheduler.md) | 비동기 집합통신 start/done 사이에 계산을 채우는 리스트 스케줄러(메모리 압력 추적하며) | communication, memory-capacity | 1 |
| [`latency-hiding-scheduler-pgle`](../ontology/techniques/latency-hiding-scheduler-pgle.md) | XLA 지연 숨김 스케줄러 + 프로파일 기반(PGLE) 재컴파일로 통신·계산 겹치기 | communication | 1 |
| [`low-rank-compressed-dp-sync`](../ontology/techniques/low-rank-compressed-dp-sync.md) | 데이터 병렬 기울기 all-reduce 대신 저랭크 행렬만 동기화(PowerSGD 계열, 결과 동일) | communication, network-bandwidth | 1 |
| [`nvls-multimem-reduce`](../ontology/techniques/nvls-multimem-reduce.md) | NVSwitch 멀티캐스트 multimem.ld_reduce 로 스위치에서 감산(NVLS) | communication, memory-bandwidth | 1 |
| [`optimizer-comm-schedule-overlap`](../ontology/techniques/optimizer-comm-schedule-overlap.md) | 옵티마이저 step 안에서 뱅크별 reduce_scatter → 갱신 → all_gather 순서를 명시적으로 짜고 희소 행 교환을 그 사이에 끼워 통신 겹침 | communication | 1 |
| [`sliced-step-fifo-pipeline`](../ontology/techniques/sliced-step-fifo-pipeline.md) | 버퍼를 NCCL_STEPS 칸 FIFO 로 나누고 head/tail 크레딧으로 슬라이스 단위 파이프라인 | communication, memory-roundtrip | 1 |
| [`tp-comm-wgrad-overlap`](../ontology/techniques/tp-comm-wgrad-overlap.md) | 역전파에서 입력 all-gather/dgrad reduce-scatter를 async로 먼저 띄우고 그 사이 dgrad·wgrad GEMM 실행(CUDA_DEVICE_MAX_CONNECTIONS=1로 발행 순서 보장) | communication | 1 |

## async-pipelining

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`multistage-async-copy-pipeline`](../ontology/techniques/multistage-async-copy-pipeline.md) | num_stages 로 컴파일러 소프트웨어 파이프라이너가 cp.async/TMA 다단 버퍼 생성 | latency-bound, memory-bandwidth | 4 |
| [`double-buffered-sampling`](../ontology/techniques/double-buffered-sampling.md) | 워커의 env 를 k 개 split 으로 나눠 한 split 이 추론을 기다리는 동안 다른 split 시뮬 | host-sync, tail-latency | 2 |
| [`warp-specialized-pingpong`](../ontology/techniques/warp-specialized-pingpong.md) | 워프 특화 — TMA 생산자 워프그룹 + wgmma 소비자 워프그룹 2개, 핑퐁(서로 다른 타일, 에필로그와 MMA 겹침) | latency-bound, tensor-core-underuse | 2 |
| [`async-batched-collector`](../ontology/techniques/async-batched-collector.md) | 환경 워커가 독립 진행하고 추론 서버가 준비된 요청을 min/max/timeout 으로 배치 | load-imbalance, low-occupancy, straggler | 1 |
| [`async-rollout-off-policy`](../ontology/techniques/async-rollout-off-policy.md) | 롤아웃 생성을 별도 프로세스·큐로 학습과 동시에 돌리고 정책 버전을 기록 | straggler, tail-latency | 1 |
| [`decoupled-render-threads`](../ontology/techniques/decoupled-render-threads.md) | 솔버·렌더·지표를 별도 스레드로, 공유메모리 제로카피 버퍼 | host-sync, python-overhead | 1 |
| [`l2-bulk-prefetch`](../ontology/techniques/l2-bulk-prefetch.md) | 곧 읽을 가중치·KV 구간을 cp.async.bulk.prefetch.L2 로 L2 에 미리 올림 | latency-bound, memory-bandwidth | 1 |
| [`loop-unroll-double-buffer`](../ontology/techniques/loop-unroll-double-buffer.md) | 반복 횟수 알려진 루프를 2배 언롤(홀수면 첫 반복 peel)해 반복 간 입력·출력 이중 버퍼링 | communication, memory-roundtrip | 1 |
| [`overlap-cpu-schedule-gpu-forward`](../ontology/techniques/overlap-cpu-schedule-gpu-forward.md) | GPU 가 배치 N 을 도는 동안 CPU 가 배치 N+1 을 스케줄, 다음 입력 토큰은 GPU 버퍼(FutureMap)에서 직접 가져옴 | host-sync, python-overhead | 1 |
| [`render-thread-decoupling`](../ontology/techniques/render-thread-decoupling.md) | 물리 스텝과 렌더(GUI·오프스크린 카메라)를 별도 스레드로 분리, 데이터 뮤텍스 + 이진 세마포어로 프레임 요청 동기화 | host-sync, tail-latency | 1 |
| [`smem-double-buffering`](../ontology/techniques/smem-double-buffering.md) | 공유메모리 2중 버퍼로 다음 타일 로드와 현재 타일 계산 겹치기 | latency-bound, memory-bandwidth | 1 |
| [`tma-bulk-copy-cache-hint`](../ontology/techniques/tma-bulk-copy-cache-hint.md) | TMA 1D 대량 비동기 복사(cp.async.bulk) + mbarrier 완료 + L2 캐시 힌트(적재 evict_first, 저장 evict_normal) | cache-miss, instruction-throughput, memory-bandwidth | 1 |
| [`tma-descriptor-warp-specialized-loop`](../ontology/techniques/tma-descriptor-warp-specialized-loop.md) | Triton TensorDescriptor(TMA) 로드/스토어 + warp_specialize K 루프 + 설정 사전 가지치기 | memory-bandwidth, tensor-core-underuse | 1 |
| [`tma-multicast-cluster`](../ontology/techniques/tma-multicast-cluster.md) | TMA 기술자(descriptor) 프리페치와 클러스터 멀티캐스트 로드 | memory-bandwidth | 1 |
| [`trace-based-param-prefetch`](../ontology/techniques/trace-based-param-prefetch.md) | ZeRO-3 첫 스텝에 서브모듈 실행 순서를 기록하고 이후 스텝은 그 추적으로 파라미터 all-gather를 미리(prefetch_bucket_sz) 발행, 재사용 거리 안이면 해제 보류 | communication, memory-capacity | 1 |
| [`warp-specialized-producer-consumer`](../ontology/techniques/warp-specialized-producer-consumer.md) | 워프그룹을 역할별로 나눔 — TMA 적재 워프 + QK GMMA·softmax 워프그룹 + PV GMMA 워프그룹 | latency-bound, tensor-core-underuse | 1 |

## low-precision-training

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`low-precision-communication`](../ontology/techniques/low-precision-communication.md) | 통신 페이로드를 FP8(+스케일)로 보내 전송 바이트 절반 | communication, network-bandwidth | 2 |
| [`bf16-autocast-inference`](../ontology/techniques/bf16-autocast-inference.md) | CUDA 에서만 bf16 autocast 추론, CPU 는 명시적 무효 | compute-bound, memory-bandwidth | 1 |
| [`bf16-autocast-no-scaler`](../ontology/techniques/bf16-autocast-no-scaler.md) | bf16 autocast (지수 범위가 FP32와 같아 grad scaler 불필요), fp16 거부 | memory-bandwidth, tensor-core-underuse | 1 |
| [`bf16-matmul`](../ontology/techniques/bf16-matmul.md) | A100 이후 GPU 에서 Dense 층 bfloat16 | compute-bound, tensor-core-underuse | 1 |
| [`fp32-master-weights`](../ontology/techniques/fp32-master-weights.md) | 정방향은 BF16 파라미터, 갱신은 FP32 마스터 사본(샤드만)에서 하고 결과를 BF16로 내려 씀 | numerical-drift | 1 |
| [`fp8-delayed-scaling`](../ontology/techniques/fp8-delayed-scaling.md) | 텐서별 FP32 스케일 — 활성은 직전 스텝 amax(에필로그 atomic_max로 기록), 입력·기울기는 정적 2의 거듭제곱, 가중치는 12% 여유 | compute-bound, memory-bandwidth, numerical-drift | 1 |
| [`grad-scaler-skip-detect-no-sync`](../ontology/techniques/grad-scaler-skip-detect-no-sync.md) | GradScaler 스케일 감소로 건너뛴 스텝 감지(첫 스텝 전 get_scale 은 동기화 없음) | host-sync | 1 |
| [`same-autocast-rollout-update`](../ontology/techniques/same-autocast-rollout-update.md) | 롤아웃 추론과 업데이트에 같은 autocast 를 써 PPO 비율 잡음 방지, 기본은 TF32 | correctness-risk, numerical-drift | 1 |
| [`stochastic-rounding`](../ontology/techniques/stochastic-rounding.md) | FP32 갱신값을 BF16 파라미터로 내릴 때 하위 16비트를 해시 난수와 비교하는 확률적 반올림 | numerical-drift, optimizer-state-memory | 1 |

## optimizer-design

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`hybrid-optimizer-param-groups`](../ontology/techniques/hybrid-optimizer-param-groups.md) | 파라미터 종류별 옵티마이저 분리(은닉 2D=Muon, 임베딩·헤드·게인·바이어스=AdamW) | sample-efficiency | 2 |
| [`newton-schulz-orthogonalized-update`](../ontology/techniques/newton-schulz-orthogonalized-update.md) | 모멘텀 업데이트를 Newton-Schulz 5차 반복으로 직교화(bf16, SVD 없음) | compute-bound, iteration-count, launch-overhead | 2 |
| [`update-rms-shape-scaling`](../ontology/techniques/update-rms-shape-scaling.md) | 행렬 업데이트 RMS를 AdamW 수준(0.2~0.4)으로 맞추는 형상별 lr 보정 | developer-time, sample-efficiency | 2 |
| [`amortized-preconditioner-refresh`](../ontology/techniques/amortized-preconditioner-refresh.md) | 비싼 전처리(행렬 역근·고유분해)를 N 스텝마다만 갱신, 시작 전엔 grafting 방법으로 | algorithmic-complexity, compute-bound | 1 |
| [`blocked-preconditioner-max-dim`](../ontology/techniques/blocked-preconditioner-max-dim.md) | 큰 파라미터를 max_preconditioner_dim 블록으로 쪼개고 작은 차원은 병합(merge_small_dims) | algorithmic-complexity, load-imbalance, memory-capacity | 1 |
| [`decoupled-weight-decay-matrix-optimizer`](../ontology/techniques/decoupled-weight-decay-matrix-optimizer.md) | 직교화 옵티마이저에도 decoupled weight decay(대규모 학습 안정성) | numerical-drift | 1 |
| [`learning-rate-grafting`](../ontology/techniques/learning-rate-grafting.md) | 방향은 Shampoo, 크기(노름)는 Adam/SGD 업데이트에서 이식(grafting) | developer-time, sample-efficiency | 1 |
| [`muon-orthogonalized-momentum`](../ontology/techniques/muon-orthogonalized-momentum.md) | 2D 가중치의 모멘텀을 Newton-Schulz/Polar Express 다항식 반복으로 직교화해 갱신(Muon→ANVIL), 같은 모양 행렬은 뱅크로 묶어 배치 처리 | iteration-count, sample-efficiency | 1 |
| [`risk-seeking-elite-policy-gradient`](../ontology/techniques/risk-seeking-elite-policy-gradient.md) | 배치 상위 risk_factor 분위 엘리트만으로 정책경사(위험추구 PG) | sample-efficiency | 1 |
| [`rslora-rank-stable-scaling`](../ontology/techniques/rslora-rank-stable-scaling.md) | 랭크 안정 스케일링 alpha/sqrt(r) | sample-efficiency | 1 |
| [`submatrix-selection-error-feedback`](../ontology/techniques/submatrix-selection-error-feedback.md) | 노름 상위 α 비율 행만 골라 직교화·통신하고 나머지는 오차 피드백으로 누적(Dion2) | communication, compute-bound | 1 |
| [`symmetric-ppo-clip`](../ontology/techniques/symmetric-ppo-clip.md) | PPO 클립 하한을 1-ε 대신 1/(1+ε)로 대칭(로그 공간) 설정 | sample-efficiency | 1 |
| [`unit-norm-weight-projection`](../ontology/techniques/unit-norm-weight-projection.md) | FlashSAC — 옵티마이저 스텝 뒤 선형층 행을 단위 노름으로, 정규화층 가중치를 √d 로 재투영 | numerical-drift, sample-efficiency | 1 |

## scheduling-batching

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`continuous-batching`](../ontology/techniques/continuous-batching.md) | 스텝 단위 연속 배칭 | kv-cache-memory, low-occupancy, tail-latency | 3 |
| [`backfill-scheduling`](../ontology/techniques/backfill-scheduling.md) | 높은 우선순위 작업의 예약 시작을 늦추지 않는 범위에서 짧은 작업을 빈칸에 채우기 | load-imbalance, straggler | 1 |
| [`cache-aware-scheduling`](../ontology/techniques/cache-aware-scheduling.md) | 대기열을 캐시 접두사 일치 길이 순(LPM)·DFS 가중치로 정렬해 캐시 적중을 최대화 | algorithmic-complexity, kv-cache-memory | 1 |
| [`calibrated-auto-offload`](../ontology/techniques/calibrated-auto-offload.md) | 원소당·FLOP당 CPU 비용 상수를 보정·디스크 저장하고 크기 임계로 CPU/GPU 자동 배치 | launch-overhead, pcie-transfer | 1 |
| [`chunked-prefill-token-budget`](../ontology/techniques/chunked-prefill-token-budget.md) | 스텝마다 토큰 예산을 정하고 긴 프리필을 잘라 디코드와 한 배치에 섞음 | load-imbalance, tail-latency | 1 |
| [`cpu-budget-async-case-runner`](../ontology/techniques/cpu-budget-async-case-runner.md) | asyncio Condition 으로 CPU 예산 안에서 케이스 동시 실행 | load-imbalance, wallclock-eval-cost | 1 |
| [`dynamic-inference-batching`](../ontology/techniques/dynamic-inference-batching.md) | 추론 워커가 최대 25 ms 동안 요청을 모아 한 번에 forward | launch-overhead, low-occupancy | 1 |
| [`mixed-adapter-batch`](../ontology/techniques/mixed-adapter-batch.md) | 한 배치 안에서 샘플별로 다른 어댑터 적용(하위 배치 인덱싱) | launch-overhead, load-imbalance | 1 |
| [`padding-free-varlen-batch`](../ontology/techniques/padding-free-varlen-batch.md) | 배치를 하나의 평탄 시퀀스로 이어붙이고 cu_seqlens 로 경계 전달 | activation-memory, compute-bound | 1 |
| [`prefix-trie-packing`](../ontology/techniques/prefix-trie-packing.md) | 공통 접두사를 가진 롤아웃들을 트라이로 접어 공유 토큰은 한 번만 순전파(트리 어텐션) | activation-memory, compute-bound | 1 |
| [`slurm-async-submission`](../ontology/techniques/slurm-async-submission.md) | 같은 비동기 API 로 Slurm 클러스터 제출 | wallclock-eval-cost | 1 |
| [`small-message-bypass-path`](../ontology/techniques/small-message-bypass-path.md) | 작은 메시지는 페이싱(타이밍 휠)·혼잡 제어 단계를 건너뛰고 캐시된 QP 로 바로 전송 | latency-bound | 1 |

## kv-cache

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`hierarchical-kv-offload`](../ontology/techniques/hierarchical-kv-offload.md) | GPU KV 를 호스트 메모리·외부 저장소로 계층 확장(HiCache), 다시 쓰일 때 비동기 적재 | kv-cache-memory, pcie-transfer | 1 |
| [`kv-cache-int8-quant`](../ontology/techniques/kv-cache-int8-quant.md) | KV 캐시를 int8/저비트(TQ3/TQ4)로 저장해 메모리·대역폭 절감, 모드 비트필드로 선택 | kv-cache-memory, memory-bandwidth | 1 |
| [`kv-cache-lowbit-quant`](../ontology/techniques/kv-cache-lowbit-quant.md) | KV 캐시를 (아다마르 회전 후) 비대칭 INT4 로 양자화해 페이지 캐시에 저장, 디코드 커널 안에서 역양자화 | kv-cache-memory, memory-bandwidth | 1 |
| [`paged-kv-cache`](../ontology/techniques/paged-kv-cache.md) | KV 캐시를 고정 크기 블록으로 쪼개고 블록 테이블로 간접 참조(PagedAttention) | kv-cache-memory, memory-capacity | 1 |
| [`prefix-cache-block-hash`](../ontology/techniques/prefix-cache-block-hash.md) | 블록 내용+부모 블록 해시 체인으로 접두사 KV 재사용, 참조 수 0 블록은 LRU 퇴출 후보 | algorithmic-complexity, kv-cache-memory | 1 |
| [`radix-tree-prefix-cache`](../ontology/techniques/radix-tree-prefix-cache.md) | 토큰 열을 기수 트리 키로 KV 페이지를 공유, 노드 분할·lock_ref·정책별 퇴출(LRU/LFU/FIFO) | algorithmic-complexity, kv-cache-memory | 1 |

## speculative-decoding

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`gated-speculation`](../ontology/techniques/gated-speculation.md) | 이득일 때만 켜는 추측 실행(MTP 초안 + 손익 게이트) | iteration-count | 1 |
| [`speculative-rejection-sampling`](../ontology/techniques/speculative-rejection-sampling.md) | 초안 토큰을 목표 모델 한 번으로 검증하고 확률비 u<p/q 로 수락, 거절 시 잔여 분포에서 재표본 | latency-bound, memory-bandwidth | 1 |

## env-vectorization

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`async-subprocess-vecenv-shared-memory`](../ontology/techniques/async-subprocess-vecenv-shared-memory.md) | 하위 프로세스 벡터 환경, 관측은 공유 메모리에 직접 쓰고 파이프로는 스칼라(보상·비용·종료)만 | python-overhead, serialization, wallclock-eval-cost | 3 |
| [`async-partial-batch-recv`](../ontology/techniques/async-partial-batch-recv.md) | num_envs 중 먼저 끝난 batch_size 개만 모아 반환(비동기 배치) | load-imbalance, straggler, tail-latency | 1 |
| [`torch-batched-linear-env`](../ontology/techniques/torch-batched-linear-env.md) | 이산화 선형 상태공간을 torch 배치 행렬곱으로 N 개 동시 스텝 | pcie-transfer, python-overhead | 1 |

## lazy-auxiliary-compute

| 기법 | 이름 | 병목 | 저장소 |
|---|---|---|---|
| [`cheap-feasibility-precheck`](../ontology/techniques/cheap-feasibility-precheck.md) | 비싼 해석 전에 기하 제약 검사로 무효 설계 배제, 속도 줄여 재시도 | wallclock-eval-cost | 1 |

