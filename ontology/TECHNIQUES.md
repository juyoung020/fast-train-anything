# 기법 id 목록 (씨앗, v0.1)
새 기법은 저장소 기록에 `new: true`로 추가 → `tfa build`가 여기 병합. 같은 기법이면 기존 id 재사용.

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
