# fta-prof 기능 체크리스트

근거와 상세는 `docs/PROFILER_REFERENCES.md` Part 3을 본다. 형식: `기능 — 방식 — 목표 오버헤드 — 목표 측정 시간`, 그 뒤 `→` 다음이 현재 상태.
기본 원칙: sampling 우선, 기본 경로에서 replay 금지, steady-state에서 시작해 수렴하면 멈춤, 스트리밍 분석, attach/detach, 사후 일괄 심볼화.
목표 수치는 설계 목표다. 실측 값은 상태 칸에 측정 조건과 함께 적었다(RTX 5070 Ti, Windows 11, `tools/fta-prof/tests/fixtures/gpu_step.cu`).

표시: `[x]` 구현 + 이 저장소의 테스트로 확인, `[~]` 일부만 구현했거나 구현은 있으나 이번 점검에서 동작을 확인하지 않음, `[ ]` 없음.

## GPU
- [x] GPU kernel/memcpy 타임라인 — CUPTI Activity, 버퍼 풀 — <3% — 2~10 s → fta-gpu-trace 주입 라이브러리. 고정 fixture에서 CUPTI 자체 보고 비용 0.2~0.4 %, steady-state까지 약 3 s.
- [x] CUDA API·launch trace — 최소 domain Callback — <5% (짧은 창) — 2 s → runtime/driver API 레코드(위 비용에 포함).
- [~] CUDA graph 추적(graph·node) — Activity + capture/launch 훅 — <3% — 2~10 s → kernel 레코드에 graph node id만 기록. capture/launch 훅과 graph 워크로드 검증 없음.
- [~] op ↔ kernel 연결 — correlation ID + 외부 Python 스택 (nsys `--pytorch=functions-trace-shapes`처럼 shape는 이진 payload로) — <2% — 측정과 동시 → correlation ID로 API→kernel 연결(Perfetto flow, DAG launch 간선). Python op 스택·shape 연결은 없음.
- [~] kernel 단위 HW counter — 1 pass 최소 집합, 정밀 replay는 상위 N개만 — 1 pass <10%, replay는 예산 안 — +5~20 s(선택) → fta-gpu-metrics range profiler + `run --mode deep`(다른 담당). 이번 점검에서 확인하지 않음.
- [~] 장치 counter 시계열 — PM sampling + 장치 metric (AMD는 rocprofv3 device-wide counter sampling / SPM beta 경로, ROCm 7.14+/10.x) — <2% — 2~10 s → NVML 시계열(클럭·전력·온도·사용률)은 기본 경로에 있음. fta-gpu-metrics `pmsamp` 모듈은 있으나 기본 경로 연결·검증 안 됨. AMD 없음.
- [~] PC·warp stall sampling — continuous PC sampling — <5% — 2~5 s → fta-gpu-metrics `pcsamp`(다른 담당), 이번 점검에서 확인하지 않음.
- [~] SASS/명령 단위 지표 — PC→SASS 매핑, SASS Metrics는 1~2 kernel — <5% / 선택 시 고비용 — +5 s → fta-gpu-metrics `sass` + fta-gpu-static 정적 명령 믹스. 이번 점검에서 확인하지 않음.
- [~] kernel 내부 구간 시간 — globaltimer 매크로 + PM sampling — <3% — 2 s → 파일 형식과 Rust 리더(`fta-instr::region`, 합성 데이터 테스트)만. CUDA 쪽 매크로 헤더·GPU 검증 없음.
- [x] SOL compute vs memory 판정 — 1 pass counter + 셰이프 FLOP·byte — 0 (추가 비용 없음) — 측정과 동시 → counter 또는 계약서 bytes/FLOPs ÷ 실측 시간. 천장이 캐시돼 있으면 실측 천장 기준.
- [~] 계층 roofline — 천장 1회 실측 캐시 + kernel 점 추정 — 0 — 천장 최초 1회 30 s, 이후 0 → 천장 실측: DRAM copy 740 GB/s, L2 copy 2,300 GB/s, FP32 FFMA 45.7 TFLOP/s, 프로브 77 ms, 기기별 디스크 캐시(`%LOCALAPPDATA%\fta-prof\ceilings`). L1 천장은 실측이 아니라 스펙 추정. kernel 점은 L1/L2/DRAM bytes counter(`roofline::ROOFLINE_METRICS`)가 있을 때만 계층별로 나온다. deep 측정 세트에 아직 이 counter가 없어서, 지금은 계약서 DRAM bytes가 있는 kernel만 점이 생긴다.
- [ ] GPU 메모리·OOM 스냅샷 — allocator 이벤트 + segment 지도 — <1% — 상시
- [x] 장치·throttle·환경 지문 — NVML/드라이버 질의 — <0.1% — 0.1 s → fta-nvml(클럭, throttle 사유, 전력, 온도, PCIe), SM 수는 CUPTI DEVICE 레코드에서 `Meta.sm_count`로.

## 학습 수준 분석
- [x] step 경계 자동 검출 — 주기 패턴·optimizer 훅 — <0.5% — 3 step 이내 → NVTX 구간 우선, 없으면 kernel 순서 주기. optimizer 훅은 없음.
- [~] steady-state 자동 시작·정지 — 변화점 + CV + CI 반폭 — 0 — 수렴 시 즉시(기본 예산 10 s) → warm-up 5 step 버림 + 20 step CV < 2 % 또는 평균 95 % CI 반폭 < 2 %. 변화점 검출은 없음. 모든 측정 경로(run, attach, daemon)가 같은 `steady::supervise_loop`로 예산·steady-state를 지킨다(단위 테스트 + 예산 e2e 테스트). 실측: fixture `run` 2.8 s, GPU `attach` 2.6 s에 steady-state 정지(예산 20~30 s).
- [x] step 시간 분해(compute/comm/memcpy/idle) — 스트리밍 구간 연산 — 0 — 측정과 동시 → compute / copy(겹침·안 겹침) / GPU idle / host sync. 통신(NCCL) 항목은 없음.
- [~] comm-comp overlap — stream 구간 합·교집합 — 0 — 측정과 동시 → copy-compute 겹침만. 통신 겹침은 없음.
- [x] GPU idle 원인 분류 — launch 시각 대 kernel 시작 비교 — 0 — 측정과 동시 → idle gap별 직전 API, gap 동안의 API, 호스트 스레드 스택.
- [x] critical path — 실시간 DAG + 최장 경로 — 0 — 종료 후 <100 ms → `dag.rs`: 스레드 순서, stream 순서, launch(correlation), sync 대기 간선으로 만든 DAG를 측정 종료 후 재생해 최장 경로를 되짚는다. fixture에서 재생 오차 1.7~2.4 %, 21k 노드. 실시간이 아니라 사후 계산이다. 모르는 cross-stream event 대기는 모델에 없다.
- [x] what-if / causal 시뮬레이션 — DAG 재생 — 0 — 종료 후 <1 s → Daydream 방식: `kernel:<re>:<x>`, `api:<re>:<x>`, `cpu:<x>`, `memcpy:<x>`, `remove:gpu-idle|sync|memcpy`, `finding:<id>`. finding의 예상 이득도 이 재생으로 줄인다. CLI 한 번(로드+분석+재생) 약 140 ms(release, 21k 노드).
- [~] launch-bound·CUDA graph 진단 — kernel 수·간격·dispatch 시간 — 0 — 측정과 동시 → `small-kernel-launch-bound` 규칙 + what-if `api:launch:0.1`. graph 사용 여부 진단은 없음.
- [ ] 멀티 rank 집계·straggler 탐지 — rank 요약 병합 — <0.5% — 측정과 동시

## CPU
- [~] CPU 스택 sampling (Linux) — perf_event ring buffer + 사후 DWARF unwind — <1% @ 99 Hz, <3% @ 999 Hz — 2~10 s → fta-cpu-prof `linux.rs`(다른 담당), 이 PC(Windows)에서는 확인 못 함.
- [~] CPU 스택 sampling (Windows) — ETW 커널 세션, 대체 Suspend/GetThreadContext — <2% — 2~10 s → 두 경로 모두 있음. fta-prof e2e에서 샘플 수집 확인. fta-cpu-prof 자체 fixture 테스트 3개(샘플링 속도·lock·sleep)는 지금 실패 중(다른 담당 작업 중).
- [~] Python frame 복원 — `_Py_DebugOffsets`/버전 표로 외부 읽기, CPython 3.12~3.15 및 free-threaded 빌드 포함(py-spy 0.4.4 기준) — 대상 ~0% — 측정과 동시 → 3.13/3.14만. 3.12·3.15·free-threaded 없음.
- [~] native+Python 병합 스택 — 인터프리터 frame 위치에 삽입 — <2% — 측정과 동시 → Python frame이 스택에 들어가고 분석기·flamegraph가 사용. 삽입 위치 정확도는 검증 안 함.
- [~] GIL 보유·대기 — GIL 상태 읽기 — ~0% — 측정과 동시 → 대기 사유 `gil` 분류만. GIL 보유 상태 읽기는 없음.
- [~] off-CPU·대기 원인(깨운 스택 포함) — sched_switch/wakeup, ETW ReadyThread — <2% — 2~10 s → 대기 사유 분류 있음. 깨운 쪽 스택은 확인 안 함. flamegraph에 `[wait: 사유]` 프레임으로 표시.
- [ ] run-queue 지연 — 스케줄 이벤트 히스토그램 — <1% — 2~10 s → runnable 초과 비율만 있고 지연 히스토그램은 없음.
- [~] lock contention — futex/Wait 대기 + 깨운 스택 — <2% — 2~10 s → 대기 사유·스택 기반 규칙. 깨운 스택 없음.
- [ ] CPU 메모리 할당 — 지수 간격 확률 sampling — <2% — 2~10 s
- [~] CPU PMU counter·TMA L1~L2 — perf_event group + multiplex 보정 — <1% — 1~5 s → Linux IPC·캐시 미스 counter. TMA 없음.
- [ ] Intel PT 짧은 창(선택) — 스냅샷 모드 — <10% (창 동안만) — 10~100 ms

## 수집 인프라
- [~] attach/detach — injection + cuptiFinalize, 외부 attach — 비측정 시 0 — attach <1 s → `launch`(주입 후 dormant)로 띄운 프로세스는 `attach`로 GPU trace 창을 켰다 끈다(GPU e2e 확인). 아무 프로세스에나 CPU+NVML attach. CUPTI를 나중에 붙이는 것과 cuptiFinalize detach는 없음.
- [~] 상주 데몬 + 원격 트리거("다음 N step") — IPC — <0.1% — 요청 즉시 → `fta-prof daemon` + `fta-prof trigger <dir> capture|stop`(파일 IPC, 다음 사이클에 처리). "다음 N step"이 아니라 다음 trace 창 하나를 저장한다.
- [~] 상시 경량 모드 — 저주파 sampling + 장치 metric — <1% — 상시 → daemon이 dormant 주입 + 짧은 trace 창을 듀티 사이클로 돈다. fixture에서 대상 쪽 평균 비용 0.1~0.3 %. 데몬 안에 CPU sampling·NVML은 없음.
- [x] 순환 버퍼 + 이상 step 트리거 저장 — 링버퍼 — <1% — 이상 시 직전 구간 → step 시간 링 + 최근 trace 창 링. 창 중앙값이 기준의 1.2배를 넘고 Mann-Whitney p < 0.01이면 직전 창들을 전체 분석해 `anomaly-N/`에 저장, 그 수준을 새 기준으로 삼는다. GPU e2e: 8 s 뒤 step이 15.5 → 31.5 ms로 느려지자 저장됨.
- [x] 오버헤드 예산 제어 루프 — 자체 비용 측정 → 빈도 조절 — 예산 이하 보장 — 상시 → trace 창마다 CUPTI overhead 레코드 + callback 시간으로 비용을 재고(EWMA) 꺼 둘 시간을 정해 평균이 `--overhead` 이하가 되게 한다. fta-prof 프로세스 자신의 CPU 사용은 이 계산에 없다.
- [~] 계측 zone API — rdtsc + thread-local SPSC queue + 정적 위치 — zone당 <10 ns — — → `tools/fta-instr` `zone` 모듈(Rust `zone!` 매크로 + C ABI `fta_zone_begin/end`, 스레드별 SPSC 링, 5 ms 수집 스레드, 꽉 차면 버리고 RESET 표시). 단위 테스트 통과. 실측(9950X): zone당 14~16 ns — 목표 10 ns 미달. 원인: Zen 5에서 rdtsc 1회가 6.7 ns(zone당 2회). fta-prof run 연결 안 됨.
- [~] TSC ↔ GPU globaltimer 시계 보정 — 주기적 calibration — ~0 — 측정 시작 시 <10 ms → `fta-instr::clock`: TSC↔host(QPC) 최소제곱 보정, 시작 4 ms, 50 ms 뒤 예측 오차 124 ns(테스트 통과). GPU globaltimer 쪽은 오프셋 보간 코드와 단위 테스트만 있고 GPU 측 ping-pong(`fta_region.cuh`)은 아직 없음. globaltimer 해상도 32 ns 실측.
- [~] 사후 일괄 심볼화 — 자체 ELF/DWARF/PDB 파서, 주소 정렬, 캐시 — 대상 0 — 종료 후 <1 s(캐시 적중 시) → fta-cpu-prof에 PE/PDB 심볼화. ELF/DWARF와 캐시 여부는 확인 안 함.

## 출력·판정
- [x] findings JSON(판정, 근거, 신뢰도, 예상 이득, 조치) — TOML 규칙 엔진 — 0 — 종료 후 <100 ms → `Finding.confidence / expected_gain / action`이 모델에 들어감(옛 파일도 읽힘). 규칙은 TOML이 아니라 Rust 규칙 표. 예상 이득은 DAG what-if로 줄인다.
- [x] (선택) agent 도구 노출 — findings·수집 명령을 MCP 도구로 제공(VTune 2026 AI agent/MCP 참고) — 0 — — → `fta-prof mcp`: run, launch, attach, daemon, trigger, static, report, diff, whatif, findings, flame, roofline, result.
- [ ] (선택) OTLP profiles 출력 — OpenTelemetry Profiles(2026 public alpha) 호환 — 0 — 종료 후
- [x] Perfetto 호환 trace — 직접 protobuf 인코딩(interning, delta) — 0 — 스트리밍 → `trace.perfetto-trace`, 자체 protobuf 인코더, 이름·카테고리 interning, 증분 clock(64)으로 delta timestamp, API→kernel flow. Perfetto trace_processor v59.1로 열어 오류 통계 0, slice·flow 6,661·counter·CPU instant 확인. 측정 중 스트리밍이 아니라 종료 후 한 번에 쓴다. 같은 fixture에서 Chrome JSON 7.8 MB 대비 4.2 MB.
- [x] flamegraph·계층 트리·상위 경로 텍스트 — 접힌 스택 — 0 — 종료 후 <100 ms → `cpu.folded`/`gpu.folded`, 자체 SVG writer(`flame-cpu.svg`, `flame-gpu.svg`), `fta-prof flame <dir>`이 상위 경로와 들여쓴 트리 출력.
- [ ] 프로그램식 질의 — 열 지향 이벤트 저장소 — 0 — 즉시
- [x] trace diff / 전후 비교 — 정규화 비교 — 0 — <1 s → step당 정규화한 kernel·NVTX 구간 비교, finding 추가/해결.
- [x] 통계적 판정(개선/회귀/구분 불가) — bootstrap CI + Mann-Whitney — 0 — 수렴 시 종료 → step 시간과 변한 kernel마다 Mann-Whitney U(양측, α 0.01) + 중앙값 비 95 % bootstrap CI, faster/slower/indistinguishable.
- [ ] 정확성 검사 — 범위 밖, compute-sanitizer 권고만 — — —
