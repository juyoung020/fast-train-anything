# fta-prof 기능 체크리스트

근거와 상세는 `docs/PROFILER_REFERENCES.md` Part 3을 본다. 형식: `기능 — 방식 — 목표 오버헤드 — 목표 측정 시간`.
기본 원칙: sampling 우선, 기본 경로에서 replay 금지, steady-state에서 시작해 수렴하면 멈춤, 스트리밍 분석, attach/detach, 사후 일괄 심볼화.
목표 수치는 설계 목표이며 아직 측정한 값이 아니다.

## GPU
- [ ] GPU kernel/memcpy 타임라인 — CUPTI Activity, 버퍼 풀 — <3% — 2~10 s
- [ ] CUDA API·launch trace — 최소 domain Callback — <5% (짧은 창) — 2 s
- [ ] CUDA graph 추적(graph·node) — Activity + capture/launch 훅 — <3% — 2~10 s
- [ ] op ↔ kernel 연결 — correlation ID + 외부 Python 스택 (nsys `--pytorch=functions-trace-shapes`처럼 shape는 이진 payload로) — <2% — 측정과 동시
- [ ] kernel 단위 HW counter — 1 pass 최소 집합, 정밀 replay는 상위 N개만 — 1 pass <10%, replay는 예산 안 — +5~20 s(선택)
- [ ] 장치 counter 시계열 — PM sampling + 장치 metric (AMD는 rocprofv3 device-wide counter sampling / SPM beta 경로, ROCm 7.14+/10.x) — <2% — 2~10 s
- [ ] PC·warp stall sampling — continuous PC sampling — <5% — 2~5 s
- [ ] SASS/명령 단위 지표 — PC→SASS 매핑, SASS Metrics는 1~2 kernel — <5% / 선택 시 고비용 — +5 s
- [ ] kernel 내부 구간 시간 — globaltimer 매크로 + PM sampling — <3% — 2 s
- [ ] SOL compute vs memory 판정 — 1 pass counter + 셰이프 FLOP·byte — 0 (추가 비용 없음) — 측정과 동시
- [ ] 계층 roofline — 천장 1회 실측 캐시 + kernel 점 추정 — 0 — 천장 최초 1회 30 s, 이후 0
- [ ] GPU 메모리·OOM 스냅샷 — allocator 이벤트 + segment 지도 — <1% — 상시
- [ ] 장치·throttle·환경 지문 — NVML/드라이버 질의 — <0.1% — 0.1 s

## 학습 수준 분석
- [ ] step 경계 자동 검출 — 주기 패턴·optimizer 훅 — <0.5% — 3 step 이내
- [ ] steady-state 자동 시작·정지 — 변화점 + CV + CI 반폭 — 0 — 수렴 시 즉시(기본 예산 10 s)
- [ ] step 시간 분해(compute/comm/memcpy/idle) — 스트리밍 구간 연산 — 0 — 측정과 동시
- [ ] comm-comp overlap — stream 구간 합·교집합 — 0 — 측정과 동시
- [ ] GPU idle 원인 분류 — launch 시각 대 kernel 시작 비교 — 0 — 측정과 동시
- [ ] critical path — 실시간 DAG + 최장 경로 — 0 — 종료 후 <100 ms
- [ ] what-if / causal 시뮬레이션 — DAG 재생 — 0 — 종료 후 <1 s
- [ ] launch-bound·CUDA graph 진단 — kernel 수·간격·dispatch 시간 — 0 — 측정과 동시
- [ ] 멀티 rank 집계·straggler 탐지 — rank 요약 병합 — <0.5% — 측정과 동시

## CPU
- [ ] CPU 스택 sampling (Linux) — perf_event ring buffer + 사후 DWARF unwind — <1% @ 99 Hz, <3% @ 999 Hz — 2~10 s
- [ ] CPU 스택 sampling (Windows) — ETW 커널 세션, 대체 Suspend/GetThreadContext — <2% — 2~10 s
- [ ] Python frame 복원 — `_Py_DebugOffsets`/버전 표로 외부 읽기, CPython 3.12~3.15 및 free-threaded 빌드 포함(py-spy 0.4.4 기준) — 대상 ~0% — 측정과 동시
- [ ] native+Python 병합 스택 — 인터프리터 frame 위치에 삽입 — <2% — 측정과 동시
- [ ] GIL 보유·대기 — GIL 상태 읽기 — ~0% — 측정과 동시
- [ ] off-CPU·대기 원인(깨운 스택 포함) — sched_switch/wakeup, ETW ReadyThread — <2% — 2~10 s
- [ ] run-queue 지연 — 스케줄 이벤트 히스토그램 — <1% — 2~10 s
- [ ] lock contention — futex/Wait 대기 + 깨운 스택 — <2% — 2~10 s
- [ ] CPU 메모리 할당 — 지수 간격 확률 sampling — <2% — 2~10 s
- [ ] CPU PMU counter·TMA L1~L2 — perf_event group + multiplex 보정 — <1% — 1~5 s
- [ ] Intel PT 짧은 창(선택) — 스냅샷 모드 — <10% (창 동안만) — 10~100 ms

## 수집 인프라
- [ ] attach/detach — injection + cuptiFinalize, 외부 attach — 비측정 시 0 — attach <1 s
- [ ] 상주 데몬 + 원격 트리거("다음 N step") — IPC — <0.1% — 요청 즉시
- [ ] 상시 경량 모드 — 저주파 sampling + 장치 metric — <1% — 상시
- [ ] 순환 버퍼 + 이상 step 트리거 저장 — 링버퍼 — <1% — 이상 시 직전 구간
- [ ] 오버헤드 예산 제어 루프 — 자체 비용 측정 → 빈도 조절 — 예산 이하 보장 — 상시
- [ ] 계측 zone API — rdtsc + thread-local SPSC queue + 정적 위치 — zone당 <10 ns — —
- [ ] TSC ↔ GPU globaltimer 시계 보정 — 주기적 calibration — ~0 — 측정 시작 시 <10 ms
- [ ] 사후 일괄 심볼화 — 자체 ELF/DWARF/PDB 파서, 주소 정렬, 캐시 — 대상 0 — 종료 후 <1 s(캐시 적중 시)

## 출력·판정
- [ ] findings JSON(판정, 근거, 신뢰도, 예상 이득, 조치) — TOML 규칙 엔진 — 0 — 종료 후 <100 ms
- [ ] (선택) agent 도구 노출 — findings·수집 명령을 MCP 도구로 제공(VTune 2026 AI agent/MCP 참고) — 0 — —
- [ ] (선택) OTLP profiles 출력 — OpenTelemetry Profiles(2026 public alpha) 호환 — 0 — 종료 후
- [ ] Perfetto 호환 trace — 직접 protobuf 인코딩(interning, delta) — 0 — 스트리밍
- [ ] flamegraph·계층 트리·상위 경로 텍스트 — 접힌 스택 — 0 — 종료 후 <100 ms
- [ ] 프로그램식 질의 — 열 지향 이벤트 저장소 — 0 — 즉시
- [ ] trace diff / 전후 비교 — 정규화 비교 — 0 — <1 s
- [ ] 통계적 판정(개선/회귀/구분 불가) — bootstrap CI + Mann-Whitney — 0 — 수렴 시 종료
- [ ] 정확성 검사 — 범위 밖, compute-sanitizer 권고만 — — —
