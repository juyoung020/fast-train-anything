# 네이티브(C/C++·Rust) 측정·계측 도구 조사

목적: (a) 사용자 C/C++/Rust 프로그램의 소스를 손대지 않고 함수 경계 입력/출력·상태·RNG·타이밍을 잡는 **C++ recorder**, (b) 네이티브 프로그램을 재는 **fta-prof** 설계를 위해 성숙한 도구를 정리한다. 가져다 쓰지 않고 우리 것을 새로 만든다. 여기서는 배울 점만 뽑는다.

표기:
- **[1차]** 공식 문서·저장소·논문에 근거한 내용.
- **[2차]** 블로그·발표·커뮤니티 측정, 또는 조사자 경험치. 재현 측정 전에는 믿지 말 것.
- 오버헤드 숫자는 워크로드에 따라 크게 달라진다. 범위로만 본다.
- 이번 조사는 사내 문서 작성 시점(2026-12) 기준 기억과 공개 문서에 근거한다. 버전이나 최신 기능은 구현 착수 전에 각 저장소에서 다시 확인해야 한다.

---

## 1. 컴파일러 계측 (재컴파일 필요, 소스 수정 불필요)

| 도구 | 하는 일 / 메커니즘 | 오버헤드 | 플랫폼 | 배울 점 |
|---|---|---|---|---|
| **LLVM XRay** (`-fxray-instrument`) | 함수 진입/종료에 NOP sled를 심고, 실행 중 `__xray_patch()`로 sled를 트램펄린 호출로 바꾼다. 꺼 두면 NOP만 남는다. `-fxray-instruction-threshold=N`으로 작은 함수는 제외한다. `xray-log-mode=xray-basic/xray-fdr`(Flight Data Recorder: 링버퍼), `llvm-xray account/convert/graph`로 분석한다. 함수 인자 1개 로깅(`[[clang::xray_log_args(1)]]`)과 custom event도 지원한다. [1차: llvm.org/docs/XRay.html, XRayExample] | 꺼짐 시 거의 0(NOP 몇 바이트). 켜짐 시 호출당 수십 ns 수준 [2차] | Linux x86_64/AArch64 위주. Windows는 미지원 [1차] | **런타임에 on/off 가능한 sled + 링버퍼(FDR) + 임계값으로 작은 함수 제외**. recorder의 기본 모델로 가장 적합하다. |
| **`-finstrument-functions`** (GCC/Clang) | 모든 함수 진입/종료에 `__cyg_profile_func_enter(this_fn, call_site)`/`_exit`를 삽입한다. `-finstrument-functions-exclude-file-list`, `-exclude-function-list`, `no_instrument_function` 속성으로 제외한다. Clang은 inline 후에 삽입하는 `-finstrument-functions-after-inlining`도 있다. [1차: GCC Instrumentation Options, Clang docs] | 함수당 항상 호출이 생겨 작은 함수가 많으면 2~10배 [2차] | Linux/macOS/MinGW. clang-cl에서도 동작 | 인터페이스는 단순하지만 **주소만 넘겨 준다**. 인자 값은 받을 수 없어서 DWARF/PDB와 ABI 지식으로 다시 읽어야 한다. inline 이후 삽입 옵션은 측정 왜곡을 줄인다. |
| **MSVC `/Gh` `/GH`** | `/Gh`는 함수 프롤로그에서 `_penter`, `/GH`는 에필로그에서 `_pexit`를 호출한다. 사용자가 naked 함수로 구현해야 하고, 레지스터를 직접 보존해야 한다. [1차: learn.microsoft.com /Gh, /GH] | -finstrument-functions와 비슷 | Windows(MSVC) | **Windows에서 재컴파일 기반 recorder를 만드는 유일한 표준 경로.** 인자는 스택과 레지스터(x64: RCX/RDX/R8/R9)에서 직접 꺼내야 한다. |
| **`-pg`** (gprof/mcount) | 함수 프롤로그에 `mcount`(`__fentry__` with `-mfentry`)를 넣어 call graph와 SIGPROF 샘플을 기록한다. Linux 커널 ftrace도 같은 hook을 쓴다. [1차: GCC docs, gprof manual] | 중간. gprof의 시간 귀속은 부정확하다(자식 시간을 평균으로 나눔) [1차: gprof manual] | Linux | `-mfentry` + `-mnop-mcount` + `-mrecord-mcount` 조합(**NOP 자리를 기록해 두고 나중에 패치**)은 ftrace가 증명한 방식이다. gprof의 시간 귀속 방식은 따라 하지 말 것. |
| **SanitizerCoverage** (`-fsanitize-coverage=trace-pc-guard,func,trace-cmp,...`) | 함수/basic block/edge 단위로 `__sanitizer_cov_trace_pc_guard(guard*)` 콜백을 넣는다. guard 배열을 모듈 로드 시 초기화(`__sanitizer_cov_trace_pc_guard_init`)한다. `trace-cmp`는 비교 피연산자, `trace-div`/`trace-gep`도 있다. `pc-table`로 PC→함수 매핑을 얻는다. libFuzzer/AFL++의 기반이다. [1차: clang.llvm.org/docs/SanitizerCoverage.html] | func 수준이면 낮음, edge+cmp면 2배 이상 [2차] | Clang(Linux/macOS/Windows clang-cl), Rust(`-C instrument-coverage`와 별개로 `-Z sanitizer`/`-C llvm-args`) | **guard 배열 방식(첫 호출 후 guard=0으로 꺼서 "한 번만" 기록)**은 커버리지 수집 비용을 거의 0으로 만든다. 입력 값 관측(`trace-cmp`)은 recorder의 "어떤 값이 분기를 갈랐나" 기록에 쓸 수 있다. |
| **`-fpatchable-function-entry=N[,M]`** (GCC 8+/Clang) | 함수 시작 앞뒤에 N바이트 NOP를 남기고 위치를 `__patchable_function_entries` 섹션에 기록한다. 커널 live patch, arm64 ftrace에 쓰인다. [1차: GCC/Clang attribute docs] | 꺼짐 시 NOP 비용만 | Linux 위주. Clang은 COFF에서도 일부 지원 [2차, 확인 필요] | XRay보다 가벼운 **"훅 자리만 확보" 방식**. 런타임 패처는 직접 써야 한다. 우리 recorder가 자체 런타임을 가질 거라면 이 방식이 가장 단순하고 이식성이 좋다. |
| **MSVC `/hotpatch`, `/FUNCTIONPADMIN`** | 함수 첫 명령을 2바이트 이상으로 만들고 앞에 패딩을 둬서 hotpatch(`mov edi,edi` + jmp)를 가능하게 한다. x64는 기본 hotpatchable. [1차: MS docs] | 0 | Windows | Detours/MinHook이 기대는 전제. Windows에서 재컴파일 없이 패치할 때 참고. |
| **Rust: `-Z instrument-mcount`, `-C instrument-coverage`, `#[instrument]`** | nightly `-Z instrument-mcount`는 `-pg` 상당이고, `-C instrument-coverage`는 LLVM source-based coverage(카운터)다. `-Z instrument-xray`도 nightly에 있다. [1차: rustc unstable book] | 위와 같음 | Linux 위주 | Rust 대상은 **nightly 플래그 의존 = 깨지기 쉬움**. 안정 경로는 proc-macro(`tracing::instrument`)이나 binary 계측이다. |

## 2. 바이너리 계측 (재컴파일 불필요)

| 도구 | 메커니즘 | 오버헤드 | 플랫폼 | 배울 점 |
|---|---|---|---|---|
| **Intel Pin** | JIT 방식 DBI. 코드를 trace 단위로 코드 캐시에 다시 쓰고, Pintool이 `RTN_InsertCall(IPOINT_BEFORE/AFTER, IARG_FUNCARG_ENTRYPOINT_VALUE, IARG_FUNCRET_EXITPOINT_VALUE)`로 함수 인자와 반환값을 받는다. [1차: Pin User Guide] | 빈 Pintool 1.x~2배, 함수 수준 분석 2~10배, 명령 수준은 수십 배 [2차] | Linux/Windows x86/x64. 클로즈드 소스(무료) | **IARG_FUNCARG / FUNCRET API 설계가 recorder 인터페이스의 좋은 모델**이다. 반환 지점 계측은 tail call, 예외, longjmp에서 깨진다는 점을 문서가 명시한다. |
| **DynamoRIO** | 오픈소스 DBI. basic block을 코드 캐시로 복사하고 계측한다. `drwrap`(함수 wrap: pre/post 콜백, 인자/반환값 접근), `drsyms`(PDB/DWARF 심볼), `drmemtrace`(메모리 트레이스, 오프라인 분석), `drcachesim`, `drltrace`(라이브러리 호출 추적). Dr. Memory도 이 위에서 돈다. [1차: dynamorio.org docs] | 빈 클라이언트 10~30%, drwrap 함수 단위로 가벼운 편, 메모리 트레이스는 수십 배 [2차] | **Windows/Linux x86/x64/AArch64 모두** | Windows+Linux 양쪽에서 재컴파일 없이 함수 경계 인자를 잡는 가장 현실적인 레퍼런스. **drwrap의 "post 콜백을 위한 return address 치환 + 예외/longjmp 처리" 로직을 반드시 공부**할 것. drmemtrace의 "기록은 단순히, 분석은 오프라인으로" 구조도 따라 할 만하다. |
| **Frida** | 대상 프로세스에 에이전트(QuickJS/V8)를 주입하고, `Interceptor.attach`(인라인 훅: 프롤로그를 트램펄린으로 교체)와 `Stalker`(코드 재작성 DBI)를 쓴다. Gum은 C 라이브러리로 JS 없이 쓸 수도 있다. [1차: frida.re/docs] | Interceptor 훅당 µs 수준(JS 콜백일 때), Gum C 콜백은 훨씬 낮음 [2차] | Windows/Linux/macOS/iOS/Android | **런타임 attach + 크로스플랫폼 인라인 훅 엔진(Gum)**의 레퍼런스. JS 콜백은 핫 함수에서 너무 느리다. 우리 recorder의 훅 본문은 네이티브여야 한다. |
| **uprobes / USDT / eBPF** (bpftrace, bcc, libbpf) | uprobe는 지정 주소에 int3를 넣는 커널 기능이고, uretprobe는 반환 주소를 치환한다. USDT는 소스에 정적 프로브(NOP + ELF note `.note.stapsdt`)를 둔다. eBPF 프로그램이 인자 레지스터를 읽어 링버퍼(`BPF_MAP_TYPE_RINGBUF`)로 보낸다. [1차: kernel docs uprobetracer, bpftrace docs] | uprobe 1회당 ~1–3 µs(커널 트랩 왕복) [2차]. 최근 커널에서 uprobe 최적화(syscall 기반 uretprobe 등)가 들어가는 중 [2차, 확인 필요] | **Linux 전용** | 핫 함수에는 너무 비싸다. 대신 "**운영 중인 프로세스에 무수정 attach**"와 "**ELF note로 프로브 위치를 바이너리에 실어 보내는 USDT 규약**"은 배울 만하다. |
| **Microsoft Detours** | 대상 함수 첫 명령 몇 개를 트램펄린으로 옮기고 jmp로 덮는다. `DetourTransactionBegin/AttachCommit`으로 모든 스레드를 멈춘 뒤 원자적으로 패치한다. `withdll.exe`/`DetourCreateProcessWithDlls`로 시작 시 DLL을 주입한다. MIT 라이선스. [1차: github.com/microsoft/Detours wiki] | 훅당 jmp 2번 수준(ns) | Windows x86/x64/ARM64 | **트랜잭션 패치(스레드 정지 후 IP가 패치 영역 안에 있으면 옮겨 줌)**가 핵심 안전장치다. 우리 Windows recorder의 attach 방식 레퍼런스. |
| **MinHook** | Detours와 같은 원리의 경량 x86/x64 인라인 훅 라이브러리(BSD). 명령 길이는 자체 디스어셈블러(HDE)로 계산한다. [1차: github.com/TsudaKageyu/minhook] | ns 수준 | Windows | 최소 구현이 얼마나 작을 수 있는지 보여 주는 예. RIP-relative 명령 재배치, 짧은 함수 처리 같은 엣지 케이스 목록으로 쓸 것. |
| **ETW (Event Tracing for Windows)** / **TraceLogging** | 커널·런타임 이벤트와 샘플 프로파일(PMC 포함), 컨텍스트 스위치, 스택워크. WPR/WPA로 수집·분석한다. [1차: MS docs] | 샘플링 수준으로 낮음 | Windows | Windows에서 fta-prof 샘플링의 **1순위 데이터 소스**. 별도 드라이버가 필요 없다. |

## 3. 기록-재생 / 하드웨어 트레이싱

| 도구 | 메커니즘 | 오버헤드 | 플랫폼 | 배울 점 |
|---|---|---|---|---|
| **rr** (Mozilla) | 비결정성 입력(syscall 결과, 시그널, rdtsc 등)만 기록하고, 스레드를 한 코어에 직렬화한다. 시그널 타이밍은 HW 성능 카운터(retired conditional branches)로 맞춘다. 재생은 gdb로 하고 reverse execution을 지원한다. [1차: rr-project.org, USENIX ATC'17 "Engineering Record And Replay For Deployability"] | 논문 기준 많은 워크로드에서 1.2~2배 이하, 멀티스레드 병렬성은 잃는다 [1차 논문] | Linux x86_64(Intel, 최신 AMD Zen 일부, AArch64 일부) | **"전체 상태 말고 비결정 입력만 기록하면 재생으로 상태를 다시 만든다"**는 원리. 우리 recorder에서 RNG/시간/IO를 경계에서 가로채 기록하는 설계와 같은 철학이다. |
| **Pernosco** | rr 기록을 클라우드에서 전부 재생하고 모든 상태를 DB로 인덱싱하는 "omniscient debugger". [1차: pernos.co] | 기록은 rr과 같음 | Linux(rr 기반) | **"기록 한 번, 질의는 오프라인으로 무제한"**. 값의 출처(dataflow)를 따라가는 UI는 diff 실패를 설명하는 데 쓸 수 있다. |
| **UndoDB / LiveRecorder** (Undo.io) | 상용. JIT 계측 기반 비결정 이벤트 기록과 reverse debugging. 멀티프로세스, 공유메모리를 지원한다. [1차: undo.io 문서, 상세는 비공개] | 2~5배 [2차, 벤더 주장] | Linux | 공유메모리/멀티스레드 기록 문제를 상용으로 푼 사례. 상세 메커니즘은 공개돼 있지 않다. |
| **Time Travel Debugging (TTD)** (WinDbg) | 명령 단위 CPU 에뮬레이션 방식으로 전체 실행을 `.run` 트레이스에 기록하고, WinDbg에서 역실행한다. 트레이스는 LINQ 스타일 데이터 모델(`dx @$cursession.TTD.Calls("mod!func")`)로 질의해 **특정 함수의 모든 호출과 인자/반환값을 뽑을 수 있다**. `TTD.exe` 독립 실행 레코더도 있다. [1차: learn.microsoft.com TTD docs] | 10~20배 이상, 트레이스가 크다(GB 단위) [1차 문서가 "significant"라고 명시, 수치는 2차] | **Windows** | **Windows에서 무수정으로 "함수 X의 모든 호출 입출력"을 얻는 가장 쉬운 기존 경로.** `TTD.Calls` 질의 모델(호출 = 레코드, 필드 = 파라미터/반환값/시간 위치)은 recorder 출력 스키마의 좋은 레퍼런스. 핫 루프에는 너무 느리다. |
| **Intel PT** (Processor Trace) | CPU가 분기 결과를 압축 패킷(TNT/TIP)으로 메모리에 기록하고, 디코더(libipt)가 바이너리와 맞춰 실행 경로를 복원한다. 데이터 값은 기록하지 않는다(PTWRITE 명령으로 명시적인 값만 기록 가능). [1차: Intel SDM Vol.3 ch.32, libipt] | 수 % 이하(트레이스 대역폭이 병목) [2차] | Intel CPU. Linux perf(`intel_pt//`), Windows는 ipt.sys/WinIPT 등 제한적 | **제어 흐름은 거의 공짜로, 값은 안 된다**. 타이밍과 호출 트리는 PT로, 값은 별도 훅으로라는 분리. PTWRITE는 값 로깅 hook으로 흥미롭다. |
| **magic-trace** (Jane Street) | Intel PT를 링버퍼 모드로 돌리다가 트리거(함수 진입 등) 시 마지막 수십 ms를 덤프하고, Perfetto 형식 함수 호출 타임라인으로 만든다. [1차: github.com/janestreet/magic-trace] | ~2–10% [1차 README 주장] | Linux, Intel | **"항상 켜 둔 링버퍼 + 트리거 스냅숏"** UX와 Perfetto 출력. fta-prof의 "느린 한 번" 포착 모드로 가져올 만하다. |
| **AMD IBS / ARM CoreSight·ETE/TRBE / ARM SPE** | AMD는 PT 대응이 없고 IBS 샘플링(명령 단위 지연·주소)을 쓴다. ARM은 ETM/ETE 트레이스와 SPE 샘플링. [1차: 벤더 매뉴얼] | 낮음 | 각 CPU | 하드웨어 트레이스는 벤더마다 다르다. fta-prof는 **샘플링을 기본으로 하고 HW 트레이스는 선택 기능**으로 둬야 한다. |

## 4. 프로파일러

| 도구 | 메커니즘 | 오버헤드 | 플랫폼 | 배울 점 |
|---|---|---|---|---|
| **perf** (Linux) | `perf_event_open`으로 PMU 카운터와 샘플링. 스택은 frame pointer, DWARF(`--call-graph dwarf`: 스택 복사본 + 오프라인 unwind), LBR로 얻는다. `perf stat`, `perf record/report`, `perf trace`, `perf c2c`. [1차: perf wiki, man pages] | 4 kHz 샘플링 시 ~1–5% [2차] | Linux | **스택 복사 후 오프라인 unwind**(DWARF 모드)가 frame pointer 없는 빌드를 다루는 표준 방법. 2024년 이후 Fedora/Ubuntu가 frame pointer를 기본으로 켠 흐름도 참고할 만하다 [2차]. |
| **samply** | Rust로 만든 샘플링 프로파일러. macOS(mach), Linux(perf_event), **Windows(ETW)**를 지원하고 Firefox Profiler UI로 결과를 연다. `samply record ./prog`. [1차: github.com/mstange/samply] | 낮음 | Win/Linux/macOS | **크로스플랫폼 샘플링을 Rust 한 코드베이스로**, 출력은 기존 뷰어 포맷(Firefox Profiler 처리 프로파일)으로 하는 구조. fta-prof의 직접적인 설계 레퍼런스. 소스를 읽어 볼 가치가 가장 크다. |
| **Intel VTune** | 샘플링(OS timer, PMU EBS), Hotspots/Microarchitecture(Top-down TMA)/Memory Access/Threading 분석. ITT API로 사용자 task/frame 표시. 무료. [1차: Intel docs] | 낮음 | Win/Linux, Intel 위주(AMD는 일부 기능만) | **Top-down Microarchitecture Analysis(TMA)** 분류(Frontend/Bad Spec/Backend/Retiring)를 보고서에 넣는 방식. ITT API 같은 **얇은 마커 API**. |
| **AMD uProf** | AMD PMU/IBS 샘플링, power 프로파일링. [1차: AMD docs] | 낮음 | Win/Linux | AMD에서 PMU를 쓰려면 이것이나 perf밖에 없다. 벤더별 카운터 이름 매핑이 필요하다. |
| **Superluminal** | 상용. 샘플링(ETW 등 고빈도) + 선택적 계측 이벤트(`PerformanceAPI_BeginEvent`)를 한 타임라인에서 병합한다. [1차: superluminal.eu docs] | 낮음 | Windows(+Xbox/PS, Linux 일부) | **샘플링과 계측 구간을 한 타임라인에 겹쳐 보여 주기**. 우리 fta-prof + recorder 결과를 합칠 때의 UX 목표. |
| **Tracy** | 프레임 프로파일러. `ZoneScoped` 매크로(수동 계측) + 샘플링(ETW/perf) + 메모리/락/GPU/컨텍스트 스위치. 로컬 TLS lock-free 큐에 rdtsc 타임스탬프를 쓰고 별도 스레드가 압축 전송한다. 존당 수 ns. [1차: github.com/wolfpld/tracy, tracy.pdf 매뉴얼] | 존당 ~2–5 ns [1차 매뉴얼 주장] | Win/Linux/macOS/Android | **rdtsc + 스레드 로컬 큐 + 비동기 직렬화 + 압축 스트리밍**. 저오버헤드 이벤트 기록 경로의 최고 레퍼런스. 매뉴얼의 "타이머 품질 점검(invariant TSC 확인)" 절도 그대로 가져올 것. |
| **Optick** | 게임용 계측 프로파일러(매크로 존 + ETW 스위치/샘플링). [1차: github.com/bombomby/optick] | 낮음 | Windows 중심 | Tracy와 비슷. 유지보수가 느슨하다 [2차]. |
| **Remotery** | 단일 C 파일 계측 프로파일러. 웹소켓으로 브라우저 뷰어에 보낸다. [1차: github.com/Celtoys/Remotery] | 낮음 | 크로스 | **단일 파일 드롭인 런타임**. 우리 recorder 런타임을 사용자 빌드에 끼워 넣는 방법의 참고. |
| **puffin** (Embark) | Rust 계측 프로파일러. `profile_function!()`/`profile_scope!()`, 전역 on/off 플래그 1개로 꺼짐 시 비용 ~0, egui 뷰어. [1차: github.com/EmbarkStudios/puffin] | 꺼짐 시 원자 로드 1회 | 크로스 | **전역 플래그 1개로 계측을 거의 공짜로 끄기**. |
| **cargo-flamegraph** | perf(Linux)/dtrace(macOS)/**Windows는 blondie(ETW) 또는 dtrace for Windows**로 샘플링 후 inferno로 SVG flamegraph를 만든다. [1차: github.com/flamegraph-rs/flamegraph] | perf와 같음 | 크로스 | 기존 수집기 위의 얇은 래퍼. **release 빌드에서 `debug = true`(심볼) 설정을 안내**하는 UX. |
| **pprof-rs** | 프로세스 내부 SIGPROF 샘플러(setitimer). 시그널 핸들러에서 backtrace(frame pointer 또는 libunwind)를 떠서 pprof protobuf/flamegraph로 낸다. [1차: github.com/tikv/pprof-rs] | 낮음 | Linux/macOS(Windows 미지원) | 시그널 핸들러 안의 async-signal-safety 문제(할당, 락)와 그 회피책을 보여 준다. 출력은 **pprof 포맷 = 업계 공용 교환 포맷**. |
| **coz** | **Causal profiling**. 한 코드 줄을 "가상으로 빠르게" 만들기 위해 다른 스레드를 그만큼 멈추고, 처리량 progress point(`COZ_PROGRESS`)의 변화를 측정해 "이 줄을 X% 빠르게 하면 전체가 Y% 빨라진다"는 그래프를 낸다. [1차: SOSP'15 "Coz: Finding Code that Counts with Causal Profiling"] | 수십 % [1차 논문] | Linux | **"핫한 곳" 말고 "고치면 실제로 빨라지는 곳"**을 찾는다. 멀티스레드 C++에서 port 대상 순위를 매길 때 가장 중요한 아이디어. fta-prof의 차별점 후보. |
| **heaptrack** | `LD_PRELOAD`로 malloc/free 등을 가로채 스택과 함께 기록하고, 오프라인으로 누수·임시 할당·피크를 분석한다. [1차: github.com/KDE/heaptrack] | 2~10배 [2차] | Linux | 할당 추적을 **trace 파일 + 오프라인 집계**로 분리하고, 스택은 중복 제거(trie)해서 저장한다. |
| **bytehound** | Rust로 만든 메모리 프로파일러. LD_PRELOAD 방식, 커스텀 unwinder, 웹 UI와 스크립팅. [1차: github.com/koute/bytehound] | 중간 | Linux | 빠른 unwinding을 위한 **unwind 결과 캐시**. 유지보수는 정체됨 [2차]. |
| **dhat-rs** | Rust `#[global_allocator]`로 할당을 계측해 DHAT 뷰어 포맷을 낸다. 테스트에서 할당 수를 assert할 수 있다. [1차: docs.rs/dhat] | 큼(테스트 용도) | 크로스(Windows 포함) | **"할당 횟수 = 회귀 테스트 assert 대상"**. Rust 대상은 global allocator 교체로 무수정 계측이 가능하다. |
| **Valgrind / Callgrind / Cachegrind** | VEX IR로 바꿔 계측하는 DBI. Callgrind는 명령 수(Ir)와 호출 그래프, 선택적으로 캐시/분기 시뮬레이션. Cachegrind는 Ir/캐시 시뮬레이션(최신 버전은 캐시 시뮬레이션이 기본 꺼짐). **결정적 카운트**를 낸다. [1차: valgrind.org manual] | 20~100배 [1차 문서는 "large", 수치는 2차] | Linux/macOS 일부. Windows 미지원 | **시간 대신 명령 수를 세면 노이즈 없는 회귀 감지**가 된다. CI용 측정에 쓴다. |
| **iai-callgrind** (현 **Gungraun**으로 개명) | Rust 벤치를 Callgrind 아래에서 실행해 Ir/캐시 이벤트를 결정적으로 비교한다. [1차: github.com/iai-callgrind → gungraun, 2025 개명은 2차 확인 필요] | Callgrind와 같음 | Linux | **결정적 벤치 + 기준선 대비 diff**. fta-prof의 "측정 처음·끝 1회" 원칙에서 노이즈를 줄이는 보조 지표. |
| **Criterion.rs** | 워밍업 → 반복 횟수 자동 결정 → 선형 회귀 + bootstrap 신뢰구간 → 이전 기준선과 유의성 비교. [1차: bheisler.github.io/criterion.rs/book] | - | 크로스 | **통계 방법론**(이상치 분류, bootstrap CI, 변화 유의성 판정)을 그대로 가져올 것. |
| **divan** | 속성 기반(`#[divan::bench]`) Rust 벤치. 샘플 크기 자동 결정, timer 정밀도 측정, **할당 카운트(AllocProfiler)**, 인자/스레드 수 매트릭스를 지원한다. [1차: github.com/nvzqz/divan] | - | 크로스 | **타이머 정밀도를 먼저 재고 반복 수를 맞춘다**, 할당 수를 시간과 함께 보고한다. |
| **Google Benchmark** (C++) | `BENCHMARK()` 등록, 반복 수 자동 결정, `DoNotOptimize`/`ClobberMemory`, 복잡도(BigO) 추정, JSON 출력과 `compare.py`(U-test). [1차: github.com/google/benchmark] | - | 크로스 | C++ 쪽 표준. **최적화 제거 방지 장벽**과 JSON 비교 도구. |
| **Windows Performance Toolkit (WPR/WPA)**, **Visual Studio Profiler** | ETW 기반 CPU 샘플링, 계측(VS의 `/PROFILE` 링크 후 계측) [1차: MS docs] | 낮음 | Windows | 우리 Windows 경로는 ETW를 직접 읽거나(Rust `ferrisetw` 등) WPR 프로파일을 재사용한다. |

## 5. Rust 고유

| 도구 | 메커니즘 | 배울 점 |
|---|---|---|
| **tracing** crate | `span!`/`event!` + `#[instrument]` proc-macro가 함수 인자를 `Debug`/`Value`로 필드에 기록한다. Subscriber/Layer로 출력을 분리하고, callsite마다 `Interest` 캐시로 꺼진 span의 비용을 ~0으로 만든다. [1차: docs.rs/tracing] | **인자 자동 캡처 proc-macro + callsite별 정적 활성화 캐시**. Rust 대상 recorder는 "사용자 코드 수정 없이" 원칙 때문에 직접 쓰기 어렵다. 대신 빌드 시 우리가 같은 속성을 자동 주입하는 방식(소스 변환은 우리 빌드 단계에서만)을 고려한다. |
| **tracing-tracy**, tracing-chrome, tracing-flame | tracing span을 Tracy/Chrome trace(Perfetto)/flamegraph로 보낸다. [1차] | **하나의 이벤트 모델 → 여러 뷰어 포맷** 어댑터 구조. |
| **measureme** / rustc `-Z self-profile` | rustc 자체 프로파일러. 이벤트를 3개 mmap 파일(events/strings/string_index) 같은 컴팩트 바이너리로 쓰고, 문자열은 인턴해 ID로 참조한다. `summarize`, `crox`(Chrome trace), `flamegraph` 도구. [1차: github.com/rust-lang/measureme] | **문자열 인턴 + 고정 크기 이벤트 레코드 + 쓰기 전용 mmap 파일**. recorder 로그 포맷으로 거의 그대로 적용할 수 있다. |
| **`#[global_allocator]` 교체**, `std::alloc::System` 래핑 | 할당 계측을 사용자 코드 수정 없이 하려면 빌드 시 주입이 필요하다. [1차: std docs] | Rust 메모리 측정 경로. |
| **cargo-instruments**, **cargo-show-asm**, **cargo-llvm-lines** | Instruments 연동, 함수별 asm, 단형화로 커진 LLVM IR 줄 수. [1차] | 보고서에 "핫 함수의 asm/IR 크기"를 붙이는 보조 기능. |

## 6. 2025–2026 동향 (모두 [2차], 구현 전 재확인 필요)

- **Frame pointer 기본화**: Fedora 38+, Ubuntu 24.04가 배포판 패키지를 `-fno-omit-frame-pointer`로 빌드한다. 시스템 라이브러리까지 FP unwinding이 가능해졌다. Rust도 `-C force-frame-pointers=yes`가 안정 옵션이다.
- **SFrame**: binutils의 경량 unwind 포맷. 커널 perf의 SFrame 기반 user stack unwind 지원 작업이 2025년에 진행됐다. DWARF CFI보다 단순해 샘플링 unwinding에 유리하다.
- **Perfetto**가 트레이스 교환 포맷의 사실상 표준이 되어 가는 중이다(magic-trace, samply 일부, Chrome, Android). Firefox Profiler 포맷과 pprof도 함께 쓰인다.
- **uprobe 성능 개선**: 리눅스 6.x 후반에 uretprobe syscall 경로, uprobe 배치 attach 등이 들어갔다.
- **iai-callgrind → Gungraun 개명**, **divan** 확산, **CodSpeed**(Callgrind/시뮬레이션 기반 CI 벤치 SaaS, Rust·C++ 지원)가 "CI에서 결정적 성능 회귀 감지"의 상용 사례다.
- **Windows**: Microsoft의 오픈소스 **ETW 기반 도구**(UIforETW 계열), Rust `ferrisetw`, samply의 Windows 지원으로 Linux perf 대응 경로가 생겼다. TTD 레코더는 독립 실행형(`TTD.exe`) 배포가 늘었다.
- **Rust의 `-Z instrument-xray`**(nightly), `-C instrument-coverage`의 MC/DC 실험이 진행 중이다.

## 7. 차분/회귀 테스트가 C++ 상태를 잡는 방법

| 사례 | 방법 | 배울 점 |
|---|---|---|
| **JSBSim** check cases / `tests/` | Python 테스트(`CheckOutputRegression`, `TestCase` 기반)가 스크립트(XML)로 비행 시나리오를 돌린다. 출력 CSV(`<output>` 디렉티브로 지정한 property들)를 **기준 CSV와 허용오차로 비교**한다. 상태는 property tree(`fdm['position/h-sl-ft']`)라는 **이름 기반 상태 표면**으로 노출된다. [1차: github.com/JSBSim-Team/jsbsim tests/] | **상태 = 이름 붙은 property 집합**이라는 추상화. 시뮬레이터가 이미 상태를 열거할 수 있게 해 두면 recorder가 구조체를 해석할 필요가 없다. 비교는 **값마다 허용오차**. |
| **Golden file / snapshot** (insta(Rust), ApprovalTests.cpp, Catch2/GoogleTest + 파일 비교) | 출력을 직렬화해 저장하고, 다음 실행과 비교한다. 바뀌면 사람이 승인(`cargo insta review`). [1차: insta.rs, approvaltests] | **승인 워크플로**와 **비결정 필드 마스킹(redaction)**. |
| **Characterization tests** (Feathers, *Working Effectively with Legacy Code*) | 레거시 코드의 현재 동작을 그대로 고정한다. [1차 서적] | 우리 recorder의 목적과 정확히 같다. |
| **Differential testing** (Csmith, 컴파일러 간 비교), **N-version / shadow** | 같은 입력을 두 구현에 넣어 비교한다. 부동소수는 ULP/상대오차 비교. [1차: Csmith PLDI'11] | 비교기는 **타입별 허용오차 + NaN/부호 있는 0 규칙**이 명시돼야 한다. |
| **MuJoCo / Bullet / ODE 회귀 테스트** | 결정적 시뮬레이션에서 해시나 수치 비교. 부동소수 결정성을 위해 컴파일 플래그(FMA, `-ffast-math` 금지)를 고정한다. [2차] | **빌드 플래그와 CPU 기능도 기록 대상**이다. 같은 입력이어도 FMA 유무로 결과가 갈린다. |
| **rr / TTD 기반 "기록 후 질의"** | 실패 실행을 통째로 기록하고 나중에 함수 호출을 뽑는다. | recorder 출력이 부족할 때의 백업 경로. |

---

## 8. 우리 C++ recorder와 fta-prof가 가져갈 것

### C++/Rust recorder
1. **2단 경로**: (a) 기본은 재컴파일 계측. Clang/GCC는 `-fpatchable-function-entry`(또는 XRay sled)로 NOP 자리만 확보하고 우리 런타임이 대상 함수만 패치한다. MSVC는 `/Gh /GH` + `/hotpatch`. Rust는 같은 LLVM 플래그(`-C llvm-args`/`-Z`)를 쓰되 안정 채널에서는 아래 (b)로 간다. (b) 재컴파일이 불가하면 **바이너리 인라인 훅**(Detours/MinHook 방식 트랜잭션 패치, Linux는 같은 방식 직접 구현). DBI(DynamoRIO급)는 무겁기 때문에 만들지 않는다.
2. **인자/반환값 해석은 디버그 정보로**: `__cyg_profile`/`_penter`는 주소만 준다. DWARF/PDB에서 함수 시그니처와 타입 레이아웃을 읽어 ABI(SysV x64, Win64, AArch64 AAPCS)대로 레지스터와 스택에서 값을 꺼내고, 포인터는 타입 정보로 깊이 제한을 두고 따라간다. API 모양은 Pin의 `IARG_FUNCARG/FUNCRET`, 반환 처리는 DynamoRIO `drwrap`(return address 치환 + 예외/longjmp/tail call 대응)을 따른다.
3. **비결정 입력은 경계에서 가로챈다**(rr 철학): `rand/random/std::mt19937` 시드, `<random>` 엔진 상태, `time/clock_gettime/QueryPerformanceCounter/rdtsc`, 파일·환경변수. 전체 상태 대신 "재생에 필요한 최소 입력"을 기록한다.
4. **상태 표면은 명시적 이름 집합**(JSBSim property tree 방식): 대상 앱이 상태 열거 방법(전역/싱글턴/구조체 루트)을 갖고 있으면 그것을 쓰고, 없으면 DWARF로 지정한 루트 구조체를 덤프한다.
5. **기록 포맷**: measureme 방식(문자열 인턴 + 고정 크기 레코드 + 스레드별 append-only 버퍼) + Tracy 방식(rdtsc 타임스탬프, TLS lock-free 큐, 별도 스레드 압축). 링버퍼 모드(XRay FDR/magic-trace)를 둔다.
6. **샘플링 기록**: 핫 함수는 처음 N회와 이후 1/k 샘플만 기록한다(SanitizerCoverage guard처럼 "충분하면 끄기").
7. **빌드 환경도 기록**: 컴파일러/버전/플래그(FMA, fast-math), CPU 기능. 비교기는 타입별 허용오차(ULP/상대오차, NaN·-0 규칙)를 갖는다.
8. **출력 스키마**는 TTD `Calls` 모델처럼 "호출 = 레코드(함수 ID, 스레드, 시작/끝 시각, 인자, 반환값, 부모 호출 ID)"로 둔다.

### fta-prof (네이티브)
1. **샘플링이 기본**: Linux는 `perf_event_open`, Windows는 ETW(공식 API 직접), macOS는 나중에. samply의 구조(Rust 단일 코드베이스, OS별 수집기, 공통 프로파일 모델)를 참고한다.
2. **unwinding**: frame pointer 우선, 없으면 스택 복사 + 오프라인 DWARF/PDB unwind(perf `--call-graph dwarf` 방식). SFrame도 대비한다. 빌드 안내에 `-fno-omit-frame-pointer`, `-C force-frame-pointers=yes`, `debug = 1`을 넣는다.
3. **출력 포맷**: 내부 모델 하나에서 pprof, Perfetto/Chrome trace, Firefox Profiler로 내보낸다. 자체 뷰어보다 어댑터를 둔다.
4. **"고칠 가치" 지표**: coz식 causal profiling(가상 가속)을 멀티스레드 대상에 선택 기능으로 넣어, port 대상 순위를 핫스팟이 아닌 **예상 전체 가속**으로 매긴다.
5. **결정적 보조 지표**: Linux CI에서는 Callgrind 방식 명령 수를 함께 보고한다(시간 노이즈 제거). 메모리는 할당 횟수와 피크를 시간과 같이 보고한다(divan/dhat).
6. **통계**: Criterion 방식 워밍업, 반복 수 자동 결정, bootstrap CI. 단, 우리 원칙("측정은 처음·끝 1회")에 맞춰 **1회 세션 안에서 충분한 반복**으로 신뢰구간을 낸다. 타이머 정밀도와 invariant TSC를 먼저 점검한다(Tracy/divan).
7. **선택 기능**: Intel PT 링버퍼 + 트리거 스냅숏(magic-trace)으로 "가끔 느린 호출"을 잡는다. TMA 분류(VTune 방식)는 PMU가 있을 때만 보조로 넣는다.
8. **계측 + 샘플링 한 타임라인**(Superluminal): recorder의 함수 경계 이벤트와 fta-prof 샘플을 같은 시계(TSC)로 맞춰 합친다.
