# fta-prof 참고 도구·기법 조사 (2026-12-12 기준)

> 목적: `fta-prof`(Rust/C++/CUDA, CPU+GPU, ML 학습용)를 **외부 도구·crate에 의존하지 않고 직접 새로 설계해 구현**하기 위한 참고 자료.
> 각 항목은 "무엇을 측정하는가"와 "어떻게 측정하고 어떻게 빠르게 유지하는가(메커니즘·자료구조·오버헤드 기법)", 그리고 "우리가 다시 구현할 것"에 초점을 둔다. 라이선스는 참고로만 적었다(코드를 가져오지 않으므로 아이디어 참고에는 제한이 없다).
> 표기: **[확인]** = 웹의 1차 출처로 버전·날짜를 확인함(2026-12-12 재검증). **[정정·확인]** = 이전 기록이 틀려 1차 출처대로 고침. **[확인 불가]** = 1차 출처를 찾지 못함.
> 각 항목 형식: 링크 / 최신 / 언어 / 측정 / 메커니즘 / 오버헤드 / 재구현할 것

---

## 1. GPU 프로파일러·트레이서

### 1.1 NVIDIA Nsight Systems (nsys)
- 링크: https://docs.nvidia.com/nsight-systems/ReleaseNotes/
- 최신: 2026.5.1(2026-09-10 공지) **[확인]**: Rubin(GR100) metric, CUDA 13.4, CUDA work queue(channel) 정보, kernel의 Tile IR/SIMT 실행 모델 표시, `cudaProfilerStop()` 종료 시 다중 프로세스 CUPTI 버퍼 flush 개선 (https://forums.developer.nvidia.com/t/nsight-systems-2026-5-1-desktop-server-x86-64-arm-sbsa-arm64-native-and-x64-emulation-release-announcement/382869). `--pytorch=functions-trace-shapes`로 PyTorch 함수 호출과 tensor shape를 이진 payload로 저장한다. 2026.2에서는 hardware trace를 켜면 device-launched CUDA graph를 node 단위로 trace한다. 2026.1은 Python 3.14 sampling을 지원한다. 2025.6.1은 CUDA Graph host-function node trace, system-wide CUDA trace scope, timeline tooltip·events view의 Python sampling backtrace 개선을 넣었다. 2025.2는 Python 3.13과 Blackwell용 **hardware 기반 저오버헤드 CUDA trace(beta)** 를 넣었다.
- 언어: C++ (독점, 무료)
- 측정: CPU IP/backtrace sampling, OS runtime(pthread·futex·I/O), CUDA API·kernel·memcpy·memset, CUDA graph(graph 단위 또는 node 단위), NVTX range, cuBLAS/cuDNN, NCCL, MPI/UCX, GPU metrics sampling(SM active, issue, Tensor active, DRAM·PCIe·NVLink BW), context switch, Python backtrace·GIL, NIC/storage.
- 메커니즘: `LD_PRELOAD`/injection 라이브러리(`libToolsInjection*.so`)를 대상 프로세스에 넣어 CUPTI Activity/Callback API로 CUDA 이벤트를 수집한다. CPU sampling은 Linux perf_event(cycles 주기)로 하고, Windows에서는 ETW를 쓴다. GPU metrics는 장치 전역 PM counter를 고정 주기(최대 약 200 kHz)로 sampling한다. Python backtrace는 sampling 시점에 인터프리터 frame을 외부에서 읽는다. CPU와 GPU 시간은 CUPTI 타임스탬프와 CLOCK_MONOTONIC_RAW를 정렬한다. 결과는 `.nsys-rep`(QDSTRM)로 쓰고, SQLite/Arrow로 export한다.
- 오버헤드: CUDA trace는 kernel당 μs 미만~수 μs이고, 작은 kernel이 많으면 커진다. Blackwell hardware trace는 GPU가 타임스탬프를 직접 기록해 launch당 비용을 줄인다. 후처리(`nsys stats`, export)가 수 분 걸리는 것이 약점이다.
- 재구현할 것: ① `--capture-range=nvtx|cudaProfilerApi` + `--duration`처럼 **구간 한정 캡처** ② 장치 metric의 저주파 시계열 ③ graph/node 단위 trace 선택 ④ Python 콜스택과 CUDA launch의 연결 ⑤ `nsys analyze` expert rule(과도한 sync, 작은 memcpy, pageable memcpy, GPU idle gap) ⑥ `nsys recipe`(여러 rank 보고서 집계). 후처리 없이 **수집 중 바로 요약하는 스트리밍 분석기**로 차별화한다.

### 1.2 NVIDIA Nsight Compute (ncu)
- 링크: https://docs.nvidia.com/nsight-compute/ReleaseNotes/
- 최신: 2026.4.0 **[확인]**: PM sampling 지표와 rule 수정, Rubin UTCMMA PM sampling section 개명. 2025.4는 CUDA tile workload profiling, Tile section, Source page의 nvdisasm식 symbol label을 넣었다 **[확인]**. 2025.4.1은 PM sampling으로 warp sampling(stall) 수집을 추가했고, 기본 stall 표시를 "Not Issued" 변형으로 바꿨다 **[확인]**. 2025.1은 Metric Details에 PM sampling 지표를 표시한다 **[확인]**.
- 측정: kernel 단위 HW counter 수천 개, SOL(compute/memory throughput %), roofline(계층), memory workload chart, occupancy, launch stats, source/PTX/SASS 단위 warp-state sampling(stall reason), PM sampling timeline(kernel 내부 시간축), instruction mix, NVLink, rule 기반 권고.
- 메커니즘: CUPTI Profiler/Range Profiler API를 쓴다. counter 수가 HW 레지스터보다 많아 **kernel replay**를 한다: 메모리 상태를 저장·복원하며 같은 kernel을 여러 pass 실행하고, 다른 모드로 application replay와 range replay도 있다. warp sampling은 SM이 주기적으로 warp 하나를 골라 PC와 stall reason을 버퍼에 기록하는 HW 기능이다(1 pass). PM sampling은 장치 counter를 kernel 실행 중 고정 간격으로 읽는다(1 pass). section 파일(`.section` protobuf 텍스트)이 수집 metric을 정의하고, Python rule이 결과를 평가한다.
- 오버헤드: replay 때문에 kernel당 10~1000배 느리다. clock을 base로 고정하고 cache를 flush한다.
- 재구현할 것: **replay 없는 1 pass 모드**(PC sampling + PM sampling + 1 pass로 얻을 수 있는 최소 counter 집합)를 기본으로 삼는다. SOL 계산식, warp stall 분류 계층, section/rule을 데이터로 정의하는 구조를 가져온다. 정밀 replay는 사용자가 지정한 상위 kernel 몇 개에만 예산 안에서 실행한다.

### 1.3 CUPTI (CUDA Profiling Tools Interface)
- 링크: https://docs.nvidia.com/cupti/ , 샘플: CUDA toolkit `extras/CUPTI/samples`
- 최신: CUPTI 13.4(CUDA 13.4.1 GA 동반, 구성표상 CUPTI 13.4.58) **[확인]** https://docs.nvidia.com/cuda/archive/13.4.1/cuda-toolkit-release-notes/index.html , https://forums.developer.nvidia.com/t/cuda-profiler-tools-interface-cupti-13-4-is-now-available/383026
- 하위 API와 메커니즘:
  - **Activity API**: 드라이버가 kernel, memcpy, memset, sync, overhead, NVTX, graph 레코드를 tool이 준 버퍼(`cuptiActivityRegisterCallbacks`의 bufferRequested/bufferCompleted)에 비동기로 채운다. GPU 타임스탬프는 GPU globaltimer로 찍히고, `correlationId`로 API 호출과 연결된다. `CONCURRENT_KERNEL` 모드는 kernel 직렬화를 피한다. 버퍼는 큰 블록을 미리 잡아 두고 `cuptiActivityFlushAll`로 회수한다.
  - **Callback API**: driver/runtime API 진입·종료, resource(context/module/stream 생성), sync, NVTX에 동기 콜백을 건다. 비용은 호출당 수백 ns이므로 필요한 domain만 켠다.
  - **PC Sampling API**(continuous): SM별 HW가 주기(2^N cycle)마다 warp PC와 stall reason을 기록한다. CUPTI가 이를 모아 함수·PC별 stall 카운트로 집계한다. kernel 직렬화가 없다.
  - **PM Sampling API**: 장치 PM counter를 시간 간격으로 하드웨어 버퍼에 기록한다. 1 pass로 시계열을 얻는다.
  - **Range Profiler / Profiler Host API**: 사용자가 정한 range(또는 kernel) 단위로 counter를 수집한다. config image를 만들고, pass가 여러 번 필요하면 replay한다.
  - **SASS Metrics API**(CUDA 12.4+): SASS 명령별 실행 수·메모리 transaction 등을 kernel patching으로 수집한다. 오버헤드가 있으므로 선택적으로 쓴다.
  - **Checkpoint API**: device 메모리 상태를 저장·복원해 tool이 직접 replay할 수 있게 한다.
  - **cuptiFinalize / detach**: 실행 중 CUPTI를 떼어 오버헤드를 0으로 되돌린다. `CUDA_INJECTION64_PATH`로 attach한다.
- 오버헤드: Activity(kernel+memcpy) 1~5%, PC sampling은 주기에 비례, Range profiler는 pass 수에 비례.
- 재구현할 것: 우리 GPU 수집기의 기반이다. 직접 `cupti.h` FFI를 작성한다. 레코드는 **zero-copy로 파싱해 고정 크기 내부 이벤트로 변환**하고, 버퍼 풀을 재사용한다. 수 초만 붙였다 떼는 **attach→수집→finalize 주기**를 구현한다.

### 1.4 NVIDIA DLProf와 그 후계
- 링크: (DLProf는 2021년 이후 중단)
- 측정·메커니즘: nsys trace를 TF/PyTorch op에 매핑하고 Tensor Core 사용 여부·expert 권고를 냈다.
- 후계: nsys의 PyTorch NVTX 자동 주석(`--pytorch=autograd-nvtx`) + `nsys recipe` **[확인]**. 현재 `--pytorch` 값은 `autograd-nvtx`, `autograd-shapes-nvtx`, `functions-trace`, `functions-trace-shapes`(기본 none)이다. https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- 재구현할 것: "Tensor Core를 쓸 수 있는데 안 쓴 op" 판정(dtype·shape 정렬 조건 검사)과 op→kernel 매핑 표.

### 1.5 Nsight Deep Learning Designer
- 링크: https://developer.nvidia.com/nsight-dl-designer
- 최신: 2026.2 **[정정·확인]**(2025.1~2025.5 이후). 2026.2는 TensorRT for RTX profiling, profiling 보고서의 layer 표 CSV·요약 JSON CLI 추출을 넣었고, 2025.2는 profiler 보고서에 TensorRT layer 계층을 넣었다. https://docs.nvidia.com/nsight-dl-designer/ReleaseNotes/index.html
- 측정: ONNX 모델 편집 + TensorRT 엔진의 layer별 지연 profiling.
- 메커니즘: TensorRT profiler 콜백(`IProfiler::reportLayerTime`)으로 layer 시간을 받는다.
- 관련성: 추론 위주라 낮다. **layer 단위 시간 표를 그래프 위에 겹쳐 보이는 UX**만 참고한다.

### 1.6 compute-sanitizer
- 링크: https://docs.nvidia.com/compute-sanitizer/
- 최신: Compute Sanitizer 2026.4(CUDA 13.4 동반) **[확인]**: `--nvtx-include/--nvtx-exclude`로 NVTX 기반 kernel 필터, memcheck의 cudaResizeSharedMemory 지원. 2026.3은 Rubin·Windows on ARM 지원. https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html
- 측정: memcheck(경계 밖 접근), racecheck(shared memory race), initcheck, synccheck, 누수.
- 메커니즘: kernel을 JIT 시점에 계측(binary patching)하고, 모든 메모리 접근에 검사 코드를 넣는다. Sanitizer API(`sanitizer.h`)로 callback과 patch를 공개한다.
- 오버헤드: 10~100배 이상.
- 재구현할 것: 성능 도구가 아니다. 다만 **Sanitizer API의 patch 기능을 써서 경량 계측(예: kernel 진입·종료 카운터만 넣기)** 을 직접 구현할 수 있다는 점이 핵심이다. NVBit보다 공식적인 경로다.

### 1.7 HTA (Holistic Trace Analysis)
- 링크: https://github.com/facebookresearch/HolisticTraceAnalysis
- 최신: v0.6.1 (2026-04-21), 활발 **[정정·확인]** https://github.com/facebookresearch/HolisticTraceAnalysis/releases
- 언어: Python (MIT)
- 측정: rank별 temporal breakdown(compute/non-compute/idle), **idle time을 host wait·kernel wait·other로 분류**, comm-comp overlap, kernel 분포와 상위 kernel, CUDA kernel launch 통계(launch 지연, 짧은 kernel, 긴 launch), memory bandwidth, queue length(stream별 대기 kernel 수), augmented counters, trace diff, critical path.
- 메커니즘: Kineto JSON을 pandas DataFrame으로 바꾸고, 문자열은 symbol table로 intern한다. stream별 이벤트를 시간순 정렬해 구간 합집합과 교집합을 계산한다(overlap). idle은 직전 kernel 종료와 다음 kernel 시작 사이를 보고, 그 사이 CPU launch 시점과 비교해 분류한다. critical path는 CPU op 의존성, launch 간선, stream 순서, sync 간선으로 DAG를 만들고 최장 경로를 찾는다.
- 오버헤드: 오프라인 분석이며 trace 크기에 비례(수십 MB에 수 초~수십 초).
- 재구현할 것: 지표 정의(idle 분류, overlap %, launch 지연 분포, queue length)를 Rust로 **수집 중 스트리밍 계산**한다. critical path를 그대로 재구현해 what-if 계산의 기반으로 쓴다.

### 1.8 PyTorch Profiler / Kineto
- 링크: https://github.com/pytorch/kineto , https://pytorch.org/docs/stable/profiler.html
- 최신: PyTorch 2.15.0 (2026-10-28) 동반 **[정정·확인]** https://github.com/pytorch/pytorch/releases
- 측정: ATen op(CPU), CUDA kernel, memcpy, 메모리 할당·해제, input shape, Python stack, 모듈 계층, FLOPs 추정, NCCL collective 메타데이터.
- 메커니즘: ATen dispatcher에 `RecordFunction` 콜백(전역 + thread-local, sampling 확률 지원)을 걸어 op 진입·종료를 기록한다. GPU 이벤트는 CUPTI Activity로 받고, op와 kernel은 correlation ID(external correlation push/pop)로 연결한다. 이벤트는 thread-local append-only 버퍼(`AppendOnlyList`, 블록 할당)에 저장한다. Python 함수는 `PyEval_SetProfile` 계열 trace로 잡는다. `schedule(wait, warmup, active, repeat)`로 step 창을 정하고, `on_trace_ready`로 Chrome JSON을 쓴다. dynolog 연동 시 외부 IPC 요청으로 on-demand trace를 받는다.
- 오버헤드: op당 수 μs. record_shapes·with_stack·profile_memory를 켜면 크게 늘어 수십 %가 될 수 있다.
- 재구현할 것: ① step 창 스케줄 ② **op→kernel correlation 스택** ③ thread-local 블록 버퍼 ④ 셰이프 기반 FLOPs 계산(matmul/conv/attention 공식) ⑤ 메모리 timeline. 우리는 Python 쪽 계측을 최소화하고 외부 sampling + dispatcher 콜백 일부로 비용을 줄인다.

### 1.9 Perfetto
- 링크: https://perfetto.dev , https://github.com/google/perfetto
- 최신: v59.1 (2026-10-27), 잦은 릴리스 **[확인]** https://github.com/google/perfetto/releases
- 측정: 포맷·수집기·UI·분석기 통합. Linux ftrace(sched_switch, 주파수, irq), heapprofd, callstack sampling, Android.
- 메커니즘: TracePacket protobuf 스트림을 쓴다. **interned data**(이름·콜스택을 ID로 한 번만 기록), **incremental state**, **delta timestamp**로 크기를 줄인다. 프로세스는 SMB(shared memory buffer, chunk 단위)에 쓰고 traced 데몬이 ring buffer로 옮긴다. TrackEvent SDK는 category를 컴파일 시 결정하고 비활성 category 비용을 분기 하나로 만든다. Trace Processor는 trace를 열 지향 in-memory 테이블로 적재한 뒤 SQLite 가상 테이블로 SQL을 실행한다.
- 오버헤드: TrackEvent 이벤트당 수십 ns.
- 재구현할 것: 우리 출력 포맷을 **Perfetto protobuf와 호환되게 직접 인코딩**한다(protobuf 직렬화를 손으로 작성, interning·delta 사용). 분석용으로 열 지향 이벤트 저장소 + 간단 쿼리를 직접 만들어 agent가 질의하게 한다.

### 1.10 AMD rocprofiler-sdk / rocprofv3
- 링크: https://github.com/ROCm/rocm-systems (구 저장소 ROCm/rocprofiler-sdk는 "Moved to ROCm/rocm-systems"로 보관됨)
- 최신: **[정정·확인]** ROCm 7.x에서 TheRock 기반 ROCm Core SDK로 넘어가 7.14.1(2026-09-02) → 10.x(10.2.0, 2026-11-18) 계열이다. 7.14.0은 rocprofv3에 Streaming Performance Monitor(SPM, beta `--spm-beta-enabled`), ROCTx 구간 선택 profiling, attach 개선을 넣었고, 10.0은 OMPT tracing 플래그와 HIP graph kernel/memcpy의 node 단위 귀속, 10.2는 device-wide counter sampling을 넣었다. rocprof/rocprofv2/ROCTracer는 폐기 예정. https://rocm.docs.amd.com/en/docs-7.14.0/about/release-notes.html , https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html , https://rocm.docs.amd.com/en/docs-10.0.0/about/release-notes.html
- 측정: HIP/HSA/marker API trace, kernel dispatch, memory copy, scratch, counter collection(dispatch 단위·device 단위), PC sampling(host-trap / stochastic, MI300+), thread trace(ATT).
- 메커니즘: HSA runtime의 intercept table(함수 포인터 테이블 교체)로 API를 가로챈다. dispatch packet에 completion signal을 끼워 GPU 시작·종료 시간을 읽는다. counter는 AQL packet 앞뒤에 PMC 설정·읽기 packet을 주입한다. tool은 `rocprofiler_configure` 심볼로 자동 로드된다. **callback tracing과 buffered tracing 두 서비스가 한 API로 통일**되어 있다.
- 재구현할 것: 백엔드 추상화 설계(벤더 무관하게 callback/buffer 두 경로), dispatch packet 주입 방식의 개념(우리 CUDA 쪽에서는 stream에 타임스탬프 기록 kernel이나 event를 끼우는 것에 해당).

### 1.11 AMD rocprof-compute (구 Omniperf)
- 링크: https://github.com/ROCm/rocprofiler-compute
- 최신: rocm-7.2.2 태그(2026-04-14), 저장소는 아직 활동 중이며 이후 ROCm Core SDK(rocm-systems) 쪽으로 이동 중 **[확인]** https://github.com/ROCm/rocprofiler-compute/releases
- 측정: SOL, **hierarchical roofline**(HBM/L2/L1/LDS), wavefront occupancy, cache hit, instruction mix, SPI/SQ/TA/TD/TCP/TCC 블록별 분석.
- 메커니즘: rocprof로 여러 pass를 돌려 counter를 모으고, YAML panel 정의로 파생 지표를 계산한다. 실측 roofline 천장은 별도 microbenchmark로 얻는다.
- 재구현할 것: **YAML panel식 파생 지표 정의**와 하드웨어 블록별 계층 보고서 구조. 천장 측정 microbenchmark 묶음.

### 1.12 AMD rocprof-systems (구 Omnitrace)
- 링크: https://github.com/ROCm/rocm-systems (구 ROCm/rocprofiler-systems는 보관됨)
- 최신: 단독 저장소 마지막 태그 rocm-7.2.2(2026-04-14), 이후 rocm-systems 모노레포에서 ROCm Core SDK와 함께 릴리스 **[정정·확인]**
- 측정: CPU sampling + 함수 계측 + GPU trace + 하드웨어 counter를 하나의 Perfetto trace로.
- 메커니즘: Dyninst로 binary를 재작성(또는 runtime 계측)하고, `timer_create` 기반 sampling, rocprofiler 연동, Perfetto SDK로 직출력한다. "causal profiling" 모드(coz 방식)도 넣었다.
- 재구현할 것: CPU sampling·GPU trace를 **하나의 타임라인에 동시 출력**, 그리고 내장 causal 실험 모드.

### 1.13 Intel VTune Profiler
- 링크: https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html
- 최신: 2026.7 (2026-11-18) **[정정·확인]**. 2026.0(2026-04-28)부터 2026 계열이며, 내장 AI agent와 MCP server(분석 선택·수집·보고 자동화), Crescent Island GPU의 HW metric·stall sampling, NPU graph profiling, GPU task median/min/max, P2P PCIe BW 측정이 추가됐다. https://www.intel.com/content/www/us/en/developer/articles/release-notes/vtune-profiler/2026.html
- 측정: Hotspots(user-mode sampling / HW event-based sampling), **Microarchitecture Exploration(TMA)**, Memory Access, Threading(대기·lock), GPU Offload / GPU Compute Hotspots, I/O, Platform Profiler.
- 메커니즘: 자체 커널 드라이버(sep)나 perf로 PEBS/LBR 기반 정밀 sampling을 한다. TMA는 slot 단위 counter(Topdown metrics MSR, Ice Lake 이후 PERF_METRICS)로 Frontend/BadSpec/Backend/Retiring을 한 번에 읽는다. GPU는 Level Zero metric streamer로 시간 기반 sampling을 한다. ITT API(`__itt_task_begin`)로 사용자 주석을 받는다.
- 재구현할 것: TMA 계층 트리와 **"트리 노드 + 임계값 초과 시 강조"** 표시 형식, ITT처럼 비활성 시 비용 0인 주석 API.

### 1.14 Intel unitrace / PTI-GPU
- 링크: https://github.com/intel/pti-gpu
- 최신: PTI SDK pti-1.0.0 (2026-07-07), 활발 **[확인]** https://github.com/intel/pti-gpu/releases/OpenCL/SYCL API, kernel 시간, HW metric(EU active/stall), CCL, MPI, Chrome trace.
- 메커니즘: Level Zero loader의 tracing layer(API prologue/epilogue 콜백), kernel 시간은 L0 event timestamp, metric은 metric streamer(시간 기반)나 metric query(kernel 단위)로 읽는다. PTI SDK는 CUPTI와 비슷한 view buffer API를 제공한다.
- 재구현할 것: streamer(시간)와 query(kernel) 두 counter 모드를 같은 인터페이스로 노출하는 설계.

### 1.15 Tracy
- 링크: https://github.com/wolfpld/tracy
- 최신: v0.15.0 (2026-11-05) **[정정·확인]** https://github.com/wolfpld/tracy/releases
- 측정: 계측 zone, frame, lock contention, 메모리 할당, 컨텍스트 스위치, sampling, GPU zone(OpenGL/Vulkan/D3D12/CUDA/OpenCL/Metal).
- 메커니즘: zone 시작·끝에서 `rdtsc`를 읽어 **lock-free 단일 생산자 thread-local queue**(moodycamel 변형)에 16~32바이트 이벤트를 넣는다. 소스 위치는 정적 구조체 포인터 하나로 전달해 문자열 복사가 없다. 별도 스레드가 LZ4로 압축해 TCP로 보낸다. GPU zone은 GPU 타임스탬프 query를 쓰고, CPU 시계와 주기적으로 calibration한다. 서버는 이벤트를 메모리 안에서 처리한다.
- 오버헤드: zone당 2~5 ns.
- 재구현할 것: **rdtsc + thread-local queue + 정적 source location** 계측 경로, 그리고 TSC↔GPU globaltimer 시계 보정 루틴.

### 1.16 Triton Proton
- 링크: https://github.com/triton-lang/triton/tree/main/third_party/proton
- 최신: Triton v3.9.0 (2026-10-27), intra-kernel instrumentation backend(`backend="instrumentation"`)는 README로 확인 **[정정·확인]** https://github.com/triton-lang/triton/releases , https://github.com/triton-lang/triton/blob/main/third_party/proton/README.md
- 측정: kernel 시간, 사용자 scope, scope별 flops·bytes 지표, 그리고 **intra-kernel instrumentation**(kernel 안의 구간별 cycle을 warp 단위로 기록).
- 메커니즘: CUPTI/roctracer로 kernel을 받아 scope 트리(**hatchet** 호환 JSON)에 귀속한다. intra-kernel 모드는 Triton 컴파일러 pass가 IR에 `clock`/`globaltimer` 읽기와 공유메모리 기록 코드를 넣고, kernel 종료 시 전역 버퍼로 내보낸다. 기록 대상 warp만 골라 비용을 줄인다.
- 재구현할 것: **계층 트리 출력**(scope→op→kernel, 지표 누적)과 **자체 컴파일 kernel 안의 저비용 구간 타이머**(우리 CUDA kernel에 매크로로 넣는 globaltimer 기록 + ring buffer).

### 1.17 Google XProf (구 TensorBoard Profiler)
- 링크: https://github.com/openxla/xprof
- 최신: xprof-v2.23.2 (2026-09-16). tensorflow/profiler 저장소가 openxla/xprof로 이름이 바뀌었고 xprof 이름 릴리스는 2025-07(v2.20.x)부터다 **[확인]** https://github.com/openxla/xprof/releases
- 측정: step time 분해(input/compute/communication/host), op profile, roofline, memory profile/viewer, trace viewer, pod viewer, HLO 통계, 권고 텍스트.
- 메커니즘: TSL profiler(`ProfilerSession`)가 host traceme(thread-local 이벤트, 레벨 필터)와 device tracer(CUPTI/TPU)를 모아 XSpace protobuf(XPlane/XLine/XEvent, metadata interning)로 저장한다. 후처리기가 step marker를 기준으로 step을 나누고 각 step을 범주별로 분해한다. Overview page는 규칙으로 "input-bound 여부" 같은 판정과 권고 문장을 만든다.
- 재구현할 것: **XPlane식 계층 저장 구조**(plane→line→event, metadata ID), step 기반 분해, **판정 + 권고 문장 자동 생성**.

### 1.18 Meta dynolog
- 링크: https://github.com/facebookincubator/dynolog
- 최신: v0.5.0 (2025-05-13), 이후 커밋 계속(2026-12) **[확인]** https://github.com/facebookincubator/dynolog/releases
- 측정: 상시 CPU(perf counter, /proc), GPU(DCGM) 지표 + PyTorch on-demand trace 트리거.
- 메커니즘: 호스트 데몬이 Thrift/IPC fabric(Unix socket)로 학습 프로세스의 Kineto 클라이언트를 등록받는다. 사용자가 `dyno gputrace`를 보내면 데몬이 config를 전달하고, 프로세스는 다음 step 경계에서 지정 iteration만 trace한다. 지표는 주기적으로 모아 ODS/Prometheus로 보낸다.
- 오버헤드: 상시 <1%.
- 재구현할 것: **경량 상주 데몬 + 프로세스 내 에이전트 + "다음 N step만 trace" 원격 트리거**.

### 1.19 Meta Strobelight / gputrace
- 링크: https://engineering.fb.com/2025/01/21/production-engineering/strobelight-a-profiling-service-built-on-open-source-technology/
- 최신: 2025-01-21 블로그, 내부 도구 **[확인]** (위 링크)
- 측정: 글 작성 시점 42개 profiler(CPU stack sampling, off-CPU, memory, 함수 latency, "AI/GPU profilers" 등)를 플릿 전체에서 조율한다. **[정정]** 블로그는 GPU profiler가 있다고만 하고 "gputrace"라는 이름이나 Kineto 연동 방식은 적지 않는다(해당 부분은 확인 불가).
- 메커니즘: 주로 eBPF(bpftrace 스크립트와 libbpf 프로그램)를 쓴다. 공통 심볼화 서비스(blazesym 계열)와 **동적 sampling rate 조절**(서비스별 예산을 맞추도록 주기를 바꿈)을 한다. 결과는 Scuba로 보낸다(블로그에서 eBPF, bpftrace 스크립트 실행, blazesym·gsym 심볼화, 서비스별 실행 확률을 매일 조절하는 dynamic sampling을 확인).
- 재구현할 것: **오버헤드 예산 기반 sampling rate 자동 조절**, 여러 수집기를 스케줄링하는 오케스트레이터, 중앙 심볼화.

### 1.20 DeepSeek profile-data
- 링크: https://github.com/deepseek-ai/profile-data
- 최신: 2025-02
- 내용: DualPipe/DeepEP 기반 학습과 추론(prefill/decode)의 PyTorch Profiler trace 공개 데이터. 계산과 통신이 overlap되는 실제 패턴이 담겨 있다.
- 재구현할 것: 도구가 아니라 **분석기 검증용 정답 trace 묶음**이다. 우리 overlap·critical-path 계산을 이 trace로 회귀 테스트한다.

### 1.21 Chakra Execution Traces (MLCommons)
- 링크: https://github.com/mlcommons/chakra
- 최신: 마지막 릴리스 v0.0.4(2024-06)이지만 main 커밋은 2026-12까지 계속 **[확인]** https://github.com/mlcommons/chakra
- 측정: PyTorch Execution Trace(op 그래프, tensor 의존성)와 Kineto 시간 정보를 병합한 표준 그래프(노드: COMP/COMM/MEM, 의존성 간선).
- 메커니즘: PyTorch `ExecutionTraceObserver`가 op 입력·출력 tensor ID를 기록하고, 변환기가 Kineto 타임스탬프와 결합해 protobuf 그래프로 저장한다. ASTRA-sim 같은 시뮬레이터가 이 그래프를 재생한다.
- 재구현할 것: **의존성 그래프 + 측정 시간**을 저장하고 노드 시간을 바꿔 재생하는 what-if 엔진.

### 1.22 Mosaic Composer profiler
- 링크: https://github.com/mosaicml/composer
- 최신: v0.32.1(2025-07-26)이 마지막이고 **저장소가 보관(archived)됨** **[정정·확인]** https://github.com/mosaicml/composer
- 측정: 학습 루프 이벤트(epoch, batch, dataloader wait), 시스템 지표, torch profiler 위임.
- 메커니즘: 콜백 이벤트 시스템이 Chrome JSON으로 이벤트를 기록하고, torch profiler trace와 병합한다.
- 재구현할 것: **학습 루프 단계(dataloader 대기, forward, backward, optimizer, checkpoint)를 1급 이벤트로** 기록한다.

### 1.23 NVBit와 NVBit 기반 도구
- 링크: https://github.com/NVlabs/NVBit
- 최신: v1.8.2 (2026-11-18) **[정정·확인]** https://github.com/NVlabs/NVBit/releases
- 측정: SASS 단위 동적 계측: 명령 수, 메모리 주소 trace, branch divergence, reuse distance 등. 기반 도구로 MemTrace, Accel-Sim tracer, GPU-FPX, 여러 연구 도구가 있다.
- 메커니즘: `LD_PRELOAD`로 CUDA driver 모듈 로드를 가로채고, 함수의 SASS를 꺼내 지정 명령 앞뒤에 trampoline으로 device 함수 호출을 넣은 뒤 다시 로드한다. 계측 함수는 channel(ring buffer)로 host에 데이터를 보낸다.
- 오버헤드: 수배~수백배.
- 재구현할 것: 기본 경로로는 쓰지 않는다. **"deep mode"에서만, 상위 kernel 1~2개에 한해** binary 계측을 하는 구조와 device→host ring buffer 설계를 참고한다.

### 1.24 eBPF 기반 GPU 도구 (2025~2026 오픈소스)
- **Parca-agent CUDA profiling** — https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling / v0.43.0 (2025-10) **[확인]**. 메커니즘: 프로세스에 작은 CUPTI 주입 라이브러리를 넣어 kernel 활동 레코드를 받고, 이것을 **USDT probe로 발사**한다. eBPF가 USDT를 받아 CPU 스택과 함께 커널 안에서 집계한다. 상시 사용을 목표로 한다. 재구현: CUPTI 레코드를 프로세스 밖으로 가장 싸게 내보내는 경로(USDT 또는 공유메모리 ring).
- **GPUprobe** — https://dev.to/ethgraham/snooping-on-your-gpu-using-ebpf-to-build-zero-instrumentation-cuda-monitoring-2hh1 **[확인]**. Rust(aya) + libcudart uprobe로 `cudaMalloc/cudaFree/cudaLaunchKernel`을 잡아 누수와 launch 패턴을 본다. 자칭 오버헤드 <4%. 재구현: 무수정 attach.
- **Ingero** — https://dev.to/ingero/cuda-graphs-the-8-year-overnight-success-and-the-observability-gap-3hn6 **[확인]**. CUDA runtime/driver, graph capture·instantiate·launch uprobe, HIP도 지원한다. 자칭 <2%. 재구현: CUDA graph 수명주기 추적.
- **bpftime / eGPU** — https://github.com/eunomia-bpf/bpftime **[확인]**. 사용자공간 eBPF 런타임이다. uprobe를 커널 trap 대신 binary 재작성으로 처리해 약 10배 빠르다. eBPF 프로그램을 PTX로 바꿔 **GPU kernel 안에서 실행**한다. 재구현: 사용자공간 함수 훅(trampoline)으로 API 가로채기 비용 줄이기.
- **FOSDEM 2025 "Auto-instrumentation for GPU performance using eBPF"** (Grafana Beyla 계열) — https://fosdem.org/schedule/event/fosdem-2025-5162-auto-instrumentation-for-gpu-performance-using-ebpf **[확인]**. kernel launch와 할당을 uprobe로 잡아 Prometheus 지표로 낸다.
- **Neutrino** (OSDI'25, HKU Huang & Wu) — https://www.usenix.org/conference/osdi25/presentation/huang-songlin , 코드 https://github.com/open-neutrino/neutrino **[확인]**. Python DSL 또는 PTX/GCN 어셈블리로 probe를 쓰고(NVIDIA 완전 지원, AMD CDNA 지원), cache miss 같은 비프로그래머블 HW 이벤트는 못 잰다. PTX 어셈블리 수준 probe를 JIT 때 kernel에 넣어 타임스탬프·주소를 기록하고, 메모리 접근 시각화(DMAT)를 만든다. 재구현: replay 없이 1회 실행으로 kernel 내부 시간 구간을 얻는 방법.
- **zymtrace** — 상용, eBPF로 launch를 훅해 CPU→GPU 스택을 잇는다 **[확인]**.
- 공통 한계: uprobe는 호출당 1~3 μs(커널 trap)이고, kernel 실행 시간은 알 수 없으므로 결국 CUPTI나 GPU 타임스탬프가 필요하다.

### 1.25 DCGM / NVML (장치 지표)
- 링크: https://github.com/NVIDIA/DCGM , https://docs.nvidia.com/deploy/nvml-api/
- 최신: DCGM v4.7.0 태그 **[확인]** https://github.com/NVIDIA/DCGM/tags
- 측정: NVML은 사용률(커널 실행 시간 비율의 거친 근사), 메모리, 전력, 온도, clock, **throttle reason**, ECC, PCIe/NVLink 처리량을 준다. DCGM profiling field는 SM active, SM occupancy, Tensor pipe active, FP16/FP32/FP64 pipe, DRAM active, PCIe·NVLink bytes를 준다.
- 메커니즘: NVML은 드라이버 ioctl로 값을 읽는다. DCGM profiling은 PM counter를 장치 전역으로 주기 sampling한다(multiplexing). CUPTI profiling과 동시에 쓰면 충돌한다.
- 오버헤드: 1 ms~1 s 주기에서 무시할 수준.
- 재구현할 것: 장치 전역 저주파 시계열 수집기와 "clock/전력 제한 중" 자동 판정.

### 1.26 2025~2026 추가 항목 (이번 재검증에서 새로 넣음)
- **Nsight Systems `--pytorch` 자동 주석** — https://docs.nvidia.com/nsight-systems/UserGuide/index.html **[확인]**. 값: `autograd-nvtx`, `autograd-shapes-nvtx`, `functions-trace`, `functions-trace-shapes`. 사용자 코드 수정 없이 PyTorch 함수 구간과 shape를 nsys 타임라인에 넣는다. 재구현: shape를 문자열이 아닌 이진 payload로 기록하는 방식.
- **rocprofv3 SPM(Streaming Performance Monitor, beta)과 device-wide counter sampling** — ROCm 7.14.0 / 10.2.0 릴리스 노트 **[확인]**. 시간축 counter 스트리밍(NVIDIA PM sampling에 해당), HIP graph node 단위 귀속(10.0). 재구현: 벤더 무관 "장치 counter 시계열" 백엔드에 AMD 경로 추가.
- **VTune 2026 AI agent + MCP server** — https://www.intel.com/content/www/us/en/developer/articles/release-notes/vtune-profiler/2026.html **[확인]**. 프로파일러가 agent에게 분석 선택·수집·보고를 도구로 노출한다. 재구현: fta-prof findings JSON을 MCP 도구로도 노출하는 설계 참고.
- **OpenTelemetry Profiles public alpha (2026)** — https://opentelemetry.io/blog/2026/profiles-alpha/ **[확인]**. 프로파일 데이터의 표준 전송 형식(OTLP profiles). 재구현: 출력 포맷 하나로 OTLP profiles 호환을 고려.
- **Xtrace** (arXiv 2609.28769, "High-Fidelity GPU Intra-Kernel Tracing via Binary-Level Instruction Splicing") — https://arxiv.org/pdf/2609.28769 **[확인: 제목·존재만]**. binary 수준 명령 splicing으로 kernel 내부 trace를 얻는 연구. 세부 오버헤드는 읽지 않았다.
- **GPU Flight** — https://dev.to/codinginavan/profiling-gpu-cuda-introducing-gpu-flight-4p67 . 개인 오픈소스 CUDA 관측 도구, 초기 단계(일부 저장소 비공개). 성숙도 **[확인 불가]**.

---

## 2. CPU 프로파일러

### 2.1 py-spy
- 링크: https://github.com/benfred/py-spy / v0.4.4 (2026-11-19) / Rust (MIT) **[정정·확인]**: 0.4.0이 3.12/3.13, 0.4.2가 3.14, 0.4.3이 3.15와 Windows ARM64, 0.4.4가 free-threaded 인터프리터 지원. https://github.com/benfred/py-spy/releases
- 측정: 외부 프로세스의 Python 스택 sampling(record/top/dump), `--native`(C/C++ frame 병합), `--gil`, `--idle`, `--subprocesses`.
- 메커니즘: `process_vm_readv`(Linux), `mach_vm_read`(macOS), `ReadProcessMemory`(Windows)로 대상 메모리를 읽는다. `_PyRuntime` 심볼이나 BSS 스캔으로 인터프리터 상태를 찾는다. Python 버전마다 bindgen으로 만든 구조체 정의를 써서 `PyThreadState → frame(3.11+는 _PyInterpreterFrame) → code object → 파일명·라인` 순서로 따라간다. 라인은 `co_linetable`을 해석해 얻는다. 기본은 대상을 멈추지 않는 비일관 읽기이고, 실패하면 재시도한다. `--native`는 대상 스레드를 잠깐 멈추고 libunwind/자체 unwinder로 native 스택을 푼 뒤 `_PyEval_EvalFrameDefault` frame 위치에 Python frame을 끼워 넣는다. GIL 보유는 `_PyRuntime.gilstate`나 `gil.last_holder`로 판정한다.
- 오버헤드: 대상 프로세스 부담 거의 0(기본 100 Hz), native 모드는 멈춤 비용이 있다.
- 재구현할 것: **외부 Python frame 리더**(버전별 offset 표를 자체 생성), native+Python 병합, GIL 보유 표시, 비멈춤 읽기와 일관성 검사.

### 2.2 Austin
- 링크: https://github.com/P403n1x87/austin / v4.1.0 (2026-10-27) / C (GPL-3.0) **[정정·확인]** https://github.com/P403n1x87/austin/releases
- 측정: frame stack sampling(시간·메모리 모드), 여러 프로세스, 매우 높은 sampling 빈도.
- 메커니즘: py-spy와 같은 외부 메모리 읽기를 C로 최소화했다. 출력은 MOJO 이진 포맷(문자열 참조 재사용)과 collapsed text다.
- 오버헤드: μs 단위 주기에서도 대상 부담이 작다.
- 재구현할 것: **간단한 이진 스트림 포맷**(문자열·frame 참조 ID)과 μs급 고빈도 sampling 루프.

### 2.3 Scalene
- 링크: https://github.com/plasma-umass/scalene / v2.4.0 (2026-10-23) / Python+C++ (Apache-2.0) **[정정·확인]** https://github.com/plasma-umass/scalene/releases
- 측정: 라인 단위 CPU 시간을 **Python / native / system으로 분리**, 메모리 할당(Python vs native), copy volume, GPU 시간, AI 기반 최적화 제안.
- 메커니즘: `signal.setitimer`로 SIGVTALRM을 받는다. Python 신호 처리는 바이트코드 경계에서만 실행되므로, **신호 도착 지연 = native 코드에서 보낸 시간**으로 추론한다. 메모리는 자체 shim allocator(Heap Layers)를 `LD_PRELOAD`해 임계량마다 샘플링한다(threshold sampling). copy는 memcpy 가로채기로 잰다.
- 오버헤드: 10~20%.
- 재구현할 것: Python/native 분리 추론 아이디어와 **결과에 개선 제안을 붙이는 출력**.

### 2.4 memray
- 링크: https://github.com/bloomberg/memray / v1.21.0 (2026-11-26) / C++/Cython **[확인]** https://github.com/bloomberg/memray/releases
- 측정: 모든 할당·해제(Python + native), 피크 메모리, 누수, temporary allocation, flamegraph, live TUI.
- 메커니즘: PLT/GOT 엔트리를 덮어써 `malloc/free/mmap` 등을 훅한다. Python 스택은 `PyEval_SetProfile`로 shadow stack을 유지한다. 기록은 **스택 트리 노드 ID + 델타 인코딩** 이진 파일로 한다. native 스택은 libunwind로 풀고 심볼화는 사후에 한다.
- 오버헤드: 2~10배까지 갈 수 있다(계측 방식).
- 재구현할 것: PLT 훅, 스택 트리 interning, 사후 심볼화. 학습에서는 **CUDA caching allocator 이벤트(segment 할당·free·OOM 직전 상태)** 를 같은 방식으로 기록한다.

### 2.5 samply
- 링크: https://github.com/mstange/samply / v0.13.1 (2025-02-01, 이후 릴리스 없음, 커밋은 계속) / Rust **[확인]** https://github.com/mstange/samply/releases
- 측정: Linux, macOS, Windows의 CPU sampling → Firefox Profiler 포맷.
- 메커니즘: Linux는 `perf_event_open`(cycles 또는 cpu-clock, frame pointer 또는 user stack 복사 `PERF_SAMPLE_STACK_USER`)과 mmap ring buffer를 쓴다. 사후에 framehop으로 DWARF CFI unwind를 한다. macOS는 task port로 스레드를 멈추고 스택을 읽는다. Windows는 ETW(SampledProfile + StackWalk 이벤트)를 쓴다. 심볼은 사후에 wholesym으로 조회하고, 로컬 서버를 열어 브라우저 UI가 심볼을 요청하게 한다.
- 재구현할 것: 3개 OS sampler 구조, 사후 unwinding(user stack 사본 + 레지스터), **지연 심볼화 서버 모델**.

### 2.6 Linux perf
- 링크: https://perf.wiki.kernel.org / 커널과 함께
- 측정: PMU counter(stat), sampling(record), tracepoint, `perf stat -M TopdownL1..L4`, `perf sched`, `perf trace`, `perf c2c`(false sharing), `perf mem`, Intel PT/ARM SPE.
- 메커니즘: `perf_event_open` syscall로 counter fd를 만들고, overflow 시 NMI 인터럽트로 sample을 mmap ring buffer에 쓴다(lock-free, head/tail). 사용자 스택은 frame pointer, LBR, DWARF(스택 복사) 중 하나로 얻는다. counter 수가 부족하면 커널이 시간 multiplexing을 하고 `time_enabled/time_running`으로 보정한다. group으로 묶으면 동시 측정이 보장된다.
- 오버헤드: 1~5% (1 kHz 수준).
- 재구현할 것: perf_event_open 직접 호출, ring buffer 소비, group/multiplex 보정, topdown metric 계산식.

### 2.7 bpftrace
- 링크: https://github.com/bpftrace/bpftrace / v0.27.1 (2026-10-24) / C++ **[확인]** https://github.com/bpftrace/bpftrace/releases
- 측정: 커널·사용자 동적 추적(kprobe, uprobe, tracepoint, USDT, profile:hz) 한 줄 스크립트.
- 메커니즘: awk 비슷한 언어를 LLVM으로 BPF 바이트코드로 컴파일한다. BPF map(hash, per-CPU array, histogram)에 **커널 안에서 집계**하고 결과만 사용자공간으로 가져온다.
- 재구현할 것: "이벤트를 커널 안에서 히스토그램으로 집계" 원칙.

### 2.8 bcc / libbpf-tools
- 링크: https://github.com/iovisor/bcc / 활발
- 측정: offcputime, runqlat, runqlen, cpudist, biolatency, profile, funclatency, wakeuptime, offwaketime 등.
- 메커니즘: libbpf-tools는 CO-RE(BTF 기반 재배치)로 한 번 컴파일한 BPF를 여러 커널에서 쓴다. offcputime은 `sched_switch`에서 나가는 스레드 스택과 시간을 기록하고, 다시 들어올 때 차이를 누적한다.
- 재구현할 것: **off-CPU 시간 + 깨운 쪽(wakeup) 스택** 분석으로 dataloader·NCCL 스레드 대기 원인을 밝힌다.

### 2.9 Parca / parca-agent
- 링크: https://github.com/parca-dev/parca-agent / 활발
- 측정: 시스템 전체 상시 CPU sampling(19 Hz), 2025년부터 CUDA kernel 시간(1.24 참조).
- 메커니즘: frame pointer가 없는 binary를 위해 **`.eh_frame`을 사용자공간에서 미리 compact unwind table로 변환해 BPF map에 올리고, BPF 안에서 DWARF unwind**를 한다. 인터프리터(Python, Ruby, JVM)는 BPF 안에서 구조체 offset으로 frame을 읽는다. 스택은 hash로 중복 제거하고 집계한 뒤 pprof로 보낸다. 이 프로파일러 코어는 OpenTelemetry eBPF profiler(구 Elastic Universal Profiling)와 합쳐졌다 **[확인]**: parca-agent의 go.mod가 `go.opentelemetry.io/ebpf-profiler`를 쓰고 parca-dev 포크로 replace한다. 최신 v0.52.1 (2026-12-09). https://github.com/parca-dev/parca-agent/blob/main/go.mod
- 오버헤드: <1%.
- 재구현할 것: **compact unwind table**(주소 구간 → CFA 규칙)과 커널 내 unwind·집계.

### 2.10 Pyroscope (Grafana)
- 링크: https://github.com/grafana/pyroscope / 활발
- 측정: 상시 프로파일 저장·질의(CPU, alloc, lock), eBPF 수집기 또는 언어별 SDK(Go pprof, py-spy 기반 등).
- 메커니즘: 프로파일을 시계열로 저장한다. 스택 트리를 **symdb**(함수·위치·스택 표를 정규화)로 중복 제거하고, 열 지향(Parquet) 블록에 쓴다. 질의 시 시간 구간을 합쳐 flamegraph를 만든다.
- 재구현할 것: 여러 번 측정한 프로파일을 **정규화된 스택 표로 압축 저장하고 차이(diff) flamegraph**를 만든다.

### 2.11 OpenTelemetry eBPF profiler
- 링크: https://github.com/open-telemetry/opentelemetry-ebpf-profiler / 날짜 기반 태그(v0.0.202649 등), 활발 **[확인]**. Elastic이 2024년 기증했고, OTel Profiles 신호는 2026년 public alpha가 되었다. https://opentelemetry.io/blog/2024/elastic-contributes-continuous-profiling-agent/ , https://opentelemetry.io/blog/2026/profiles-alpha/
- 측정: 언어 무관 시스템 전체 sampling(native, Python, JVM, Node, Ruby, PHP, .NET, Go).
- 메커니즘: 인터프리터별 "unwinder"가 BPF tail call로 이어지고, native는 사전 변환한 stack delta 표를 쓴다. 심볼화는 수집기 밖(백엔드)에서 하고 수집기는 file ID + 주소만 보낸다.
- 재구현할 것: **수집기는 주소만, 심볼화는 나중에 한 번**. BPF 안의 Python unwinder.

### 2.12 Windows ETW 도구 (WPR/WPA, xperf, UIforETW, PerfView)
- 링크: https://learn.microsoft.com/windows-hardware/test/wpt/ , https://github.com/google/UIforETW , https://github.com/microsoft/perfview
- 측정: CPU sampling(기본 1 kHz, 최대 8 kHz), context switch와 ReadyThread(누가 깨웠나), DPC/ISR, disk·file I/O, page fault, 힙, GPU(DxgKrnl: 패킷 큐·실행), .NET 런타임 이벤트.
- 메커니즘: 커널 logger session(NT Kernel Logger 또는 SystemTraceProvider)이 per-CPU 버퍼에 이벤트를 쓰고 ETL 파일로 flush한다. 스택은 이벤트마다 `StackWalk` 옵션으로 커널이 프레임 포인터/RtlVirtualUnwind로 수집한다. 심볼은 PDB를 사후 로드한다. WPA는 이를 표와 그래프로 보이고, UIforETW는 순환 버퍼 모드 + 단축키로 "방금 일어난 문제"만 저장한다. PerfView는 TraceEvent 라이브러리로 ETL을 파싱하고 그룹·접기(grouping/folding) 규칙을 제공한다.
- 재구현할 것: Windows 경로의 sampler(ETW 커널 세션 직접 구성), **순환 버퍼 + 트리거 저장**, context switch로 대기 원인 분석, PerfView식 그룹 규칙.

### 2.13 coz (causal profiling)
- 링크: https://github.com/plasma-umass/coz / 유지보수 저조
- 측정: "이 코드 라인을 X% 빠르게 하면 처리량·지연이 Y% 변한다"를 실험으로 측정.
- 메커니즘: 실험마다 한 라인과 가상 speedup 비율을 고른다. 그 라인이 sample될 때마다 **다른 모든 스레드를 그만큼 지연**시켜 상대적으로 빨라진 효과를 만든다. 사용자가 넣은 progress point(`COZ_PROGRESS`) 통과 속도 변화를 잰다.
- 오버헤드: 실험을 많이 반복해야 하고 수 분이 걸린다.
- 재구현할 것: 실험 대신 **측정된 의존성 그래프 위의 시뮬레이션**으로 같은 질문에 몇 초 안에 답한다. GPU stream에도 적용할 수 있다.

### 2.14 magic-trace
- 링크: https://github.com/janestreet/magic-trace / v1.2.4 (2025-04-13) / OCaml **[확인]** https://github.com/janestreet/magic-trace/releases
- 측정: Intel PT로 모든 함수 호출·반환을 ns 단위로 복원, 트리거 직전 수 ms 구간.
- 메커니즘: perf로 PT를 **스냅샷 모드 순환 버퍼**로 켜 두고, 트리거 함수(uprobe)나 신호가 오면 버퍼를 저장한다. 디코딩은 binary 명령을 따라가며 분기 패킷을 해석해 call/ret를 복원하고 Perfetto 포맷으로 쓴다.
- 오버헤드: 2~10%.
- 재구현할 것: **이상 이벤트 직전 구간 스냅샷** 개념.

### 2.15 Intel PT 도구 전반 (perf intel_pt, libipt, VTune)
- 링크: https://github.com/intel/libipt
- 측정: 분기 흐름 전체, cycle-accurate 타이밍(CYC 패킷), PTWRITE로 사용자 값 기록.
- 메커니즘: CPU가 압축된 분기 패킷(TNT, TIP, TSC/MTC)을 메모리에 쓴다. 디코더는 binary와 함께 재생해 실행 경로를 복원한다. 데이터량이 매우 많아(초당 수백 MB~GB) 짧은 구간만 쓴다.
- 재구현할 것: 정밀 모드에서 **짧은 PT 창으로 Python 인터프리터·dispatcher 오버헤드 해부**. AMD에는 없으므로 선택 기능이다.

### 2.16 Superluminal
- 링크: https://superluminal.eu / 상용, 활발
- 측정: Windows, Xbox, PlayStation, Linux의 고빈도 sampling(최대 8 kHz 이상), 계측 이벤트, 스레드 상태(실행·대기·준비), 대기 이유와 깨운 스레드.
- 메커니즘: Windows에서는 ETW 커널 sampling + context switch를 쓴다. 계측 API 이벤트와 같은 타임라인에 정렬하고, 심볼을 병렬로 빠르게 적재한다.
- 재구현할 것: **스레드별 상태 막대 + 대기 원인 표시** UX, 빠른 병렬 심볼 적재.

### 2.17 Very Sleepy
- 링크: https://github.com/VerySleepy/verysleepy / 유지보수 낮음
- 측정: Windows 사용자모드 sampling.
- 메커니즘: 대상 스레드를 `SuspendThread` → `GetThreadContext` → `StackWalk64`(DbgHelp)로 스택을 얻고 `ResumeThread`한다.
- 재구현할 것: 관리자 권한 없이 쓰는 **Windows 대체 sampler**(ETW를 쓸 수 없을 때의 경로).

### 2.18 Optick
- 링크: https://github.com/bombomby/optick / 유지보수 낮음
- 측정: 게임용 계측 프로파일러(frame, zone, tag, GPU D3D12/Vulkan), ETW 스위치 연동.
- 메커니즘: thread-local 이벤트 버퍼 + frame 단위 수집, Windows에서는 ETW context switch를 함께 기록한다.
- 재구현할 것: **step(=frame) 단위 캡처**와 계측·스위치 이벤트 결합.

### 2.19 pprof (Go) / gperftools (C++)
- 링크: https://github.com/google/pprof , https://github.com/gperftools/gperftools
- 측정: CPU, heap, alloc, mutex·block contention profile.
- 메커니즘: gperftools CPU profiler는 `setitimer(ITIMER_PROF)`로 SIGPROF를 받아 신호 처리기에서 frame pointer나 libunwind로 스택을 얻고, 고정 크기 hash table에 집계한다. heap은 tcmalloc이 **평균 512 KiB마다 확률적으로(지수분포 간격)** 할당 스택을 샘플링한다. profile.proto는 string table, location, function, mapping, sample(값 배열)로 정규화된 형식이다.
- 재구현할 것: **확률적 할당 sampling**(지수 간격), 신호 안전한 집계 hash table, profile.proto 호환 출력.

### 2.20 Linux 스케줄 분석 (perf sched, schedviz, runqlat, Perfetto sched)
- 링크: https://github.com/google/schedviz , `perf sched`, bcc `runqlat`
- 측정: 스레드별 run-queue 대기, migration, CPU 점유, wakeup 지연.
- 메커니즘: `sched_switch`, `sched_wakeup`, `sched_migrate_task` tracepoint를 ftrace나 perf로 기록하고, 사후에 스레드 상태 기계를 재구성한다. schedviz는 CPU별 타임라인으로 보여 준다.
- 재구현할 것: dataloader worker, pin-memory 스레드, NCCL proxy, Python 메인 스레드의 **"실행 가능했는데 CPU를 못 받은 시간"** 측정.

---

## 3. 빠르고 저오버헤드 측정 기법

### 3.1 Sampling vs tracing
- Sampling은 주기적으로 상태(PC, 스택, counter)를 찍어 통계로 추정하고, 비용이 주기에 비례하므로 예산을 정할 수 있다. Tracing은 모든 이벤트를 기록해 정확하지만, 비용이 이벤트 수에 비례한다.
- 원칙: CPU 스택·GPU PC·장치 counter는 sampling한다. GPU kernel·memcpy·NCCL·step 경계는 원래 개수가 적고 싸게 얻을 수 있으므로 trace한다. API 콜백 전체 trace는 짧은 창에서만 켠다.

### 3.2 상시 <1% continuous profiling
- 사례: Parca, OTel eBPF profiler, Pyroscope, Strobelight, dynolog, Google-Wide Profiling(GWP, 2010 논문).
- 기법: 낮은 빈도(19~100 Hz), 커널 안 집계(BPF map), 스택 hash 중복 제거, 심볼화 분리, 동적 rate 조절, 무작위 호스트·시간 샘플링(GWP).
- 재구현: **오버헤드 예산(예: 0.5%)을 입력으로 받아 빈도를 자동으로 정하고 자체 비용을 계속 재는** 제어 루프.

### 3.3 Steady-state 감지
- 사례: Kineto `schedule(wait, warmup, active)`, JMH warmup, criterion의 warmup 단계, 변화점 검출 논문들(Barrett et al. 2017 "Virtual Machine Warmup Blows Hot and Cold"가 warmup이 항상 수렴하지 않음을 보였다).
- 기법: ① 처음 N step 버리기 ② 이동창 CV 임계값 ③ 변화점 검출(PELT, CUSUM, Bayesian online changepoint) ④ 외부 신호(컴파일 완료, cudnn autotune, allocator 증가 정지, dataloader 큐 안정) 확인 ⑤ 종료 조건은 평균 CI 반폭 < 목표 % 또는 시간 예산.
- 재구현: step 경계 자동 검출(주기적 kernel 패턴 자기상관 또는 optimizer 훅) + 위 조건의 **온라인 판정기**.

### 3.4 통계적 벤치마킹
- **criterion.rs** (https://github.com/bheisler/criterion.rs): warmup 후 반복 수를 선형으로 늘려 표본을 모으고, 선형회귀 기울기로 반복당 시간을 추정한다. bootstrap CI, Tukey fence 이상치 분류, 이전 결과와 비교한 변화 유의성 검정을 한다.
- **hyperfine** (https://github.com/sharkdp/hyperfine): 명령 단위 측정. warmup, 최소 실행 수, 셸 오버헤드 보정, 이상치·첫 실행 차이 경고를 준다.
- **nanobench** (https://github.com/martinus/nanobench): 단일 헤더 C++. 반복 수 자동 결정, 실행별 중앙값과 오차 %, perf counter(명령 수, 분기 미스) 동시 측정, 불안정 환경(CPU governor, turbo) 경고를 준다.
- **Google Benchmark** (https://github.com/google/benchmark): 최소 시간이 될 때까지 반복 수를 늘리고, 반복 측정의 mean/median/stddev, `DoNotOptimize`/`ClobberMemory`, manual timing(GPU 측정용 `SetIterationTime`), complexity fit을 제공한다.
- 재구현: 전후 비교에 bootstrap 차이 CI와 Mann-Whitney U, **"개선 / 회귀 / 구분 불가" 3단 판정**, 환경 불안정 경고.

### 3.5 CUDA 이벤트 시간 측정 모범 사례
- `cudaEventRecord`/`cudaEventElapsedTime`은 stream 안 순서상의 시간(해상도 약 0.5 μs)이다. 여러 stream이 겹치면 해석이 틀어진다. CUPTI Activity GPU 타임스탬프가 정확하다.
- 측정 전 L2 flush(큰 버퍼 memset), clock 상태 기록(고정 여부, `nvidia-smi -lgc`), 첫 호출 제외(lazy module load, JIT, autotune), host 동기화는 측정 구간 밖에서 한다.
- launch 오버헤드를 분리하려면 CUDA graph로 여러 번 묶어 잰다(Triton `do_bench_cudagraph`). 짧은 kernel은 반복 묶음 시간을 반복 수로 나눈다.
- 재구현: 마이크로벤치 모드에서 위 절차를 자동 적용하고 결과에 환경 지문을 붙인다.

### 3.6 Roofline
- **Empirical Roofline Toolkit (ERT, LBNL)** — https://bitbucket.org/berkeleylab/cs-roofline-toolkit : 작업 집합 크기와 연산 강도를 바꿔 가며 microkernel을 돌려 캐시 계층별 BW 천장과 FLOP 천장을 실측한다.
- **Nsight Compute roofline / hierarchical roofline**: L1·L2·DRAM 각각의 연산 강도로 점을 찍는다. Yang et al.(NERSC, 2019~2020) "Hierarchical Roofline Analysis for GPUs"와 Tensor Core roofline 확장이 근거다.
- **rocprof-compute roofline**: 같은 계층 방식(HBM/L2/L1/LDS).
- 재구현: 장치별 천장을 **한 번 실측해 캐시**하고, kernel FLOP·byte는 PM/DCGM counter나 셰이프 기반 계산으로 replay 없이 추정한다. "천장까지 남은 거리 × kernel 시간 비중"으로 우선순위를 정한다.

### 3.7 자동 병목 분류
- **CPU TMA**(Yasin, ISPASS 2014): pipeline slot을 Frontend Bound / Bad Speculation / Backend Bound(Memory·Core) / Retiring으로 계층 분해한다. `perf stat --topdown`과 VTune이 구현한다.
- **GPU top-down**: Saiz et al. 2022 "Top-Down Performance Profiling on NVIDIA's GPUs"(issue slot 기반 계층), NCU의 SOL → warp stall 계층, AMD rocprof-compute 계층, Intel GPU 쪽 EU stall 분류.
- **ML 수준**: XProf(input/host/device/comm), HTA(idle 원인), DLProf 권고.
- 재구현: 3층 분류기. ① 학습 단계(입력·host·launch·device·comm·sync) ② device 안(compute·memory·latency·occupancy) ③ kernel 안(stall reason). 각 판정은 근거 지표와 신뢰도를 함께 낸다.

### 3.8 Causal profiling
- coz(SOSP 2015), rocprof-systems causal 모드, 분산 학습 what-if(Daydream, MLSys 2020: 의존성 그래프에서 kernel 시간을 바꿔 시뮬레이션), Chakra + ASTRA-sim.
- 재구현: Daydream 방식으로 **측정 그래프를 변형해 재생**한다. 실험 없이 몇 초 안에 "고치면 몇 % 빨라지는가"를 낸다.

---

## 4. Rust/C++ 라이브러리 (메커니즘 위주로 보고 직접 다시 구현)

| 라이브러리 | 링크 | 하는 일 | 메커니즘 / 우리가 다시 만들 때 참고할 점 |
|---|---|---|---|
| CUPTI Rust 바인딩: **[정정·확인]** crates.io에 `cupti-sys`라는 crate는 없다. 2026-12 기준 `singe-cupti`/`singe-cupti-sys`(0.2.x), `baracuda-cupti(-sys)`(alpha), `aprender-cupti` 등 개인 crate가 있다(https://crates.io/search?q=cupti). `nvtx` crate는 별도 | crates.io 검색 "cupti" | CUPTI FFI | 대부분 bindgen 자동 생성이다. 우리는 **필요한 API만 손으로 FFI를 작성**하고, 버전별 구조체 크기(`CUpti_ActivityKernel9` 등)를 런타임에 확인한다. |
| C++ CUPTI 래퍼: Kineto `CuptiActivityApi`, HPCToolkit, TAU, Score-P | github.com/pytorch/kineto 등 | CUPTI 사용 사례 | 버퍼 풀, flush 주기, correlation 처리, `cuptiFinalize` detach 순서를 참고한다. |
| `nvml-wrapper` (+ `nvml-wrapper-sys`) | https://github.com/Cldfire/nvml-wrapper | NVML Rust 래퍼 | `libnvidia-ml.so`/`nvml.dll`을 **동적 로드(libloading)** 해 드라이버 버전 차이를 흡수한다. 우리도 동적 로드 + 심볼 존재 여부 검사로 구현한다. |
| DCGM C API | https://github.com/NVIDIA/DCGM | 장치 profiling field | field group·watch·주기 폴링 구조를 본다. |
| `ferrisetw` | https://github.com/n4r1b/ferrisetw | ETW 실시간 소비 | `StartTrace`/`EnableTraceEx2`/`OpenTrace`/`ProcessTrace`를 감싸고, TDH로 이벤트 스키마를 해석한다. 우리는 **커널 sampling·context switch 이벤트만 고정 레이아웃으로 직접 파싱**해 TDH 비용을 없앤다. |
| `windows-rs` ETW (`Win32::System::Diagnostics::Etw`) | https://github.com/microsoft/windows-rs | Win32 ETW 원시 바인딩 | 직접 세션 구성 시 쓰는 API 표면이다. |
| krabsetw (C++) | https://github.com/microsoft/krabsetw | ETW C++ 래퍼(Microsoft) | provider/filter 콜백 모델, kernel trace 세션 이름 규칙을 참고한다. |
| TraceEvent (.NET, PerfView 내부) | https://github.com/microsoft/perfview | ETL 파서 | 이벤트 템플릿 캐싱과 스택 병합(StackWalk 이벤트를 앞 이벤트에 붙이기) 로직을 참고한다. |
| `perf-event` / `perf-event2` | crates.io | perf_event_open 래퍼 | counter group, enable/disable ioctl, `time_enabled/running` 읽기 구조를 참고한다. |
| `perf-event-open-sys` | crates.io | 원시 syscall·구조체 | `perf_event_attr` 비트필드 정의를 참고한다. |
| `linux-perf-data` / `linux-perf-event-reader` | https://github.com/mstange/linux-perf-data | perf.data 파일·레코드 파싱 | 레코드를 복사 없이 슬라이스로 읽는 방식, sample_type 비트에 따른 가변 레이아웃 파싱을 참고한다. |
| `aya` / `libbpf-rs` / libbpf | github.com/aya-rs/aya, github.com/libbpf/libbpf-rs | eBPF 로드·map·ringbuf | CO-RE 재배치, BPF ring buffer(MPSC, epoll 통지) 소비 루프를 참고한다. |
| py-spy `remoteprocess` | https://github.com/benfred/remoteprocess | 다른 프로세스 메모리 읽기·스레드 멈춤·native unwind | OS별 `process_vm_readv`/`ReadProcessMemory`, ptrace 기반 lock, libunwind-ptrace 사용을 참고한다. |
| py-spy `python_bindings` / `python_interpreters` / `python_spy` | https://github.com/benfred/py-spy/tree/master/src | 버전별 CPython 구조체와 frame 순회 | 버전별 offset 표, `co_linetable` 해석, 3.11+ `_PyInterpreterFrame` 연결, 3.12+ `_Py_DebugOffsets` 사용을 참고한다. (CPython 3.13/3.14는 외부 도구용 `_Py_DebugOffsets`를 공식 제공하므로 이것을 1순위로 쓴다.) |
| `blazesym` | https://github.com/libbpf/blazesym | 주소 → 심볼·소스 라인(ELF, DWARF, Gsym, Breakpad, 커널 kallsyms) | 주소를 **정렬해 일괄 처리**, 파일 mmap, 라인 표 캐시, Gsym(정렬된 주소 표 + 압축 inline 정보)을 참고한다. |
| `gimli` | https://github.com/gimli-rs/gimli | DWARF 파서(zero-copy, lazy) | `.debug_info`/`.debug_line`/`.eh_frame`를 필요할 때만 파싱하는 방식, CFI 평가기를 참고한다. |
| `addr2line` (crate) | https://github.com/gimli-rs/addr2line | gimli 위의 주소→라인·inline 체인 | 컴파일 단위 범위 표를 정렬해 이분 탐색하는 구조를 참고한다. |
| `object` | https://github.com/gimli-rs/object | ELF/PE/Mach-O 읽기 | 포맷 통합 인터페이스를 참고한다. |
| `symbolic` (Sentry) | https://github.com/getsentry/symbolic | DWARF/PDB/Breakpad/SymCache 심볼화 | **SymCache**(미리 만든 압축 이진 심볼 캐시, 빠른 조회)를 참고한다. |
| `pdb` / `pdb-addr2line` | https://github.com/getsentry/pdb , https://github.com/mstange/pdb-addr2line | Windows PDB 파싱 | MSF 스트림, DBI/TPI, 라인 정보 해석을 참고한다. |
| DbgHelp (Windows) | Win32 API | `SymFromAddr`, `StackWalk64` | 표준이지만 느리고 단일 스레드 전용이다. 우리는 PDB를 직접 파싱해 병렬 처리한다. |
| `framehop` | https://github.com/mstange/framehop | 빠른 스택 unwinder(x86_64, aarch64; .eh_frame, compact unwind, PE unwind) | **unwind 규칙 캐시(주소별 해시 캐시)** 와 frame pointer 우선 시도를 참고한다. |
| libunwind (nongnu, LLVM) | https://github.com/libunwind/libunwind | C unwinder, 원격 unwind(ptrace) | `unw_init_remote` 원격 unwind 주소공간 콜백 설계를 참고한다. |
| `unwind` / `findshlibs` / `backtrace` crate | crates.io | 프로세스 내 unwind, 로드된 라이브러리 목록 | 자기 프로세스 내 sampling(in-process 모드) 시 참고한다. |
| samply 내부 (`fxprof-processed-profile`, `wholesym`, `samply-symbols`, `samply-api`) | https://github.com/mstange/samply | 프로파일 출력과 심볼 서버 | Firefox Profiler 포맷의 **열 지향 테이블(stack table, frame table, func table)** 과 지연 심볼화 API를 참고한다. |
| `pprof-rs` | https://github.com/tikv/pprof-rs | in-process SIGPROF sampler | 신호 처리기에서 **할당 없는 고정 크기 hash bucket**에 스택을 넣는 구조, frame pointer와 backtrace 선택을 참고한다. |
| `inferno` | https://github.com/jonhoo/inferno | flamegraph 생성(collapse + SVG) | 스택 접기(collapse)의 빠른 병합, SVG 생성을 참고한다. agent용으로는 **SVG 대신 상위 경로 텍스트·JSON**을 낸다. |
| Perfetto trace 작성기: Perfetto C/C++ SDK(TrackEvent), `perfetto_protos`, `tracing-perfetto`, Tracy의 Chrome export | https://perfetto.dev/docs/instrumentation/tracing-sdk | Perfetto protobuf 쓰기 | protobuf를 **직접 varint 인코딩**하고, interning과 sequence flag를 쓰는 최소 writer를 만든다. |
| `tracing` + `tracing-tracy` / `tracing-chrome` | crates.io | Rust 자체 계측 | span 수명주기와 subscriber 구조를 참고한다. |
| `criterion` / `divan` | crates.io | 통계 판정 | 회귀 기반 추정, bootstrap 구현을 참고한다. |
| `hdrhistogram` | https://github.com/HdrHistogram/HdrHistogram_rust | 지연 분포 저장 | 고정 메모리로 넓은 범위를 상대 오차 내에서 기록한다. kernel 시간·launch 지연 분포에 같은 방식을 쓴다. |
| `memmap2`, `crossbeam`, `rtrb`(SPSC ring) | crates.io | mmap, lock-free 큐 | 수집 경로의 SPSC ring 설계를 참고한다. |

---

## 4.5 결과 표시 방식 (Part 1 보충: 각 도구가 결과를 어떻게 보여 주는가)

| 도구 | 표시 방식 |
|---|---|
| Nsight Systems | GUI 타임라인(행 = 프로세스·스레드·stream·GPU metric), Events View, expert system 경고, `nsys stats` 표(CLI), SQLite/Arrow/JSON export, recipe가 만드는 Jupyter 노트북 |
| Nsight Compute | section별 표·차트(SOL 막대, memory chart, roofline 산점도), Source 뷰(SASS/PTX/CUDA 라인별 stall 열), PM sampling 타임라인, rule 결과 경고·권고 문장, baseline 비교, CLI `--csv`/`--page raw`, Python report API(`ncu_report`) |
| CUPTI | 표시 없음(API). 샘플은 텍스트 출력 |
| HTA | pandas DataFrame과 plotly 그래프(rank별 막대, idle 분류 스택 막대), 증강된 trace 파일 |
| PyTorch Profiler/Kineto | `key_averages().table()` 텍스트 표, Chrome trace JSON(Perfetto/chrome://tracing), TensorBoard 플러그인(중단됨), 메모리 timeline HTML, stack collapsed 파일 |
| Perfetto | 웹 UI 타임라인(track, flow 화살표, counter 곡선), SQL 질의 결과 표, 지표(metrics) protobuf, Python API DataFrame |
| rocprofv3 / rocprofiler-sdk | CSV, JSON, Perfetto pftrace, OTF2, 요약 표 |
| rocprof-compute | CLI 텍스트 패널, 웹 GUI(대시보드), TUI, roofline PDF/HTML |
| rocprof-systems | Perfetto 타임라인, flat/tree 텍스트 프로파일(timemory), causal 결과 그래프 |
| VTune | GUI 요약(TMA 트리 + 빨간 강조), bottom-up/top-down/caller 표, 타임라인, 소스·어셈블리 뷰, CLI 보고서(csv/html) |
| unitrace / PTI | 종료 시 텍스트 요약 표, Chrome/Perfetto JSON |
| Tracy | 실시간 네이티브 GUI(타임라인, 통계, 비교, 메모리, 소스 뷰), CSV export |
| Superluminal | GUI 타임라인 + 스레드 상태 + 콜그래프 + 소스 뷰 |
| Proton | hatchet 호환 JSON 트리, `proton-viewer` 텍스트 트리(지표별 정렬), intra-kernel Chrome trace |
| XProf | 웹 UI: Overview(판정+권고), trace viewer, op profile 트리맵, roofline, memory viewer, pod viewer |
| dynolog | 지표를 로그·ODS·Prometheus로, trace는 Kineto JSON 파일 |
| Strobelight | Scuba 표·flamegraph·시계열(내부 UI) |
| DeepSeek profile-data | 원본 trace JSON(Perfetto로 보기) |
| Chakra | protobuf 그래프, 시각화 도구(그래프 뷰), 시뮬레이터 결과 |
| Composer | Chrome trace JSON, 로거 지표 |
| NVBit 도구 | 텍스트 로그·CSV(도구마다 다름) |
| compute-sanitizer | 오류별 텍스트 보고(위치·스택), XML |
| eBPF GPU 도구 | Prometheus 지표, Grafana 대시보드(p50/p95/p99), pprof/flamegraph(Parca UI) |
| DCGM/NVML | `dcgmi dmon`·`nvidia-smi` 텍스트 표, Prometheus exporter |
| py-spy | `top` 실시간 TUI, flamegraph SVG, speedscope JSON, `dump` 텍스트 스택 |
| Austin | collapsed text·MOJO, austin-tui, VS Code 확장, austin-web |
| Scalene | 라인별 HTML/웹 UI(Python/native/system 색 막대, 메모리 sparkline), JSON, CLI 표, AI 제안 버튼 |
| memray | flamegraph HTML, table HTML, tree TUI, live TUI, stats 텍스트, summary |
| samply | Firefox Profiler(브라우저) 자동 열기 |
| perf | `perf report` TUI 트리, `perf script` 텍스트, `perf stat` 표, `perf sched timehist` 표 |
| bpftrace / bcc | 텍스트 히스토그램(log2), 표, folded 스택 |
| Parca / Pyroscope / OTel | 웹 UI flamegraph·icicle·표·시계열, diff flamegraph, pprof 다운로드 |
| WPR/WPA, xperf, UIforETW, PerfView | WPA 피벗 표 + 그래프(열 끌어 놓기), UIforETW 목록 + 단축 분석, PerfView 그룹·접기 가능한 스택 뷰어 |
| coz | 라인별 "가상 속도향상 대비 처리량 변화" 그래프(웹 뷰어) |
| magic-trace | Perfetto 타임라인(모든 호출 ns 단위) |
| Intel PT(perf) | `perf script` 호출 흐름 텍스트, VTune 뷰 |
| Very Sleepy | GUI 함수 표 + 소스 |
| Optick | GUI frame 막대 + 타임라인 |
| pprof / gperftools | `pprof -top/-list/-web`, 웹 UI(flamegraph, graph, source), profile.proto |
| perf sched / schedviz | 텍스트 지연 표, 웹 CPU 타임라인 |

---

# Part 2. 기능 매트릭스 (행 = 기능, 열 = 도구, 칸 = 그 도구의 방식)

> 열이 너무 많아지지 않도록 대표 도구 12개를 열로 두고, 나머지 도구는 "기타" 열에 적었다. 빈칸(—)은 해당 기능이 없다는 뜻이다.
> 약어: nsys = Nsight Systems, ncu = Nsight Compute, Kin = PyTorch Profiler/Kineto, HTA, Perf = Perfetto, ROC = rocprofiler-sdk/compute/systems, VT = VTune, Tr = Tracy, Pr = Proton, XP = XProf, eBPF = Parca/OTel/eBPF GPU 도구, PS = py-spy.

| 기능 | nsys | ncu | Kin | HTA | Perf | ROC | VT | Tr | Pr | XP | eBPF | PS | 기타 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPU kernel/memcpy 타임라인 | CUPTI Activity, HW trace(Blackwell) | — (kernel 단위 결과만) | CUPTI Activity | Kineto 입력 분석 | 표시만 | dispatch completion signal | L0/OpenCL | GPU timestamp query | CUPTI/roctracer | CUPTI device tracer | CUPTI→USDT(Parca), uprobe는 launch만 | — | unitrace(L0 event), Composer |
| CUDA API·launch trace | Callback API | — | RecordFunction + CUPTI | 분석 | — | HSA intercept table | ITT/L0 | 수동 zone | 일부 | traceme | uprobe(GPUprobe, Ingero, bpftime) | — | Strobelight eBPF |
| CUDA graph 추적 | graph/node 단위, device-launched graph node(2026.2) | graph 단위 profiling | graph 단위 | — | — | HIP graph node 귀속(ROCm 10.0) | — | — | — | — | Ingero uprobe | — | — |
| op ↔ kernel 연결 | NVTX + correlation | NVTX 필터 | external correlation ID | correlation 사용 | flow 화살표 표시 | correlation ID | ITT | — | scope 귀속 | XLA op 메타데이터 | 스택-launch 결합 | — | DLProf(중단) |
| HW counter (kernel 단위) | — | Range profiler + replay | — | — | — | AQL PMC packet, 다중 pass | L0 metric query | — | 지표 주석(flops) | — | — | — | NVBit(계측), DCGM 없음 |
| 장치 counter 시계열 | GPU metrics sampling | PM sampling(kernel 내부) | — | counter 증강 | counter track | device-wide counter sampling, SPM(beta) | metric streamer | — | — | — | — | — | DCGM profiling field, dynolog |
| PC·warp stall sampling | — | warp sampling, PM 기반 warp stall(2025.4.1) | — | — | — | PC sampling(MI300) | EU stall | — | — | — | — | — | CUPTI PC Sampling API |
| SASS/명령 단위 지표 | — | Source 뷰 + SASS metric | — | — | — | — | 어셈블리 뷰 | — | — | — | — | — | NVBit, SASS Metrics API, Neutrino |
| kernel 내부 구간 시간 | — | PM sampling 근사 | — | — | — | thread trace(ATT) | — | — | intra-kernel 계측(globaltimer) | — | bpftime GPU eBPF | — | Neutrino probe |
| SOL / compute vs memory 판정 | GPU metric 요약 | SOL section | — | — | — | SOL 패널 | GPU 분석 | — | — | roofline 기반 | — | — | — |
| Roofline (계층) | — | L1/L2/DRAM roofline | — | — | — | HBM/L2/L1/LDS | CPU/GPU roofline | — | — | op roofline | — | — | ERT(천장 실측) |
| Top-down 병목 분류 | expert rule | rule + stall 계층 | — | idle 분류 | — | 계층 패널 | TMA 트리 | — | — | input/host/device 판정 | — | — | perf `--topdown`, Saiz 2022 |
| 학습 step 분해 | NVTX 구간 | — | schedule step | temporal breakdown | — | — | — | frame | — | step 분해 | — | — | Composer 루프 이벤트 |
| comm-comp overlap | NCCL trace 시각 | — | NCCL 메타 | overlap % | — | RCCL trace | — | — | — | communication 분해 | — | — | DeepSeek trace(검증용) |
| GPU idle 원인 | 규칙(gap) | — | — | host/kernel/other 분류 | — | — | — | — | — | — | — | — | — |
| critical path | — | — | — | DAG 최장 경로 | — | — | — | — | — | — | — | — | Chakra 그래프 |
| what-if / causal | — | — | — | — | — | causal 모드(rocprof-sys) | — | — | — | — | — | — | coz(가상 speedup), Daydream, Chakra+ASTRA-sim |
| CPU 스택 sampling | perf/ETW sampling | — | — | — | callstack sampling | timer sampling | PEBS/user-mode | sampling | — | — | eBPF + BPF unwind | 외부 메모리 읽기 | samply, perf, ETW, Superluminal, Very Sleepy, gperftools |
| Python frame 복원 | sampling backtrace | — | PyEval profile 콜백 | — | — | — | Python 지원 | — | — | Python traceme | BPF 안 Python unwinder | 외부 구조체 순회 | Austin, Scalene(신호), memray(shadow stack) |
| native+Python 병합 스택 | 지원 | — | with_stack | — | — | — | 지원 | — | — | — | 지원(OTel) | `--native` | Austin(일부) |
| GIL·인터프리터 대기 | GIL trace | — | — | — | — | — | — | — | — | — | — | `--gil` | Scalene |
| off-CPU·대기 원인 | OS runtime trace, 스레드 상태 | — | — | — | sched track | — | Threading 분석 | context switch | — | — | offcputime | `--idle` | bcc offcputime/offwaketime, ETW ReadyThread, Superluminal |
| 스케줄 지연(run-queue) | 스레드 상태 | — | — | — | ftrace sched | — | — | — | — | — | runqlat | — | perf sched, schedviz |
| lock contention | OS runtime(futex) | — | — | — | — | — | Threading | lock zone | — | — | — | — | gperftools mutex profile, bcc |
| 메모리 할당 추적(CPU) | — | — | profile_memory | memory BW | heapprofd | — | Memory Consumption | 할당 훅 | — | memory profile | — | — | memray(PLT 훅), Scalene(threshold), tcmalloc 확률 sampling |
| GPU 메모리 할당·OOM | CUDA memory trace | — | caching allocator 이벤트 | — | — | — | — | — | — | memory viewer | GPUprobe 누수 | — | PyTorch memory snapshot |
| HW PMU / CPU counter | CPU counter sampling | — | — | — | perf counter | — | 전체 | — | — | — | perf event | — | perf, nanobench |
| 분기 전체 기록(Intel PT) | — | — | — | — | — | — | 지원 | — | — | — | — | — | magic-trace, libipt |
| 순환 버퍼 + 트리거 저장 | — | — | — | — | ring buffer 모드 | — | — | — | — | — | — | — | magic-trace, UIforETW |
| on-demand 원격 트리거 | CLI start/stop | — | dynolog 연동 | — | traced 설정 | — | attach | 네트워크 연결 | — | 원격 capture | 상시 | PID attach | dynolog |
| 상시 continuous profiling (<1%) | — | — | — | — | — | — | — | — | — | — | 19 Hz + 커널 집계 | — | Pyroscope, Strobelight, dynolog, GWP |
| 오버헤드 예산 자동 조절 | — | — | — | — | — | — | — | — | — | — | 일부 | 속도 경고 | Strobelight |
| 계측 zone API | NVTX | NVTX range | record_function | — | TrackEvent | roctx | ITT | zone 매크로 | scope | traceme | USDT | — | Optick |
| 결과 timeline UI | GUI | PM 타임라인 | Chrome JSON | — | 웹 UI | Perfetto | GUI | GUI | Chrome trace | trace viewer | — | — | Superluminal, magic-trace |
| flamegraph / 트리 | 콜트리 | — | stack 파일 | — | flamegraph | 트리(timemory) | bottom-up | 통계 | hatchet 트리 | op 트리맵 | flamegraph | SVG/speedscope | inferno, pprof, samply |
| SQL·프로그램식 질의 | SQLite export | Python report API | — | pandas | Trace Processor SQL | — | — | — | — | — | — | — | — |
| trace diff / 전후 비교 | 다중 보고서 | baseline 비교 | — | trace diff | — | — | 비교 | 비교 뷰 | — | — | diff flamegraph | — | Pyroscope diff, criterion |
| 통계적 판정 | — | — | — | — | — | — | — | — | — | — | — | — | criterion(bootstrap), hyperfine, nanobench, Google Benchmark |
| 권고 문장 | expert system | rule 권고 | — | — | — | — | 강조 + 설명 | — | — | Overview 권고 | — | — | Scalene AI 제안, DLProf |
| 멀티 rank 집계 | recipe | — | 파일별 | 멀티 rank | — | — | — | — | — | pod viewer | 플릿 | — | Strobelight |
| 환경·throttle 기록 | 일부(clock) | clock 고정·기록 | — | — | — | — | 플랫폼 정보 | — | — | — | — | — | NVML throttle reason, nanobench 경고 |
| 정확성 검사 | — | — | — | — | — | — | — | — | — | — | — | — | compute-sanitizer |
| 측정 시간 | 수 초~분 + 후처리 분 | kernel당 수십~수백 배 | step 몇 개 | 오프라인 | — | 다중 pass | 수십 초~분 | 실시간 | 빠름 | 지정 구간 | 상시 | 실시간 | coz 수 분 |

---

# Part 3. 단일 통합 도구 `fta-prof`

목표: 위 매트릭스의 모든 행을 하나의 도구로 제공하되, 기본 측정 시간은 **수 초(기본 예산 10 s, 상한 사용자 지정)** 이고, 가장 좋은 기존 도구보다 빠르게 결과를 낸다. 속도 원칙은 다음과 같다.

- **sampling 우선, replay 금지(기본)**: 정밀 replay는 상위 kernel 몇 개에만, 남은 예산 안에서만 한다.
- **steady-state에서 시작해 수렴하면 즉시 멈춤**: CI 반폭이 목표에 도달하면 예산 전에 끝낸다.
- **스트리밍 분석**: 수집 중에 집계하므로 후처리 대기가 없다.
- **attach/detach**: 재시작 없이 붙었다 떼고, 측정하지 않을 때 비용은 0이다.
- **주소만 수집, 심볼화는 나중에 한 번**: 주소를 정렬해 일괄로 병렬 처리하고 캐시한다.
- **1회 실측 후 캐시**: 장치 roofline 천장과 Python 구조체 offset은 한 번 재고 저장한다.

| 기능 | fta-prof 제공 방식 | 최고 기존 도구보다 빠른 이유 |
|---|---|---|
| GPU kernel/memcpy 타임라인 | 자체 CUPTI Activity 수집기(버퍼 풀, zero-copy 파싱), 가능하면 HW trace | nsys와 같은 데이터, 후처리 없이 스트리밍 집계 |
| CUDA API·launch trace | 필요한 domain만 Callback, 기본은 Activity의 runtime/driver 레코드 | 콜백 범위 최소화 |
| CUDA graph 추적 | graph·node 단위 Activity + capture/instantiate/launch 훅 | 짧은 창에서만 node 단위 |
| op ↔ kernel 연결 | correlation ID + dispatcher 콜백 일부 + 외부 Python 스택 | Kineto처럼 모든 op 계측을 하지 않음 |
| HW counter (kernel 단위) | 1 pass로 얻는 최소 counter 집합, 정밀 replay는 예산 안 상위 N개만 | ncu는 모든 kernel replay, 우리는 선택 replay |
| 장치 counter 시계열 | PM sampling + 장치 metric 주기 sampling | 1 pass |
| PC·warp stall sampling | continuous PC sampling을 함수·라인별로 집계 | 1 pass, 직렬화 없음 |
| SASS/명령 단위 지표 | PC sample을 SASS에 매핑, 필요 시 SASS Metrics를 kernel 1~2개에만 | NVBit보다 수십~수백 배 빠름 |
| kernel 내부 구간 시간 | 우리 kernel에 globaltimer 매크로 + PM sampling | Proton 방식, replay 없음 |
| SOL / compute vs memory | 1 pass counter + 셰이프 기반 FLOP·byte 계산 | ncu SOL과 같은 판정을 replay 없이 |
| Roofline (계층) | 천장 1회 실측(캐시) + kernel 점 추정 | 장치당 한 번만 측정 |
| Top-down 병목 분류 | 3층 분류기(학습 단계 → device → stall), CPU TMA L1~L2 | 수집 중 계산 |
| 학습 step 분해 | step 경계 자동 검출 + 범주별 합산 | 사용자 주석 불필요 |
| comm-comp overlap | stream 구간 합집합·교집합을 스트리밍 계산 | HTA 오프라인 대비 즉시 |
| GPU idle 원인 | launch 시각과 kernel 시작 비교로 host-wait·launch-bound·sync 분류 | 동일 |
| critical path | 실시간 DAG 구축, 종료 시 최장 경로 | 수 ms |
| what-if / causal | DAG 재생 시뮬레이션 | coz 실험(분)을 시뮬레이션(ms)으로 |
| CPU 스택 sampling | Linux perf_event ring buffer, Windows ETW 커널 세션(대체: Suspend+GetThreadContext), 사후 unwind | 주소만 수집 |
| Python frame 복원 | `_Py_DebugOffsets` + 버전별 offset 표로 외부 읽기 | 대상 멈춤 없음 |
| native+Python 병합 | 인터프리터 frame 위치에 Python frame 삽입 | 사후 처리 |
| GIL·인터프리터 대기 | GIL 보유 스레드 표시 + 대기 시간 | sampling 시 함께 읽음 |
| off-CPU·대기 원인 | sched_switch/wakeup(Linux), context switch/ReadyThread(Windows), wakeup 스택 | 커널 쪽 집계 |
| 스케줄 지연 | run-queue 지연 히스토그램 | 동일 |
| lock contention | futex/WaitForSingleObject 대기 + 깨운 스택 | 동일 |
| CPU 메모리 할당 | 지수 간격 확률 sampling(PLT 훅) | memray 전수 계측 대비 수십 배 저렴 |
| GPU 메모리·OOM | caching allocator 이벤트와 segment 지도, OOM 직전 스냅샷 | 이벤트만 |
| HW PMU / CPU counter | perf_event group + multiplex 보정 | 동일 |
| 분기 전체 기록 | 선택: 짧은 Intel PT 창 | ms 단위 창만 |
| 순환 버퍼 + 트리거 | 상시 경량 링버퍼, 이상 step 시 저장 | 이상일 때만 |
| on-demand 원격 트리거 | 상주 데몬 + "다음 N step" 요청 | 재시작 없음 |
| 상시 continuous (<1%) | 저주파 sampling + 장치 metric | 동일 |
| 오버헤드 예산 자동 조절 | 자체 비용 측정 → 빈도 제어 | 예산 보장 |
| 계측 zone API | rdtsc + thread-local SPSC queue + 정적 위치(Tracy식), NVTX 수용 | zone당 수 ns |
| timeline UI | Perfetto 호환 protobuf 직접 인코딩 | 별도 변환 없음 |
| flamegraph / 트리 | 접힌 스택, 계층 트리 JSON, 상위 경로 텍스트 | agent는 텍스트로 바로 읽음 |
| 프로그램식 질의 | 열 지향 이벤트 저장소 + 간단 쿼리 | SQLite export 불필요 |
| trace diff / 전후 비교 | 두 측정의 정규화 비교 | 동일 |
| 통계적 판정 | bootstrap CI + Mann-Whitney, 3단 판정 | 수렴 시 즉시 종료 |
| 권고 문장 | TOML 규칙 → findings JSON(판정, 근거, 신뢰도, 예상 이득, 조치) | 수집 직후 |
| 멀티 rank 집계 | rank별 요약만 보내 병합, straggler 탐지 | 원본 trace 전송 없음 |
| 환경·throttle 기록 | 장치·소프트웨어 지문 + throttle reason | 자동 |
| 정확성 검사 | 범위 밖. 필요하면 compute-sanitizer 실행을 권고 | — |

(별도 체크리스트: `docs/FTA_PROF_CAPABILITIES.md`)

## 5. fta-prof에 구축할 기능 Top 15 (우선순위순)

1. **Replay 없는 1 pass GPU 수집기.** CUPTI Activity(kernel/memcpy/sync) + continuous PC sampling + PM sampling + 장치 counter sampling을 직접 구현한다. NCU replay(10~1000배)를 기본 경로에서 없애는 것이 "몇 초 측정"의 핵심이자 Nsight를 넘는 지점이다.
2. **Steady-state 자동 시작·정지 판정기.** step 경계를 자동으로 찾고, 변화점 검출 + CV + CI 반폭으로 수렴을 판정해 멈춘다. 시간 예산이 항상 우선한다.
3. **attach → 수집 → detach 주기.** injection(`CUDA_INJECTION64_PATH`)이나 사용자공간 훅으로 실행 중 프로세스에 붙고 `cuptiFinalize`로 뗀다. 재시작 없이 몇 초만 측정한다(dynolog 방식 원격 트리거 포함).
4. **학습 단계 시간 분해(HTA식, 스트리밍).** compute / comm / memcpy / idle(host-wait·launch-bound·sync) 비율, comm-comp overlap, stream queue 길이를 수집 중에 계산한다.
5. **agent용 findings JSON.** 판정(`bound`), 근거 지표, 신뢰도, 예상 이득, 권고 조치를 낸다(XProf overview + NCU rule 형식). 규칙은 데이터(TOML)로 정의한다.
6. **외부 Python 스택 리더 + native + CUDA 통합 콜스택.** `_Py_DebugOffsets`와 버전별 표로 Python frame을 외부에서 읽고, native unwind와 병합하고, correlation ID로 kernel에 귀속한다. GIL 보유도 표시한다.
7. **3층 병목 분류기.** 학습 단계 → device(compute/memory/latency/occupancy, SOL) → kernel(warp stall)로 내려간다. CPU 쪽은 TMA L1~L2를 계산한다.
8. **Hierarchical roofline.** 장치 천장을 ERT식 microbenchmark로 한 번 실측해 캐시하고, kernel 점을 replay 없이 counter·셰이프로 추정해 "천장까지 거리 × 시간 비중"으로 순위를 매긴다.
9. **What-if 시뮬레이터(causal profiling의 GPU판).** 의존성 그래프(CPU op, launch, stream 순서, sync, collective)를 만들고 노드 시간을 바꿔 재생해 "이걸 고치면 step이 몇 % 빨라지는가"를 낸다(Daydream/Chakra/coz).
10. **Launch-bound·CUDA graph 진단.** kernel 수, kernel 시간 대비 launch 간격, CPU dispatch 시간을 비교하고 graph capture·launch를 추적해 CUDA graph나 fusion 권고를 낸다.
11. **초저비용 CPU sampler (OS별 직접 구현).** Linux는 perf_event_open ring buffer + 사용자 스택 사본 + 사후 DWARF unwind(compact unwind table, 규칙 캐시), Windows는 ETW 커널 세션 직접 구성(대체로 Suspend/GetThreadContext), 심볼화는 사후 일괄(주소 정렬, 자체 ELF/DWARF/PDB 파서, 캐시)로 한다.
12. **스레드 상태·off-CPU·스케줄 분석.** sched_switch/wakeup(Linux), context switch/ReadyThread(Windows)로 dataloader·pin-memory·NCCL proxy·메인 스레드의 대기 원인과 run-queue 지연을 잰다.
13. **오버헤드 예산 제어 루프 + 상시 경량 모드.** 자체 비용을 계속 재서 sampling 빈도를 자동 조절하고(Strobelight식), 평소 <1%로 돌다가 이상 step이 나오면 직전 링버퍼만 보존한다(magic-trace·UIforETW식).
14. **장치·환경 지문과 throttle 판정.** clock, 전력, 온도, throttle reason, PCIe 세대·폭, 드라이버·CUDA·torch 버전, 메모리 allocator 상태를 기록하고, 하드웨어 원인이면 따로 보고한다.
15. **전후 비교 diff + 통계 판정 + 자체 포맷.** 두 측정의 step 시간·kernel 분포를 bootstrap CI와 Mann-Whitney로 "개선 / 회귀 / 구분 불가"로 판정한다. 출력은 직접 인코딩한 Perfetto 호환 protobuf와 열 지향 이벤트 저장소(SQL식 질의)로 내서 사람과 agent가 같은 데이터를 쓴다.

---

## 출처 (이번 조사에서 직접 확인한 것)
- [Nsight Systems Release Notes](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html), [2026.1](https://docs.nvidia.com/nsight-systems/2026.1/ReleaseNotes/index.html), [2025.6.1 공지](https://forums.developer.nvidia.com/t/nsight-systems-2025-6-1-desktop-server-x86-64-arm-sbsa-release-announcement/352230), [2025.2.1 공지](https://forums.developer.nvidia.com/t/nsight-systems-2025-2-1-desktop-server-x86-64-arm-sbsa-release-announcement/327618)
- [Nsight Compute 2025.4](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/updates-2025-4.html), [2025.4.1](https://developer.nvidia.com/nsight-compute-2025_4-new-features), [2026.4.0](https://developer.nvidia.com/nsight-compute-2026_4-new-features), [2025.1](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/updates-2025-1.html)
- [Polar Signals: Continuous NVIDIA CUDA Profiling In Production (2025-10)](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- [GPUprobe](https://dev.to/ethgraham/snooping-on-your-gpu-using-ebpf-to-build-zero-instrumentation-cuda-monitoring-2hh1), [eBPF CUDA tracing 튜토리얼](https://dev.to/yunwei37/ebpf-tutorial-tracing-cuda-gpu-operations-45eb), [Ingero](https://dev.to/ingero/cuda-graphs-the-8-year-overnight-success-and-the-observability-gap-3hn6), [FOSDEM 2025](https://fosdem.org/schedule/event/fosdem-2025-5162-auto-instrumentation-for-gpu-performance-using-ebpf), [bpftime](https://github.com/eunomia-bpf/bpftime), [zymtrace](https://thenewstack.io/zymtrace-launches-end-to-end-gpu-and-cpu-observability/)
- 2026-12-12 재확인: 위 본문 각 항목 옆 URL(GitHub releases API, NVIDIA/AMD/Intel 공식 문서, USENIX). **[확인 불가]** 표시는 1차 출처를 찾지 못한 것이다.
- 메커니즘·오버헤드 서술(예: kernel당 비용, zone당 ns)은 대부분 각 도구 문서의 일반 설명 수준이며, 수치는 구현 전에 직접 측정해 확인할 것.
