# fta-prof 참고 도구·기법 조사 (2026-12-12 기준)

> 범위: ML 학습용 CPU+GPU 프로파일러 `fta-prof`(Rust/C++/CUDA)를 위한 참고 자료.
> 표기: **[확인]** = 이번 조사에서 웹 검색으로 버전·날짜를 확인함. **[추정]** = 학습 지식 기준(2026 상반기)이므로 버전은 쓰기 전에 다시 확인할 것.
> 라이선스 열의 "차용" 판단: MIT/Apache/BSD = 코드 차용 가능, GPL/LGPL = 별도 프로세스·동적 링크로만 사용하거나 아이디어만 참고, 독점 = 아이디어만 참고.

---

## 1. GPU 프로파일러·트레이서

| 도구 | 링크 | 최신 버전/날짜 | 언어 | 측정 대상 | 오버헤드/속도 | 가져올 점 | 라이선스 |
|---|---|---|---|---|---|---|---|
| Nsight Systems | https://docs.nvidia.com/nsight-systems/ReleaseNotes/ | 2026.x (2026.1: Python 3.14 sampling, 2026.2: hardware trace를 켜면 device-launched graph를 node 단위로 trace) **[확인]**. 2025.6.1: CUDA Graph host-function node trace, system-wide CUDA trace scope, Python sampling backtrace 개선 **[확인]**. 2025.2: Blackwell용 hardware 기반 저오버헤드 CUDA trace(beta) **[확인]** | C++ (독점) | CPU sampling, OS runtime, CUDA API/kernel/memcpy, NVTX, NCCL, GPU metrics sampling(SM active, Tensor active, DRAM BW, PCIe/NVLink), Python backtrace | trace 기준 수 %, 단 리포트 후처리(`nsys stats`, SQLite export)가 느림 | ① `--capture-range=cudaProfilerApi/nvtx` + `--duration`로 구간만 캡처 ② GPU metrics 저주파 sampling(10 kHz 수준)으로 timeline 위에 SM/TC/DRAM 활용률 표시 ③ CUDA graph를 graph 단위/node 단위로 선택 ④ Python sampling 콜스택을 CUDA launch와 연결 ⑤ `nsys analyze` expert rule(동기화 과다, 작은 memcpy, GPU idle gap) → fta findings 규칙의 원형 | 독점 (아이디어만) |
| Nsight Compute (ncu) | https://docs.nvidia.com/nsight-compute/ReleaseNotes/ | 2026.4.0 (PM sampling 수정, Rubin UTCMMA section) **[확인]**. 2025.4: CUDA tile workload profiling. 2025.4.1: PM sampling으로 warp-stall 수집, 기본값을 "Not Issued" stall로 변경 **[확인]** | C++ (독점) | kernel 단위 HW counter, SOL(speed-of-light), roofline, memory chart, source/SASS 단위 warp-state sampling, PM sampling timeline | **매우 느림**: kernel replay(수십~수백 pass)로 kernel당 10~1000배 | ① section/rule 파일(`.section`, Python rule) 구조 → 우리 findings 규칙 DSL의 원형 ② SOL %→ "compute vs memory bound" 1차 분류 ③ warp-state sampling(SASS PC + stall reason)은 **replay 없이** 1 pass로 수집 가능 → 우리는 이것만 기본 켜기 ④ PM sampling(시간축 counter)은 1 pass. **replay 대신 PM sampling + PC sampling만 쓰는 "fast mode"** 가 핵심 차별점 | 독점 |
| CUPTI (+ samples) | https://docs.nvidia.com/cupti/ , CUDA toolkit `extras/CUPTI/samples` | CUDA 13.x 동반 **[추정]** | C API | Activity API(kernel/memcpy/sync 타임스탬프), Callback API, Profiling/Range Profiler API, PM Sampling API, PC Sampling API, SASS Metrics API(CUDA 12.4+에서 추가) | Activity trace ~1–5%, PC sampling 주기 조절 가능, Range profiler는 replay 필요 | 우리 GPU 백엔드의 실제 기반. sample: `pc_sampling_continuous`, `pm_sampling`, `sass_source_map`, `range_profiling`, `cupti_finalize`(detach), `checkpoint`. **`CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL` + buffer callback**, `cuptiFinalize`로 동적 detach → "몇 초만 붙였다 떼기" | NVIDIA 샘플은 BSD식 허용 라이선스, 라이브러리는 재배포 가능 |
| NVIDIA DLProf → 후계 | DLProf는 2021 이후 사실상 중단 | — | — | — | — | 후계는 Nsight Systems의 PyTorch/NVTX 연동 + `nsys recipe`(nvtx_gpu_proj_trace, cuda_gpu_kern_pace 등, Python으로 multi-report 분석) **[추정]**. recipe의 "여러 rank 리포트를 pandas로 집계" 패턴 참고 | — |
| HTA (HolisticTraceAnalysis) | https://github.com/facebookresearch/HolisticTraceAnalysis | 0.5.x 계열, 활발 **[추정]** | Python | Kineto trace 사후 분석: temporal breakdown(compute/comm/idle), idle-time 원인 분류(host wait / kernel wait / other), comm-comp overlap, kernel 통계, CUDA kernel launch 통계, memory bandwidth, trace diff, critical path(lightweight) | 오프라인, trace 크기에 비례 | **findings 정의를 거의 그대로 가져오기**: idle 분류, overlap %, "launch 지연 > kernel 실행시간" 탐지, trace diff(전후 비교). critical-path 분석 | MIT (차용 가능) |
| PyTorch Profiler / Kineto | https://github.com/pytorch/kineto | PyTorch 2.9/2.10 동반 **[추정]** | C++/Python | CPU op, CUDA kernel(CUPTI), memory, stack, FLOPs 추정, `schedule(wait,warmup,active,repeat)` | active step만 trace; 수 %~수십 % (record_shapes/with_stack 시 증가) | ① **`schedule(wait, warmup, active)` = 우리 steady-state 창의 원형** ② op ↔ kernel 연결은 correlation ID ③ dynolog 연동 on-demand trace ④ Chrome trace JSON 출력 | BSD-3 (차용 가능) |
| Perfetto | https://perfetto.dev , https://github.com/google/perfetto | v50+ 계열, 매월 릴리스 **[추정]** | C++ | 트레이스 포맷(protobuf), UI, Trace Processor(SQL) | UI가 GB 단위 trace 처리 | ① **출력 포맷을 Perfetto protobuf로** (Chrome JSON보다 작고 빠름, track/flow/counter 지원) ② trace_processor를 SQL 질의 엔진으로 쓰면 agent가 직접 쿼리 가능 ③ Python API `perfetto.trace_processor` | Apache-2.0 |
| AMD rocprofiler-sdk / rocprofv3 / rocprof-compute(구 omniperf) / rocprof-sys(구 omnitrace) | https://github.com/ROCm/rocprofiler-sdk | ROCm 7.x 동반 **[추정]** | C++ | HIP/HSA API trace, kernel dispatch, counter, PC sampling(MI200+/MI300), roofline, SPI/SQ 분석 | rocprofv3 trace는 가벼움, rocprof-compute는 다중 pass | ① rocprofiler-sdk의 **buffer/callback 이중 API 설계**가 CUPTI보다 깔끔 → 우리 백엔드 추상화 모델 ② rocprof-compute의 hierarchical roofline + "speed-of-light" 패널 구조 ③ rocprof-sys의 Perfetto 직출력 | MIT (차용 가능) |
| Intel VTune / unitrace / PTI | https://github.com/intel/pti-gpu | 활발 **[추정]** | C++ | VTune: TMA, GPU offload/hotspots. unitrace: Level Zero/OpenCL/SYCL trace, HW metric | unitrace는 가벼움 | VTune의 **TMA(Top-down) 계층 표시**와 "Microarchitecture Exploration" 결과 → 근거·임계값 기반 findings 형식. PTI의 metric 수집 루프 | VTune 독점 / pti-gpu MIT |
| Tracy | https://github.com/wolfpld/tracy | 0.12/0.13 계열 **[추정]** | C++ | 계측 zone(ns), sampling, GPU zone(CUDA 지원은 0.11+ 추가), lock, memory | zone당 ~2–5 ns, 매우 낮음 | ① lock-free per-thread queue + rdtsc 타임스탬프 ② **CUDA GPU zone을 CUPTI로 시간 보정**하는 방식 ③ 클라이언트 on-demand 연결 | BSD-3 (차용 가능) |
| Superluminal | https://superluminal.eu | 상용, 활발 | C++ | Windows/Xbox/PS sampling (8 kHz), 계측 이벤트 | 낮음 | Windows에서 ETW 기반 고빈도 sampling + 스레드 상태(wait/ready 이유) 시각화. Windows 지원 시 UX 기준점 | 독점 |
| Proton (Triton profiler) | https://github.com/triton-lang/triton/tree/main/third_party/proton | Triton 3.4/3.5 계열, 활발 **[추정]** | C++/Python | CUPTI/roctracer 기반 kernel 시간, scope/flops 주석, **intra-kernel instrumentation**(GPU 내부 cycle 카운터로 warp별 구간 시간) | 매우 가벼움, "hatchet" 트리 출력 | ① **계층형 tree 출력**(scope→kernel) = agent 친화 ② intra-kernel 계측(globaltimer/clock 레지스터) ③ metric을 scope에 귀속시키는 방식 | MIT |
| Chakra Execution Trace | https://github.com/mlcommons/chakra | 활발 **[추정]** | Python/protobuf | PyTorch ET + Kineto 병합 → 표준 그래프(노드: comp/comm/mem, 의존성) | 오프라인 | 실행 의존성 그래프를 저장 → **what-if 시뮬레이션**("이 kernel 2배 빨라지면 step 시간?") | MIT |
| XProf (구 TensorBoard Profiler) | https://github.com/openxla/xprof | 2025에 독립 저장소로 개편 **[추정]** | C++/Python | TPU/GPU step-time 분해, op profile, roofline, memory, trace viewer | 지정 구간 capture | **Overview page의 "input-bound / device-bound / host-bound" 자동 판정과 추천 문구** → findings 상위 요약의 모범 | Apache-2.0 |
| dynolog | https://github.com/facebookincubator/dynolog | 활발 **[추정]** | C++ | 항시 켜진 데몬: CPU/GPU(DCGM) 저주파 metric + **on-demand PyTorch trace 트리거** | <1% | 데몬 ↔ 프로세스 IPC로 "지금 N step trace" 요청 → 재시작 없는 attach | MIT |
| Strobelight (Meta) | 블로그: engineering.fb.com (2025-01) | 내부 도구, 일부 BPF 프로그램 공개 | C++/BPF | eBPF 기반 다수 profiler 조합(CPU, off-CPU, memory, GPU 이벤트) | 상시 저오버헤드 | 여러 경량 profiler를 **조합·스케줄**하는 오케스트레이터 개념 | 대부분 비공개 |
| DeepSeek profile-data | https://github.com/deepseek-ai/profile-data | 2025-02 | 데이터 | DeepEP/DualPipe 학습·추론 Kineto trace 공개 | — | 계산-통신 overlap을 보여주는 **레퍼런스 trace**: 우리 분석기의 회귀 테스트 입력으로 사용 | MIT |
| Composer / MosaicML profiler | https://github.com/mosaicml/composer | 유지보수 저조 | Python | dataloader/system/torch profiler 통합, schedule | — | 학습 루프 이벤트(epoch/batch/dataloader wait)를 timeline에 같이 기록 | Apache-2.0 |
| Parca-agent CUDA profiling | https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling | v0.43.0 (2025-10) **[확인]** | Go/C/eBPF | CUPTI + USDT + eBPF로 kernel 시간을 상시 수집 | 상시 사용 가능하다고 주장 | **CUPTI 콜백을 USDT probe로 내보내고 eBPF가 수집**하는 구조 → 프로세스 내 부담 최소 | Apache-2.0 |
| GPUprobe | https://dev.to/ethgraham/... (블로그) | 2024–25 **[확인]** | Rust(aya)/eBPF | libcudart uprobe: malloc/free 누수, launch 패턴 | <4% 자칭 | Rust+eBPF uprobe로 **코드 수정 없이** CUDA API 관찰 | 확인 필요 |
| Ingero | dev.to/ingero | 2025–26 **[확인]** | Go/eBPF | CUDA runtime/driver + graph capture/launch uprobe, ROCm HIP도 | <2% 자칭 | CUDA graph launch를 uprobe로 잡는 방법 | Apache-2.0 + GPL-2.0(BPF) |
| bpftime / eGPU | https://github.com/eunomia-bpf/bpftime | 활발 **[확인]** | C++ | 사용자공간 eBPF, **GPU kernel 안에서 eBPF 실행**(PTX 주입) | uprobe가 커널 uprobe보다 ~10배 빠름 | 사용자공간 uprobe로 cudaLaunchKernel 훅 비용 절감; device-side probe 연구 | MIT |
| Neutrino | https://github.com/neutrino-gpu/neutrino (OSDI'25 논문) **[추정]** | 2025 | Python/C | PTX/어셈블리 수준 probe를 kernel에 주입, "DMAT" 메모리 접근 시각화 | probe 종류에 따라 수 %~ | **NCU replay 없이** 명령 수준 계측을 1회 실행에 얻는 방법 | Apache-2.0 **[추정]** |
| NVBit 기반 도구 | https://github.com/NVlabs/NVBit | 1.7.x **[추정]** | C++ | SASS 동적 계측(instr count, mem trace) | 수배~수백배 느림 | 필요 시 "deep mode" 전용. 기본 경로로는 부적합 | NVIDIA 독자(연구·비상업 허용 조건 확인) |
| DCGM / NVML | https://github.com/NVIDIA/DCGM | 4.x **[추정]** | C++ | 장치 수준 SM active, Tensor active, DRAM active, PCIe/NVLink, 전력, clock throttle reason | <1%, 1–100 ms 주기 | **DCGM profiling field(1001–1012)** 로 replay 없이 Tensor-pipe 사용률 등 획득. clock throttle reason 은 findings 필수 항목 | Apache-2.0 |

## 2. CPU 프로파일러

| 도구 | 링크 | 최신 | 언어 | 측정 | 오버헤드 | 가져올 점 | 라이선스 |
|---|---|---|---|---|---|---|---|
| py-spy | https://github.com/benfred/py-spy | 0.4.x (Python 3.13 지원) **[추정]** | Rust | 외부 프로세스에서 Python stack sampling, `--native`, `--gil`, `--idle` | 대상 프로세스 거의 0 (별도 프로세스, process_vm_readv) | **remoteprocess + python 버전별 구조체 바인딩**으로 Python frame 읽기, native+python stack 병합, GIL 보유 스레드 식별 | MIT |
| Austin | https://github.com/P403n1x87/austin | 3.7/4.x **[추정]** | C | 외부 frame sampling, 메모리 모드 | 매우 낮음, μs급 주기 | 단순한 텍스트 collapsed 포맷, 시간축 보존 | GPL-3 (아이디어만) |
| Scalene | https://github.com/plasma-umass/scalene | 1.5.x **[추정]** | Python/C++ | CPU(Python vs native 분리), GPU, memory, copy volume, **AI 최적화 제안** | 10–20% | **Python 시간 vs native 시간 vs system 시간 분리** + LLM 제안 출력 형식 | Apache-2.0 |
| memray | https://github.com/bloomberg/memray | 1.x **[추정]** | C++/Cython | 할당 추적(Python+native), flamegraph | 계측 방식이라 큼 | 할당 trace 압축 포맷, live 모드 | Apache-2.0 |
| samply | https://github.com/mstange/samply | 0.13.x **[추정]** | Rust | Linux perf_event / macOS / **Windows ETW** sampling → Firefox Profiler 포맷 | 낮음 | ① **크로스플랫폼 sampler 구조** ② `fxprof-processed-profile` crate로 출력 ③ Windows ETW 경로 | MIT/Apache-2.0 |
| perf | kernel.org | 커널과 함께 | C | PMU counter, sampling, `perf stat --topdown`, `perf sched`, `perf trace` | 1–5% | `perf stat -M TopdownL1`, `perf sched timehist`, `perf c2c`. mmap ring buffer 사용 패턴 | GPL-2 (도구 호출만) |
| bpftrace / bcc / libbpf-tools | github.com/bpftrace, iovisor/bcc | bpftrace 0.2x **[추정]** | C/C++ | 커널/사용자 동적 추적 | 이벤트당 ~100 ns | offcputime, runqlat, biolatency 같은 **off-CPU·스케줄 지연** 분석 → dataloader stall 진단 | Apache-2.0 (BPF 부분 GPL) |
| Parca / Pyroscope (Grafana) | parca.dev, grafana.com/oss/pyroscope | 활발 | Go/eBPF | 상시 continuous profiling, pprof 저장 | <1% (19–100 Hz) | **DWARF 없이 eBPF에서 .eh_frame 기반 unwind 테이블** 로 stack 수집(parca-agent), OpenTelemetry eBPF profiler(Elastic 기증)와 동일 계열 | Apache-2.0 |
| OpenTelemetry eBPF profiler | https://github.com/open-telemetry/opentelemetry-ebpf-profiler | 활발 **[추정]** | Go/C | 언어 무관 whole-system sampling, Python/JVM 등 인터프리터 unwind를 eBPF 안에서 수행 | <1% | **eBPF 안에서 Python frame unwind** 구현 참조 | Apache-2.0 (BPF GPL) |
| Intel PT (perf intel_pt, magic-trace) | https://github.com/janestreet/magic-trace | magic-trace 1.2 **[추정]** | OCaml | 모든 분기 하드웨어 기록, 링버퍼 스냅샷 | 2–10%, 스냅샷 방식 | **"트리거 시점 직전 N ms 링버퍼 스냅샷"** = 이상 step 발생 시만 정밀 기록 | MIT |
| Windows ETW: WPR/WPA, UIforETW | github.com/google/UIforETW | 활발 | C++ | CPU sampling, context switch, ready thread, disk, GPU(DxgKrnl) | 낮음 | context switch + ReadyThread로 **누가 깨웠나** 분석 | Apache-2.0 |
| pprof | https://github.com/google/pprof | 활발 | Go | profile.proto 포맷, 분석 CLI | — | **profile.proto를 2차 출력 포맷**으로 (도구 생태계 호환) | Apache-2.0 |
| coz | https://github.com/plasma-umass/coz | 유지보수 저조 | C++ | **causal profiling**: 가상 speedup(다른 스레드 지연)으로 "이 줄을 X% 빠르게 하면 처리량 Y%" | 실험 다회 필요 | 진행 지점(progress point = step 완료)과 virtual speedup 개념을 GPU stream에 적용 | BSD-2 |
| 스케줄 분석 | `perf sched`, `schedviz`, `runqlat`, Perfetto Linux sched | — | — | run-queue 대기, 마이그레이션, CPU 친화도 | 낮음 | dataloader worker / NCCL proxy 스레드 starvation 탐지 | — |

## 3. 빠르고 저오버헤드 측정 기법

- **Sampling vs tracing**: 기본은 sampling(CPU 99–999 Hz, GPU PC sampling, PM sampling)과 "싸게 잡을 수 있는 이벤트 trace"(CUPTI activity의 kernel/memcpy, NVTX range)의 결합. API 단위 전체 callback trace는 짧은 창에서만 켬.
- **상시 <1% 오버헤드**: Parca/OTel eBPF profiler(19 Hz, 커널 내 집계), dynolog(DCGM 1 s 주기). 집계는 커널/드라이버 안에서 하고 사용자공간에는 요약만 보내는 것이 핵심.
- **Causal profiling (coz)**: GPU 학습에 맞게 적용하면 "kernel K를 virtual로 x% 단축 → step time 변화"를 Chakra 그래프 위에서 **시뮬레이션**으로 계산하는 편이 실험보다 싸다.
- **Steady-state 감지**: Kineto `schedule(wait,warmup,active)`의 고정 창 대신 step 시간 시계열에 대해 ① 처음 몇 step 버리기 ② 이동창 변동계수(CV) < 임계값(예 2%) ③ 변화점 검출(PELT/CUSUM) ④ 컴파일·autotune·allocator 성장 이벤트가 멈춘 뒤 시작. 종료 조건은 "평균의 95% CI 반폭 < 1%" 또는 시간 예산 소진 (criterion·nanobench 방식).
- **통계적 벤치마크**: criterion.rs(bootstrap CI, outlier 분류, 회귀 판정), hyperfine(warmup, `--min-runs`, 이상치 경고), nanobench(CPU counter와 함께 ±err%, 불안정 경고). 전후 비교 시 Mann–Whitney U 또는 bootstrap 차이 CI.
- **CUDA 시간 측정 모범 사례**: `cudaEventRecord`는 stream 순서상 시간이므로 여러 stream이면 왜곡; CUPTI activity의 GPU 타임스탬프가 정확. 측정 전 L2 flush(`cudaMemsetAsync`로 큰 버퍼), clock 고정(`nvidia-smi -lgc`) 여부 기록, CUDA graph로 launch overhead 분리, 첫 실행(lazy module load, `CUDA_MODULE_LOADING=LAZY`) 제외, `cudaDeviceSynchronize` 남용 금지. Triton `do_bench`/`do_bench_cudagraph` 방식 참고.
- **Roofline**: Empirical Roofline Toolkit(ERT, LBNL)로 실측 천장, Nsight Compute/rocprof-compute **hierarchical roofline**(L1/L2/HBM 별 arithmetic intensity). FLOP은 DCGM/PM counter의 tensor pipe 활성률 또는 op shape 기반 해석적 계산(Kineto FLOPs)으로 replay 없이 근사.
- **자동 병목 분류기**: CPU는 Intel TMA(Yasin 2014; L1 Frontend/Bad Spec/Backend/Retiring, `perf stat --topdown`). GPU는 "GPU top-down"(Saiz et al., 2022 "Top-Down Performance Profiling on NVIDIA's GPUs")·NCU SOL+warp stall 계층, AMD rocprof-compute 계층. ML 단계에서는 XProf/HTA의 "input/host/device/comm-bound" 분류.

## 4. 재사용·학습 가능한 Rust/C++ crate

| crate/라이브러리 | 링크 | 용도 | 라이선스 |
|---|---|---|---|
| `cudarc` (driver/nvrtc/cupti 일부 바인딩 포함 **[추정]**) | https://github.com/coreylowman/cudarc | CUDA driver API Rust 바인딩; CUPTI는 `bindgen`으로 직접 생성 권장 | MIT/Apache |
| `cupti` 직접 바인딩 | bindgen + `cupti.h` | Activity/PC sampling/PM sampling API | — |
| `nvml-wrapper` | https://github.com/Cldfire/nvml-wrapper | 전력, clock, throttle reason, util | MIT/Apache |
| `perf-event2` / `perf-event-open-sys` | crates.io | Linux PMU counter, sampling ring buffer | MIT/Apache |
| `aya` / `libbpf-rs` | github.com/aya-rs/aya, libbpf/libbpf-rs | Rust eBPF (uprobe, perf buffer, ringbuf) | MIT/Apache (BPF 쪽 GPL) |
| `ferrisetw` | https://github.com/n4r1b/ferrisetw | Windows ETW 실시간 소비 | MIT/Apache |
| `pprof-rs` | https://github.com/tikv/pprof-rs | in-process SIGPROF sampler, pprof/flamegraph 출력 | Apache-2.0 |
| samply 내부 (`fxprof-processed-profile`, `framehop`, `wholesym`, `linux-perf-data`) | https://github.com/mstange/samply | **framehop = 빠른 .eh_frame/CFI unwinder**, wholesym = 심볼 조회 | MIT/Apache |
| py-spy 내부 (`remoteprocess`, `python_bindings` 버전별 구조체) | https://github.com/benfred/py-spy | 다른 프로세스의 Python 스택 읽기 | MIT |
| `blazesym` | https://github.com/libbpf/blazesym | ELF/DWARF/Gsym 주소 symbolization, 일괄 처리, C API | BSD-3 |
| `gimli` / `addr2line` / `object` | github.com/gimli-rs | DWARF 파싱, 주소→라인 | MIT/Apache |
| `perfetto` protobuf writer | `perfetto_protos`(prost 생성) 또는 Perfetto C SDK(`perfetto/public`) | Perfetto trace 직접 쓰기, interned string으로 크기 절감 | Apache-2.0 |
| `tracing` + `tracing-perfetto`/`tracing-tracy` | crates.io | 우리 Rust 코드 자체 계측 | MIT |
| `criterion` / `divan` | crates.io | 통계 판정 로직 차용 | MIT/Apache |

---

## 5. fta-prof에 도입할 아이디어 Top 15 (우선순위순)

1. **No-replay GPU 경로 = CUPTI Activity + PC sampling(continuous) + PM sampling + DCGM profiling field.** NCU의 kernel replay(10~1000배 느림)를 기본에서 빼고 단일 실행으로 SOL 근사·warp stall·Tensor 사용률을 얻는다. "몇 초 측정"이라는 목표의 핵심이자 Nsight 대비 차별점.
2. **Steady-state 자동 시작/정지.** step 경계(NVTX/`optimizer.step` 훅/주기 검출)를 찾고, CV·CI 기반으로 수렴하면 자동 종료(criterion/Kineto schedule 결합). 예산(초) 우선.
3. **HTA식 시간 분해 findings**: compute / comm / memcpy / GPU idle(host-wait, launch-bound, sync) 비율, comm-comp overlap %. ML 학습 병목의 80%를 바로 설명한다. MIT라 로직 차용 가능.
4. **XProf식 상위 판정 + 근거 + 권고**를 JSON으로 출력(`bound: input|host|launch|device-compute|device-memory|comm`, `evidence: [...]`, `confidence`, `suggested_fix`). agent 친화 출력의 핵심.
5. **Python + native + CUDA launch 통합 콜스택**: py-spy(remoteprocess) 방식으로 외부에서 Python frame을 읽고, CUPTI correlation ID로 kernel에 귀속시킨다(Nsight 2025.6 Python backtrace 대응).
6. **Perfetto protobuf 출력 + trace_processor SQL** 제공: 사람은 UI로, agent는 SQL로 같은 데이터를 본다. pprof는 보조 출력.
7. **Hierarchical roofline 자동 배치**: kernel별 AI와 달성 FLOP/BW를 ERT 실측 천장(장치별 캐시)에 대조해 "천장까지 거리"로 우선순위를 매긴다.
8. **Launch-bound / CUDA graph 진단**: kernel 수, 평균 kernel 시간 < launch 간격, CPU dispatch 시간을 비교해 CUDA graph/`torch.compile(mode="reduce-overhead")` 권고. graph node 단위 trace 지원.
9. **eBPF uprobe 기반 무수정 attach**(Linux): libcudart/libcuda/libnccl uprobe(GPUprobe·Ingero·Parca 방식)로 실행 중 프로세스에 붙였다 떼기. bpftime 사용자공간 uprobe로 비용 절감 검토.
10. **CPU 측 off-CPU·스케줄 분석**: dataloader worker, pin_memory 스레드, NCCL proxy의 run-queue 지연과 blocking 원인(offcputime/runqlat, Windows는 ETW ReadyThread via ferrisetw).
11. **Clock/전력/thermal throttle 및 환경 지문 자동 기록**(NVML throttle reasons, 드라이버/CUDA/torch 버전, clock 고정 여부). 측정 재현성과 "느린 이유가 하드웨어 상태"인 경우를 잡는다.
12. **What-if 시뮬레이션(causal profiling의 GPU판)**: Chakra식 의존성 그래프를 만들고 "kernel/comm X를 k배 빠르게 하면 step time 변화"를 계산해 개선 기대치 순으로 findings를 정렬한다.
13. **이상 step 링버퍼 스냅샷**(magic-trace 방식): 저비용 상시 sampling을 돌리다가 step 시간이 이상치이면 직전 N ms의 상세 trace만 보존 → spike·straggler 원인을 잡는다.
14. **전후 비교(diff) 모드 + 통계 판정**: HTA trace diff + bootstrap CI로 "개선/회귀/유의하지 않음"을 판정한다. fast-anything 루프의 verify/bench와 바로 연결된다.
15. **규칙 엔진을 데이터로 정의**(NCU section/rule, nsys analyze 방식): 임계값·근거 metric·권고 문구를 TOML/YAML로 두어 agent나 사용자가 규칙을 추가할 수 있게 한다. 구현은 blazesym+framehop(심볼/언와인드), aya/libbpf-rs, perf-event2, nvml-wrapper로 조립하고, GPL 코드(Austin, perf, BPF 프로그램)는 별도 프로세스나 아이디어 수준으로만 쓴다.

---

## 출처 (이번 조사에서 확인한 것)
- [Nsight Systems Release Notes](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html) / [2026.1](https://docs.nvidia.com/nsight-systems/2026.1/ReleaseNotes/index.html) / [2025.6.1 공지](https://forums.developer.nvidia.com/t/nsight-systems-2025-6-1-desktop-server-x86-64-arm-sbsa-release-announcement/352230) / [2025.2.1 공지](https://forums.developer.nvidia.com/t/nsight-systems-2025-2-1-desktop-server-x86-64-arm-sbsa-release-announcement/327618)
- [Nsight Compute 2025.4](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/updates-2025-4.html) / [2025.4.1](https://developer.nvidia.com/nsight-compute-2025_4-new-features) / [2026.4.0](https://developer.nvidia.com/nsight-compute-2026_4-new-features)
- [Polar Signals: Continuous NVIDIA CUDA Profiling In Production (2025-10)](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- [GPUprobe 블로그](https://dev.to/ethgraham/snooping-on-your-gpu-using-ebpf-to-build-zero-instrumentation-cuda-monitoring-2hh1), [eBPF CUDA tracing 튜토리얼](https://dev.to/yunwei37/ebpf-tutorial-tracing-cuda-gpu-operations-45eb), [Ingero CUDA Graphs](https://dev.to/ingero/cuda-graphs-the-8-year-overnight-success-and-the-observability-gap-3hn6), [FOSDEM 2025 Auto-instrumentation for GPU using eBPF](https://fosdem.org/schedule/event/fosdem-2025-5162-auto-instrumentation-for-gpu-performance-using-ebpf), [bpftime](https://github.com/eunomia-bpf/bpftime)
- 그 밖의 항목은 **[추정]** 표시대로 학습 지식에 기반하므로, 버전·라이선스는 도입 전에 저장소에서 다시 확인할 것.
