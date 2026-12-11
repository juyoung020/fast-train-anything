# fta-prof — 우리 자체 CPU+GPU 프로파일러 설계

작성 2026-12-12. 사용자 지시: "엔비디아가 측정하는 걸 다 측정할 수 있도록, 그 API가 주는 정보를 우리도 똑같이 알 수 있게, 거기서 더 업그레이드. `tools/` 폴더에 먼저 구현. 에이전트가 툴 콜링할 수 있게. CPU·GPU 병목 다 알 수 있게."

## 목표
- Nsight Systems(타임라인)와 Nsight Compute(커널 지표)가 주는 정보를 **공개 API(CUPTI, NVML)와 OS API(ETW / perf_event)** 로 직접 수집하는 Rust 도구. (nsys/ncu는 비공개라 포팅 불가 — 같은 하부 API를 쓴다.)
- **업그레이드**(NVIDIA 도구에 없는 것):
  1. 계약서 기반 roofline — 커널별 예상 바이트·FLOPs(우리가 설계했으므로 앎) ÷ 측정 시간 → 하드웨어 카운터 재실행 없이 % SOL.
  2. 병목 → 빠진 기법 자동 매핑 — 진단 결과를 `ontology/cards`의 기법 id로 번역.
  3. CPU+GPU 통합 임계 경로 — GPU가 놀 때 그 시간 동안 CPU가 무엇을 하고 있었는지(파이썬 프레임/락/동기화)까지 한 보고서.
  4. 두 실행 비교(diff) — 어느 커널/구간이 얼마나 변했는지.
  5. 에이전트용 출력 — 작은 JSON 요약(≤ 8 KB) + 상세 파일, MCP 도구.
- 비용: 기본 모드(추적+샘플링) 오버헤드 ≤ 5 %. 커널 재실행이 필요한 정밀 지표는 `--deep <kernel>` 으로 지정한 소수 커널만.

## 비목표
- GUI. (보고서는 JSON + Markdown + Chrome trace JSON(Perfetto로 열람) 출력.)
- NVIDIA 이외 GPU (v1).

## 구조 — `tools/` Cargo 워크스페이스

| crate | 책임 | 하부 API |
|---|---|---|
| `fta-prof-model` | 공통 데이터 모델(아래), 직렬화, Chrome trace 내보내기 | — |
| `cupti-sys` | CUPTI FFI 바인딩(bindgen 또는 손으로 쓴 최소 바인딩), 동적 로드(`cupti64_*.dll` / `libcupti.so`) | CUPTI |
| `fta-gpu-trace` | 활동 추적: 커널, memcpy/memset, 동기화, 런타임·드라이버 API 호출, NVTX 구간, CUDA Graph 노드, 오버헤드; GPU 유휴 구간과 직전 호스트 원인 | CUPTI Activity + Callback |
| `fta-gpu-metrics` | 하드웨어 지표: Range Profiler(SOL dram/l2/sm, 점유율, 섹터/요청, 뱅크 충돌, 명령 믹스), PC 샘플링(정지 사유), PM 샘플링(연속 카운터), SASS 지표 | CUPTI Profiler/PCSampling/PMSampling/SASS |
| `fta-gpu-static` | 정적 분석: cubin/fatbin에서 커널별 레지스터·스필·공유메모리·상수메모리(cuobjdump/nvdisasm 또는 ELF 직접 파싱), ptxas -v 로그 파싱 | — |
| `fta-nvml` | 장치 텔레메트리: SM/메모리 클럭, 스로틀 사유, 전력, 온도, PCIe 처리량, 사용률, 다른 프로세스 | NVML |
| `fta-cpu-prof` | CPU: 스택 샘플링(Windows ETW, Linux perf_event), 컨텍스트 스위치, 대기(락·I/O·동기화) 원인, 스레드 과다, 페이지 폴트, 가능하면 PMU 카운터(IPC, 캐시 미스); 파이썬 프레임 복원(가능한 범위) | ETW / perf_event |
| `fta-prof` (bin) | CLI + 분석기 + MCP: 실행 래핑(injection), 수집기 조합, 병목 분류, 기법 매핑, 보고서, diff | 모두 |

## 공통 데이터 모델 (`fta-prof-model`) — 병렬 작업의 계약

```rust
pub struct Session { pub meta: Meta, pub gpu: Vec<GpuEvent>, pub cpu: Vec<CpuSample>, pub kernels: Vec<KernelStat>, pub device: Vec<DeviceSample>, pub findings: Vec<Finding> }
pub struct Meta { pub cmd: Vec<String>, pub start_ns: u64, pub host: String, pub gpu_name: String, pub sm: (u32,u32), pub driver: String, pub cuda: String, pub overhead_pct: Option<f64> }
pub enum GpuEventKind { Kernel{name:String, grid:[u32;3], block:[u32;3], smem_dyn:u32, regs:u32, graph_node:Option<u64>}, Memcpy{kind:String, bytes:u64}, Memset{bytes:u64}, Sync{kind:String}, Api{name:String}, Nvtx{name:String}, Overhead{kind:String} }
pub struct GpuEvent { pub kind: GpuEventKind, pub start_ns: u64, pub end_ns: u64, pub stream: u32, pub ctx: u32, pub corr_id: u32, pub thread: Option<u64> }
pub struct CpuSample { pub ts_ns: u64, pub thread: u64, pub state: CpuState /*Running|Waiting{reason}|Ready*/, pub stack: Vec<Frame> }
pub struct Frame { pub module: String, pub func: String, pub file: Option<String>, pub line: Option<u32>, pub lang: Lang /*Native|Python|Rust*/ }
pub struct KernelStat { pub name: String, pub calls: u64, pub total_ns: u64, pub metrics: BTreeMap<String,f64> /* CUPTI metric name -> value */, pub static_info: Option<StaticInfo>, pub stall: BTreeMap<String,f64>, pub sol: Option<Sol> }
pub struct StaticInfo { pub regs: u32, pub spill_load_b: u32, pub spill_store_b: u32, pub smem_static_b: u32, pub cmem_b: u32 }
pub struct Sol { pub bytes: f64, pub flops: f64, pub achieved_bw_pct: f64, pub achieved_flops_pct: f64, pub bound: String }
pub struct DeviceSample { pub ts_ns: u64, pub sm_clock_mhz: u32, pub mem_clock_mhz: u32, pub power_w: f64, pub temp_c: u32, pub throttle: Vec<String>, pub util_gpu: u32, pub util_mem: u32, pub pcie_rx_kbs: u64, pub pcie_tx_kbs: u64 }
pub struct Finding { pub id: String /* e.g. gpu-idle, host-sync-in-loop, bank-conflict */, pub severity: f64 /* fraction of step time */, pub where_: String, pub evidence: String, pub techniques: Vec<String> /* ontology ids */ }
```
각 수집 crate는 이 모델을 채우는 함수 하나를 노출한다: `collect(cfg: &Cfg, sink: &mut Session) -> Result<()>` (수집 시작/종료 훅 포함). 모델 변경은 `fta-prof-model` 소유자만.

## 수집 방식
- **대상 실행**: `fta-prof run -- <cmd>` — CUDA 앱에 CUPTI를 주입(`CUDA_INJECTION64_PATH` 로 우리 주입 DLL/so 로드). 파이썬·네이티브 모두 수정 없이.
- **모드**: `trace`(기본: 활동 추적 + PC 샘플링 + NVML + CPU 샘플링), `deep --kernel <regex>`(Range Profiler 재실행 지표), `static <cubin|exe>`.
- 결과: `.fta-prof/<run>/session.json`, `summary.json`(≤ 8 KB), `report.md`, `trace.json`(Chrome).

## 분석기(Finding 규칙, 최소 세트)
gpu-idle(유휴 구간 + 직전 CPU 원인), host-sync-in-loop, small-kernel-launch-bound, memcpy-pageable, h2d-in-step, low-occupancy, register-spill, bank-conflict, uncoalesced(섹터/요청 > 4), dram-bound/compute-bound/latency-bound(SOL), tail-effect(웨이브 꼬리), throttle(클럭 저하), cpu-oversubscription, lock-contention, python-overhead, data-loader-stall. 각 규칙은 `ontology/cards` 기법 id 목록을 붙인다.

## 정확도 검증
- Nsight Systems 2026.3.2 / Nsight Compute 2026.3.0 이 설치되어 있다 → 같은 샘플 프로그램을 두 도구로 측정해 커널 시간 ±3 %, 주요 지표 ±5 % 이내 일치를 테스트로 고정.
- GPU 테스트는 `FTA_GPU_TESTS=1` 일 때만 실행(사용자 카트 RL 학습이 GPU 사용 중).

## 환경
Windows 11, RTX 5070 Ti(sm_120), CUDA 13.4, CUPTI `extras/CUPTI/lib/x64`, 헤더 `extras/CUPTI/include`. Linux 빌드도 지원.
