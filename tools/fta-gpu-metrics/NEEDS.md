# fta-gpu-metrics → cupti-sys needs

`cupti-sys` was empty when this crate was written, so `src/ffi.rs` declares a local, runtime-loaded
(libloading) stopgap. Please add these to `cupti-sys` and we will switch over:

- Profiler target/host: `cuptiProfilerInitialize/DeInitialize`, `cuptiDeviceGetChipName`,
  `cuptiProfilerGetCounterAvailability`, `cuptiProfilerDeviceSupported`, all `cuptiProfilerHost*`
  (Initialize, Deinitialize, GetSupportedChips, GetBaseMetrics, GetSubMetrics, GetMetricProperties,
  ConfigAddMetrics, GetConfigImageSize, GetConfigImage, GetNumOfPasses, EvaluateToGpuValues, GetRangeName).
- Range profiler: all `cuptiRangeProfiler*` (cupti_range_profiler.h).
- PM sampling: all `cuptiPmSampling*` (cupti_pmsampling.h).
- PC sampling: `cuptiPCSampling*`, `cuptiGetSassToSourceCorrelation`, `cuptiGetCubinCrc`.
- SASS metrics: all `cuptiSassMetrics*`.
- Callbacks: `cuptiSubscribe(_v2)` with multiple-subscriber support, `cuptiEnableCallback`, `cuptiEnableDomain`
  (DeepProfiler/PcSampler hooks are driven from launch / context-created / module-loaded callbacks).
- Struct sizes must follow the `*_STRUCT_SIZE` macros (offsetof(last)+sizeof(last)), not `sizeof`.
- Free for CUPTI-allocated strings (PC sampling `functionName`, SASS `functionName`, SassToSource file/dir):
  currently `extern "C" free` from the C runtime.

## Deep mode (fta-prof `run --mode deep`) — status 2026-12-12
- Injection: `fta-gpu-metrics-inject` cdylib (`inject/`, separate crate so its `InitializeInjection` never
  collides with fta-gpu-trace's in an rlib). Env `FTA_GPU_METRICS_*`, result JSON `deep::DeepOut`
  (see `src/deep.rs`). fta-prof finds it next to its exe or via `FTA_PROF_METRICS_INJECTION`.
- Observed with CUPTI 2026.3 / driver 610.88: after `cuptiPCSamplingEnable` our subscriber receives no more
  driver-API callbacks, so PC polling/disable run on a timer thread (ctx made current there).
- Windows R610 drivers: `HKLM\...\nvlddmkm\Global\NVTweak\RmProfilingAdminOnly=0` alone does not grant
  counter access (ncu and CUPTI still ERR_NVGPUCTRPERM after reboot); NVIDIA's page says to use the NVIDIA App
  (System > Advanced > Developer > Manage GPU Performance Counters, admin) — Control Panel is deprecated from R610.
