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
