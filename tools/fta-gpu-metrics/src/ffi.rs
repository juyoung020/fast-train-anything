//! Local CUPTI / CUDA-driver FFI (stopgap until `cupti-sys` exposes the profiler APIs; see NEEDS.md).
//!
//! Everything is loaded at runtime with `libloading`, so the crate builds on machines without CUDA.
//! Every CUPTI profiler entry point takes a single `*mut Params` whose first field is `structSize`;
//! we type them all as `unsafe extern "C" fn(*mut c_void) -> u32` and wrap calls in [`Cupti::call`].
#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void, CStr};
use std::mem::{offset_of, size_of_val, zeroed};
use std::path::PathBuf;
use std::sync::OnceLock;

pub type CUcontext = *mut c_void;
pub type CUptiResult = u32;
pub const CUPTI_SUCCESS: CUptiResult = 0;

pub type ParamFn = unsafe extern "C" fn(*mut c_void) -> CUptiResult;

/// Build `new()` that zeroes the struct and sets `struct_size` = offsetof(last)+sizeof(last),
/// exactly like CUPTI's `*_STRUCT_SIZE` macros.
macro_rules! params {
    ($t:ident, $last:ident) => {
        impl $t {
            #[inline]
            pub fn new() -> Self {
                // SAFETY: plain-old-data FFI struct; all-zero is a valid (null) state.
                let mut s: Self = unsafe { zeroed() };
                s.struct_size = offset_of!($t, $last) + size_of_val(&s.$last);
                s
            }
        }
    };
}

// ---------------- profiler target / host ----------------
pub const CUPTI_PROFILER_TYPE_RANGE_PROFILER: u32 = 0;
pub const CUPTI_PROFILER_TYPE_PM_SAMPLING: u32 = 1;
pub const CUPTI_METRIC_TYPE_COUNTER: u32 = 0;
pub const CUPTI_METRIC_TYPE_RATIO: u32 = 1;
pub const CUPTI_METRIC_TYPE_THROUGHPUT: u32 = 2;

pub const CUPTI_AUTO_RANGE: u32 = 1;
pub const CUPTI_USER_RANGE: u32 = 2;
pub const CUPTI_APPLICATION_REPLAY: u32 = 1;
pub const CUPTI_KERNEL_REPLAY: u32 = 2;
pub const CUPTI_USER_REPLAY: u32 = 3;

#[repr(C)] pub struct Profiler_Initialize_Params { pub struct_size: usize, pub pPriv: *mut c_void }
params!(Profiler_Initialize_Params, pPriv);
#[repr(C)] pub struct Profiler_DeInitialize_Params { pub struct_size: usize, pub pPriv: *mut c_void }
params!(Profiler_DeInitialize_Params, pPriv);

#[repr(C)] pub struct Device_GetChipName_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub deviceIndex: usize, pub pChipName: *const c_char }
params!(Device_GetChipName_Params, pChipName);

#[repr(C)] pub struct Profiler_GetCounterAvailability_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext,
    pub counterAvailabilityImageSize: usize, pub pCounterAvailabilityImage: *mut u8, pub bAllowDeviceLevelCounters: u8,
}
params!(Profiler_GetCounterAvailability_Params, bAllowDeviceLevelCounters);

#[repr(C)] pub struct Profiler_DeviceSupported_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub cuDevice: i32,
    pub isSupported: u32, pub architecture: u32, pub sli: u32, pub vGpu: u32, pub confidentialCompute: u32,
    pub cmp: u32, pub wsl: u32, pub api: u32, pub sku: u32,
}
params!(Profiler_DeviceSupported_Params, sku);

#[repr(C)] pub struct Host_Initialize_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub profilerType: u32, pub pChipName: *const c_char,
    pub pCounterAvailabilityImage: *const u8, pub pHostObject: *mut c_void, pub pSinglePassMetricSetName: *const c_char,
}
params!(Host_Initialize_Params, pSinglePassMetricSetName);
#[repr(C)] pub struct Host_Deinitialize_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pHostObject: *mut c_void }
params!(Host_Deinitialize_Params, pHostObject);
#[repr(C)] pub struct Host_GetSupportedChips_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub numChips: usize, pub ppChipNames: *const *const c_char }
params!(Host_GetSupportedChips_Params, ppChipNames);
#[repr(C)] pub struct Host_GetBaseMetrics_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pHostObject: *mut c_void, pub metricType: u32,
    pub ppMetricNames: *mut *const c_char, pub numMetrics: usize,
}
params!(Host_GetBaseMetrics_Params, numMetrics);
#[repr(C)] pub struct Host_GetSubMetrics_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pHostObject: *mut c_void, pub metricType: u32,
    pub pMetricName: *const c_char, pub numOfSubmetrics: usize, pub ppSubMetrics: *mut *const c_char,
}
params!(Host_GetSubMetrics_Params, ppSubMetrics);
#[repr(C)] pub struct Host_GetMetricProperties_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pHostObject: *mut c_void, pub pMetricName: *const c_char,
    pub pDescription: *const c_char, pub pHwUnit: *const c_char, pub pDimUnit: *const c_char,
    pub metricType: u32, pub metricCollectionScope: u32,
}
params!(Host_GetMetricProperties_Params, metricCollectionScope);
#[repr(C)] pub struct Host_EvaluateToGpuValues_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pHostObject: *mut c_void,
    pub pCounterDataImage: *const u8, pub counterDataImageSize: usize, pub rangeIndex: usize,
    pub ppMetricNames: *const *const c_char, pub numMetrics: usize, pub pMetricValues: *mut f64,
}
params!(Host_EvaluateToGpuValues_Params, pMetricValues);
#[repr(C)] pub struct Host_ConfigAddMetrics_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pHostObject: *mut c_void, pub ppMetricNames: *const *const c_char, pub numMetrics: usize,
}
params!(Host_ConfigAddMetrics_Params, numMetrics);
#[repr(C)] pub struct Host_GetConfigImageSize_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pHostObject: *mut c_void, pub configImageSize: usize }
params!(Host_GetConfigImageSize_Params, configImageSize);
#[repr(C)] pub struct Host_GetConfigImage_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pHostObject: *mut c_void, pub configImageSize: usize, pub pConfigImage: *mut u8 }
params!(Host_GetConfigImage_Params, pConfigImage);
#[repr(C)] pub struct Host_GetNumOfPasses_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub configImageSize: usize, pub pConfigImage: *mut u8, pub numOfPasses: usize }
params!(Host_GetNumOfPasses_Params, numOfPasses);
#[repr(C)] pub struct Host_GetRangeName_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pCounterDataImage: *const u8, pub counterDataImageSize: usize,
    pub rangeIndex: usize, pub delimiter: *const c_char, pub pRangeName: *const c_char,
}
params!(Host_GetRangeName_Params, pRangeName);

// ---------------- range profiler ----------------
#[repr(C)] pub struct RP_Enable_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub pRangeProfilerObject: *mut c_void, pub cacheControlMode: u32 }
params!(RP_Enable_Params, cacheControlMode);
#[repr(C)] pub struct RP_Obj_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pRangeProfilerObject: *mut c_void }
params!(RP_Obj_Params, pRangeProfilerObject);
#[repr(C)] pub struct RP_SetConfig_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pRangeProfilerObject: *mut c_void,
    pub configSize: usize, pub pConfig: *const u8, pub counterDataImageSize: usize, pub pCounterDataImage: *mut u8,
    pub range: u32, pub replayMode: u32, pub maxRangesPerPass: usize, pub numNestingLevels: u16, pub minNestingLevel: u16,
    pub passIndex: usize, pub targetNestingLevel: u16,
}
params!(RP_SetConfig_Params, targetNestingLevel);
#[repr(C)] pub struct RP_Stop_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pRangeProfilerObject: *mut c_void,
    pub passIndex: usize, pub targetNestingLevel: usize, pub isAllPassSubmitted: u8,
}
params!(RP_Stop_Params, isAllPassSubmitted);
#[repr(C)] pub struct RP_PushRange_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pRangeProfilerObject: *mut c_void, pub pRangeName: *const c_char }
params!(RP_PushRange_Params, pRangeName);
#[repr(C)] pub struct RP_DecodeData_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pRangeProfilerObject: *mut c_void, pub numOfRangeDropped: usize }
params!(RP_DecodeData_Params, numOfRangeDropped);
#[repr(C)] pub struct RP_GetCounterDataSize_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pRangeProfilerObject: *mut c_void,
    pub pMetricNames: *const *const c_char, pub numMetrics: usize, pub maxNumOfRanges: usize, pub maxNumRangeTreeNodes: u32, pub counterDataSize: usize,
}
params!(RP_GetCounterDataSize_Params, counterDataSize);
#[repr(C)] pub struct RP_CounterDataImageInit_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pRangeProfilerObject: *mut c_void, pub counterDataSize: usize, pub pCounterData: *mut u8 }
params!(RP_CounterDataImageInit_Params, pCounterData);
#[repr(C)] pub struct RP_GetCounterDataInfo_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pCounterDataImage: *const u8, pub counterDataImageSize: usize, pub numTotalRanges: usize }
params!(RP_GetCounterDataInfo_Params, numTotalRanges);
#[repr(C)] pub struct RP_GetRangeInfo_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pCounterDataImage: *const u8, pub counterDataImageSize: usize,
    pub rangeIndex: usize, pub rangeDelimiter: *const c_char, pub rangeName: *const c_char,
}
params!(RP_GetRangeInfo_Params, rangeName);

// ---------------- PM sampling ----------------
pub const PM_TRIGGER_GPU_SYSCLK_INTERVAL: u32 = 0;
pub const PM_TRIGGER_GPU_TIME_INTERVAL: u32 = 1;
#[repr(C)] pub struct PM_SetConfig_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pPmSamplingObject: *mut c_void, pub configSize: usize, pub pConfig: *const u8,
    pub hardwareBufferSize: usize, pub samplingInterval: u64, pub triggerMode: u32, pub hwBufferAppendMode: u32,
}
params!(PM_SetConfig_Params, hwBufferAppendMode);
#[repr(C)] pub struct PM_Enable_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub deviceIndex: usize, pub pPmSamplingObject: *mut c_void }
params!(PM_Enable_Params, pPmSamplingObject);
#[repr(C)] pub struct PM_Obj_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pPmSamplingObject: *mut c_void }
params!(PM_Obj_Params, pPmSamplingObject);
#[repr(C)] pub struct PM_DecodeData_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pPmSamplingObject: *mut c_void, pub pCounterDataImage: *mut u8,
    pub counterDataImageSize: usize, pub decodeStopReason: u32, pub overflow: u8,
}
params!(PM_DecodeData_Params, overflow);
#[repr(C)] pub struct PM_GetCounterAvailability_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub deviceIndex: usize, pub counterAvailabilityImageSize: usize, pub pCounterAvailabilityImage: *mut u8 }
params!(PM_GetCounterAvailability_Params, pCounterAvailabilityImage);
#[repr(C)] pub struct PM_GetCounterDataSize_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pPmSamplingObject: *mut c_void, pub pMetricNames: *const *const c_char,
    pub numMetrics: usize, pub maxSamples: u32, pub counterDataSize: usize,
}
params!(PM_GetCounterDataSize_Params, counterDataSize);
#[repr(C)] pub struct PM_CounterDataImageInit_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pPmSamplingObject: *mut c_void, pub counterDataSize: usize, pub pCounterData: *mut u8 }
params!(PM_CounterDataImageInit_Params, pCounterData);
#[repr(C)] pub struct PM_GetCounterDataInfo_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pCounterDataImage: *const u8, pub counterDataImageSize: usize,
    pub numTotalSamples: usize, pub numPopulatedSamples: usize, pub numCompletedSamples: usize,
}
params!(PM_GetCounterDataInfo_Params, numCompletedSamples);
#[repr(C)] pub struct PM_GetSampleInfo_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub pPmSamplingObject: *mut c_void, pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize, pub sampleIndex: usize, pub startTimestamp: u64, pub endTimestamp: u64,
}
params!(PM_GetSampleInfo_Params, endTimestamp);

// ---------------- PC sampling ----------------
// Windows: pack(1)+align(8); all fields are naturally aligned so repr(C) matches byte-for-byte.
#[repr(C)] #[derive(Clone, Copy)] pub struct PCSamplingStallReason { pub pcSamplingStallReasonIndex: u32, pub samples: u32 }
#[repr(C)] pub struct PCSamplingPCData {
    pub struct_size: usize, pub cubinCrc: u64, pub pcOffset: u64, pub functionIndex: u32, pub pad: u32,
    pub functionName: *mut c_char, pub stallReasonCount: usize, pub stallReason: *mut PCSamplingStallReason, pub correlationId: u32,
}
#[repr(C)] pub struct PCSamplingData {
    pub struct_size: usize, pub collectNumPcs: usize, pub totalSamples: u64, pub droppedSamples: u64, pub totalNumPcs: usize,
    pub remainingNumPcs: usize, pub rangeId: u64, pub pPcData: *mut PCSamplingPCData, pub nonUsrKernelsTotalSamples: u64, pub hardwareBufferFull: u8,
}
pub const PCS_ATTR_SAMPLING_PERIOD: u32 = 1;
pub const PCS_ATTR_STALL_REASON: u32 = 2;
pub const PCS_ATTR_SCRATCH_BUFFER_SIZE: u32 = 3;
pub const PCS_ATTR_HARDWARE_BUFFER_SIZE: u32 = 4;
pub const PCS_ATTR_COLLECTION_MODE: u32 = 5;
pub const PCS_ATTR_ENABLE_START_STOP_CONTROL: u32 = 6;
pub const PCS_ATTR_OUTPUT_DATA_FORMAT: u32 = 7;
pub const PCS_ATTR_SAMPLING_DATA_BUFFER: u32 = 8;
pub const PCS_COLLECTION_MODE_CONTINUOUS: u32 = 1;
pub const PCS_COLLECTION_MODE_KERNEL_SERIALIZED: u32 = 2;
pub const PCS_OUTPUT_PARSED: u32 = 1;
#[repr(C)] #[derive(Clone, Copy)] pub struct PCSamplingConfigurationInfo { pub attributeType: u32, pub attributeStatus: u32, pub data: [u64; 3] }
impl PCSamplingConfigurationInfo {
    pub fn u32v(ty: u32, v: u32) -> Self { Self { attributeType: ty, attributeStatus: 0, data: [v as u64, 0, 0] } }
    pub fn usize_v(ty: u32, v: usize) -> Self { Self { attributeType: ty, attributeStatus: 0, data: [v as u64, 0, 0] } }
    pub fn ptr(ty: u32, p: *mut c_void) -> Self { Self { attributeType: ty, attributeStatus: 0, data: [p as u64, 0, 0] } }
    pub fn stall(count: usize, idx: *mut u32) -> Self { Self { attributeType: PCS_ATTR_STALL_REASON, attributeStatus: 0, data: [count as u64, idx as u64, 0] } }
}
#[repr(C)] pub struct PCS_ConfigInfo_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub numAttributes: usize, pub pPCSamplingConfigurationInfo: *mut PCSamplingConfigurationInfo }
params!(PCS_ConfigInfo_Params, pPCSamplingConfigurationInfo);
#[repr(C)] pub struct PCS_GetData_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub pcSamplingData: *mut c_void }
params!(PCS_GetData_Params, pcSamplingData);
#[repr(C)] pub struct PCS_Ctx_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext }
params!(PCS_Ctx_Params, ctx);
#[repr(C)] pub struct PCS_GetNumStallReasons_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub numStallReasons: *mut usize }
params!(PCS_GetNumStallReasons_Params, numStallReasons);
#[repr(C)] pub struct PCS_GetStallReasons_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub numStallReasons: usize, pub stallReasonIndex: *mut u32, pub stallReasons: *mut *mut c_char,
}
params!(PCS_GetStallReasons_Params, stallReasons);
#[repr(C)] pub struct SassToSource_Params {
    pub struct_size: usize, pub cubin: *const c_void, pub functionName: *const c_char, pub cubinSize: usize,
    pub lineNumber: u32, pub pcOffset: u64, pub fileName: *mut c_char, pub dirName: *mut c_char,
}
params!(SassToSource_Params, dirName);
#[repr(C)] pub struct GetCubinCrc_Params { pub struct_size: usize, pub cubinSize: usize, pub cubin: *const c_void, pub cubinCrc: u64 }
params!(GetCubinCrc_Params, cubinCrc);
/// Max string length CUPTI writes for a stall reason name.
pub const CUPTI_STALL_REASON_STRING_SIZE: usize = 128;

// ---------------- SASS metrics ----------------
#[repr(C)] #[derive(Clone, Copy)] pub struct SassMetricDetails { pub metricId: u64, pub pMetricName: *const c_char, pub pMetricDescription: *const c_char }
#[repr(C)] pub struct Sass_GetNumOfMetrics_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pChipName: *const c_char, pub numOfMetrics: usize }
params!(Sass_GetNumOfMetrics_Params, numOfMetrics);
#[repr(C)] pub struct Sass_GetMetrics_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pChipName: *const c_char, pub numOfMetrics: usize, pub pMetricsList: *mut SassMetricDetails }
params!(Sass_GetMetrics_Params, pMetricsList);
#[repr(C)] pub struct Sass_GetProperties_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub pChipName: *const c_char, pub pMetricName: *const c_char, pub metric: SassMetricDetails }
params!(Sass_GetProperties_Params, metric);
#[repr(C)] #[derive(Clone, Copy)] pub struct SassMetricsConfig { pub metricId: u64, pub outputGranularity: u8 }
#[repr(C)] pub struct Sass_SetConfig_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub numOfMetricConfig: usize, pub pConfigs: *mut SassMetricsConfig, pub deviceIndex: u32 }
params!(Sass_SetConfig_Params, deviceIndex);
#[repr(C)] pub struct Sass_UnsetConfig_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub deviceIndex: u32 }
params!(Sass_UnsetConfig_Params, deviceIndex);
#[repr(C)] pub struct Sass_Enable_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub enableLazyPatching: u8 }
params!(Sass_Enable_Params, enableLazyPatching);
#[repr(C)] pub struct Sass_Disable_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub numOfDroppedRecords: usize }
params!(Sass_Disable_Params, numOfDroppedRecords);
#[repr(C)] pub struct Sass_GetDataProperties_Params { pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub numOfPatchedInstructionRecords: usize, pub numOfInstances: usize }
params!(Sass_GetDataProperties_Params, numOfInstances);
#[repr(C)] #[derive(Clone, Copy)] pub struct SassInstanceValue { pub metricId: u64, pub value: u64 }
#[repr(C)] pub struct SassMetricsData {
    pub struct_size: usize, pub pPriv: *mut c_void, pub cubinCrc: u32, pub functionIndex: u32, pub functionName: *const c_char,
    pub pcOffset: u32, pub pInstanceValues: *mut SassInstanceValue,
}
params!(SassMetricsData, pInstanceValues);
#[repr(C)] pub struct Sass_FlushData_Params {
    pub struct_size: usize, pub pPriv: *mut c_void, pub ctx: CUcontext, pub numOfPatchedInstructionRecords: usize,
    pub numOfInstances: usize, pub pMetricsData: *mut SassMetricsData,
}
// cupti_sass_metrics.h defines the STRUCT_SIZE up to numOfInstances (pMetricsData is not counted); CUPTI
// rejects the full size with INVALID_PARAMETER.
params!(Sass_FlushData_Params, numOfInstances);

// ---------------- callbacks ----------------
pub const CB_DOMAIN_DRIVER_API: u32 = 1;
pub const CB_DOMAIN_RUNTIME_API: u32 = 2;
pub const CB_DOMAIN_RESOURCE: u32 = 3;
pub const CB_DOMAIN_SYNCHRONIZE: u32 = 4;
pub const CBID_RESOURCE_CONTEXT_CREATED: u32 = 1;
pub const CBID_RESOURCE_CONTEXT_DESTROY_STARTING: u32 = 2;
pub const CBID_RESOURCE_MODULE_LOADED: u32 = 6;
pub const CBID_RESOURCE_MODULE_UNLOAD_STARTING: u32 = 7;
/// Driver-API kernel launch callback ids (cupti_driver_cbid.h).
pub const DRIVER_LAUNCH_CBIDS: [u32; 7] = [307, 442, 477, 478, 652, 653, 115];
pub const API_ENTER: u32 = 0;
pub const API_EXIT: u32 = 1;
#[repr(C)] pub struct CallbackData {
    pub callbackSite: u32, pub functionName: *const c_char, pub functionParams: *const c_void, pub functionReturnValue: *mut c_void,
    pub symbolName: *const c_char, pub context: CUcontext, pub contextUid: u32, pub correlationData: *mut u64, pub correlationId: u32,
}
#[repr(C)] pub struct ResourceData { pub context: CUcontext, pub stream: *mut c_void, pub resourceDescriptor: *mut c_void }
#[repr(C)] pub struct ModuleResourceData { pub moduleId: u32, pub cubinSize: usize, pub pCubin: *const c_char }
pub type CallbackFunc = unsafe extern "C" fn(userdata: *mut c_void, domain: u32, cbid: u32, cbdata: *const c_void);

// ---------------- loader ----------------
macro_rules! cupti_table {
    ($($f:ident),* $(,)?) => {
        /// Resolved CUPTI entry points; any may be `None` on older CUPTI builds.
        pub struct Cupti {
            _lib: libloading::Library,
            pub path: PathBuf,
            $(pub $f: Option<ParamFn>,)*
            pub cuptiGetResultString: Option<unsafe extern "C" fn(CUptiResult, *mut *const c_char) -> CUptiResult>,
            pub cuptiSubscribe: Option<unsafe extern "C" fn(*mut *mut c_void, CallbackFunc, *mut c_void) -> CUptiResult>,
            pub cuptiUnsubscribe: Option<unsafe extern "C" fn(*mut c_void) -> CUptiResult>,
            pub cuptiEnableCallback: Option<unsafe extern "C" fn(u32, *mut c_void, u32, u32) -> CUptiResult>,
            pub cuptiEnableDomain: Option<unsafe extern "C" fn(u32, *mut c_void, u32) -> CUptiResult>,
        }
        impl Cupti {
            fn resolve(lib: libloading::Library, path: PathBuf) -> Self {
                unsafe fn sym<T: Copy>(lib: &libloading::Library, n: &str) -> Option<T> {
                    lib.get::<T>(n.as_bytes()).ok().map(|s| *s)
                }
                unsafe {
                    Cupti {
                        $($f: sym::<ParamFn>(&lib, stringify!($f)),)*
                        cuptiGetResultString: sym(&lib, "cuptiGetResultString"),
                        cuptiSubscribe: sym(&lib, "cuptiSubscribe"),
                        cuptiUnsubscribe: sym(&lib, "cuptiUnsubscribe"),
                        cuptiEnableCallback: sym(&lib, "cuptiEnableCallback"),
                        cuptiEnableDomain: sym(&lib, "cuptiEnableDomain"),
                        path, _lib: lib,
                    }
                }
            }
        }
    };
}

cupti_table!(
    cuptiProfilerInitialize, cuptiProfilerDeInitialize, cuptiDeviceGetChipName, cuptiProfilerGetCounterAvailability,
    cuptiProfilerDeviceSupported,
    cuptiProfilerHostInitialize, cuptiProfilerHostDeinitialize, cuptiProfilerHostGetSupportedChips, cuptiProfilerHostGetBaseMetrics,
    cuptiProfilerHostGetSubMetrics, cuptiProfilerHostGetMetricProperties, cuptiProfilerHostEvaluateToGpuValues,
    cuptiProfilerHostConfigAddMetrics, cuptiProfilerHostGetConfigImageSize, cuptiProfilerHostGetConfigImage,
    cuptiProfilerHostGetNumOfPasses, cuptiProfilerHostGetRangeName,
    cuptiRangeProfilerEnable, cuptiRangeProfilerDisable, cuptiRangeProfilerStart, cuptiRangeProfilerStop,
    cuptiRangeProfilerSetConfig, cuptiRangeProfilerPushRange, cuptiRangeProfilerPopRange, cuptiRangeProfilerDecodeData,
    cuptiRangeProfilerGetCounterDataSize, cuptiRangeProfilerCounterDataImageInitialize, cuptiRangeProfilerGetCounterDataInfo,
    cuptiRangeProfilerCounterDataGetRangeInfo,
    cuptiPmSamplingSetConfig, cuptiPmSamplingEnable, cuptiPmSamplingDisable, cuptiPmSamplingStart, cuptiPmSamplingStop,
    cuptiPmSamplingDecodeData, cuptiPmSamplingGetCounterAvailability, cuptiPmSamplingGetCounterDataSize,
    cuptiPmSamplingCounterDataImageInitialize, cuptiPmSamplingGetCounterDataInfo, cuptiPmSamplingCounterDataGetSampleInfo,
    cuptiPCSamplingSetConfigurationAttribute, cuptiPCSamplingGetConfigurationAttribute, cuptiPCSamplingGetData,
    cuptiPCSamplingEnable, cuptiPCSamplingDisable, cuptiPCSamplingStart, cuptiPCSamplingStop,
    cuptiPCSamplingGetNumStallReasons, cuptiPCSamplingGetStallReasons, cuptiGetSassToSourceCorrelation, cuptiGetCubinCrc,
    cuptiSassMetricsGetNumOfMetrics, cuptiSassMetricsGetMetrics, cuptiSassMetricsGetProperties, cuptiSassMetricsSetConfig,
    cuptiSassMetricsUnsetConfig, cuptiSassMetricsEnable, cuptiSassMetricsDisable, cuptiSassMetricsGetDataProperties,
    cuptiSassMetricsFlushData,
);

#[derive(Debug, Clone)]
pub struct CuptiError { pub api: &'static str, pub code: CUptiResult, pub msg: String }
impl std::fmt::Display for CuptiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{} failed: {} ({})", self.api, self.msg, self.code) }
}
impl std::error::Error for CuptiError {}

impl Cupti {
    /// Call a single-params CUPTI entry point.
    #[inline]
    pub fn call<P>(&self, f: Option<ParamFn>, api: &'static str, p: &mut P) -> Result<(), CuptiError> {
        let f = f.ok_or_else(|| CuptiError { api, code: u32::MAX, msg: "symbol not found in CUPTI library".into() })?;
        let r = unsafe { f(p as *mut P as *mut c_void) };
        if r == CUPTI_SUCCESS { Ok(()) } else { Err(CuptiError { api, code: r, msg: self.err_str(r) }) }
    }
    pub fn err_str(&self, r: CUptiResult) -> String {
        if let Some(g) = self.cuptiGetResultString {
            let mut s: *const c_char = std::ptr::null();
            unsafe {
                if g(r, &mut s) == 0 && !s.is_null() { return CStr::from_ptr(s).to_string_lossy().into_owned(); }
            }
        }
        format!("CUPTI error {r}")
    }
}

/// `cupti.call(cupti.f, &mut p)` shorthand that records the API name.
macro_rules! ccall {
    ($c:expr, $f:ident, $p:expr) => { $c.call($c.$f, stringify!($f), $p) };
}
pub(crate) use ccall;

fn candidate_paths() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("FTA_CUPTI_PATH") { v.push(PathBuf::from(p)); }
    let mut roots: Vec<PathBuf> = Vec::new();
    for k in ["CUDA_PATH", "CUDA_HOME"] { if let Ok(p) = std::env::var(k) { roots.push(p.into()); } }
    if cfg!(unix) { roots.push("/usr/local/cuda".into()); }
    for r in roots {
        let dirs = if cfg!(windows) { vec![r.join("extras/CUPTI/lib/x64"), r.join("extras/CUPTI/lib64")] } else { vec![r.join("extras/CUPTI/lib64"), r.join("lib64"), r.join("targets/x86_64-linux/lib")] };
        for d in dirs {
            if let Ok(rd) = std::fs::read_dir(&d) {
                let mut found: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| {
                    let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if cfg!(windows) { n.starts_with("cupti64_") && n.ends_with(".dll") } else { n.starts_with("libcupti.so") }
                }).collect();
                found.sort();
                found.reverse();
                v.extend(found);
            }
        }
    }
    v.push(PathBuf::from(if cfg!(windows) { "cupti.dll" } else { "libcupti.so" }));
    v
}

fn open(path: &PathBuf) -> Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    unsafe {
        // LOAD_WITH_ALTERED_SEARCH_PATH so nvperf_host.dll / pcsamplingutil.dll next to CUPTI are found.
        libloading::os::windows::Library::load_with_flags(path, 0x0000_0008).map(Into::into)
    }
    #[cfg(not(windows))]
    unsafe { libloading::Library::new(path) }
}

static CUPTI: OnceLock<Result<Cupti, String>> = OnceLock::new();

/// Load CUPTI once per process.
pub fn cupti() -> Result<&'static Cupti, String> {
    CUPTI.get_or_init(|| {
        let mut errs = Vec::new();
        for p in candidate_paths() {
            match open(&p) {
                Ok(l) => return Ok(Cupti::resolve(l, p)),
                Err(e) => errs.push(format!("{}: {e}", p.display())),
            }
        }
        Err(format!("CUPTI not found ({})", errs.join("; ")))
    }).as_ref().map_err(Clone::clone)
}

pub(crate) fn cstr(p: *const c_char) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() } }
}

// ---------------- minimal CUDA driver (for chip/context discovery, probe and GPU fixtures) ----------------
pub type CUresult = i32;
pub type CUdeviceptr = u64;
pub struct Cuda {
    _lib: libloading::Library,
    pub cuInit: unsafe extern "C" fn(u32) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut i32, i32) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut i32, i32, i32) -> CUresult,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, i32) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxGetCurrent: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    pub cuCtxGetDevice: unsafe extern "C" fn(*mut i32) -> CUresult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> CUresult,
    pub cuModuleGetFunction: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CUresult,
    pub cuMemAlloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemsetD8: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(*mut *mut c_void, u32) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(*mut c_void, *mut c_void) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, i32, i32) -> CUresult,
    pub cuFuncGetAttribute: unsafe extern "C" fn(*mut i32, i32, *mut c_void) -> CUresult,
    pub cuOccupancyMaxActiveBlocksPerMultiprocessor: unsafe extern "C" fn(*mut i32, *mut c_void, i32, usize) -> CUresult,
    /// CUkernel -> CUfunction of the current context (runtime launches pass CUkernel handles).
    pub cuKernelGetFunction: unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> CUresult,
}
static CUDA: OnceLock<Result<Cuda, String>> = OnceLock::new();
pub fn cuda() -> Result<&'static Cuda, String> {
    CUDA.get_or_init(|| unsafe {
        let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
        let lib = libloading::Library::new(name).map_err(|e| format!("{name}: {e}"))?;
        macro_rules! s { ($n:literal) => { *lib.get($n.as_bytes()).map_err(|e| format!("{}: {e}", $n))? } }
        Ok(Cuda {
            cuInit: s!("cuInit"), cuDeviceGet: s!("cuDeviceGet"), cuDeviceGetAttribute: s!("cuDeviceGetAttribute"),
            cuDevicePrimaryCtxRetain: s!("cuDevicePrimaryCtxRetain"), cuCtxSetCurrent: s!("cuCtxSetCurrent"),
            cuCtxGetCurrent: s!("cuCtxGetCurrent"), cuCtxGetDevice: s!("cuCtxGetDevice"), cuCtxSynchronize: s!("cuCtxSynchronize"),
            cuModuleLoadData: s!("cuModuleLoadData"), cuModuleGetFunction: s!("cuModuleGetFunction"),
            cuMemAlloc: s!("cuMemAlloc_v2"), cuMemFree: s!("cuMemFree_v2"), cuMemsetD8: s!("cuMemsetD8_v2"),
            cuLaunchKernel: s!("cuLaunchKernel"), cuEventCreate: s!("cuEventCreate"), cuEventRecord: s!("cuEventRecord"),
            cuEventSynchronize: s!("cuEventSynchronize"), cuEventElapsedTime: s!("cuEventElapsedTime_v2"),
            cuDeviceGetName: s!("cuDeviceGetName"), cuFuncGetAttribute: s!("cuFuncGetAttribute"),
            cuOccupancyMaxActiveBlocksPerMultiprocessor: s!("cuOccupancyMaxActiveBlocksPerMultiprocessor"),
            cuKernelGetFunction: s!("cuKernelGetFunction"),
            _lib: lib,
        })
    }).as_ref().map_err(Clone::clone)
}
pub fn cu(r: CUresult, what: &str) -> Result<(), String> { if r == 0 { Ok(()) } else { Err(format!("{what} -> CUresult {r}")) } }
