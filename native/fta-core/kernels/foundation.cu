// A1 foundation: thin extern "C" wrappers over the CUDA runtime so the Rust side never depends on
// runtime struct layouts or versioned symbol names, plus NVTX ranges and tiny utility kernels.
#include "common.cuh"
#include <nvtx3/nvToolsExt.h>
#include <string.h>

FTA_EXPORT const char* fta_err_str(int e) { return cudaGetErrorString((cudaError_t)e); }
FTA_EXPORT int fta_device_count(int* n) { return (int)cudaGetDeviceCount(n); }
FTA_EXPORT int fta_set_device(int d) { return (int)cudaSetDevice(d); }
FTA_EXPORT int fta_device_sync() { return (int)cudaDeviceSynchronize(); }

struct FtaDeviceInfo {
    char name[256];
    int cc_major, cc_minor, sm_count, max_threads_per_sm, smem_per_block_optin, smem_per_sm, l2_bytes, regs_per_sm;
    unsigned long long total_mem;
};
FTA_EXPORT int fta_device_info(int d, FtaDeviceInfo* out) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, d);
    if (e) return (int)e;
    memset(out, 0, sizeof(*out));
    strncpy(out->name, p.name, 255);
    out->cc_major = p.major; out->cc_minor = p.minor; out->sm_count = p.multiProcessorCount;
    out->max_threads_per_sm = p.maxThreadsPerMultiProcessor; out->smem_per_block_optin = (int)p.sharedMemPerBlockOptin;
    out->smem_per_sm = (int)p.sharedMemPerMultiprocessor; out->l2_bytes = p.l2CacheSize; out->regs_per_sm = p.regsPerMultiprocessor;
    out->total_mem = p.totalGlobalMem;
    return 0;
}
FTA_EXPORT int fta_mem_info(size_t* free_b, size_t* total_b) { return (int)cudaMemGetInfo(free_b, total_b); }
FTA_EXPORT int fta_malloc(void** p, size_t n) { return (int)cudaMalloc(p, n); }
FTA_EXPORT int fta_free(void* p) { return (int)cudaFree(p); }
FTA_EXPORT int fta_host_alloc(void** p, size_t n) { return (int)cudaHostAlloc(p, n, cudaHostAllocPortable); }
FTA_EXPORT int fta_host_free(void* p) { return (int)cudaFreeHost(p); }
// kind: 0 H2H 1 H2D 2 D2H 3 D2D 4 default
FTA_EXPORT int fta_memcpy_async(void* d, const void* s, size_t n, int kind, void* st) {
    return (int)cudaMemcpyAsync(d, s, n, (cudaMemcpyKind)kind, (cudaStream_t)st);
}
FTA_EXPORT int fta_memset_async(void* d, int v, size_t n, void* st) { return (int)cudaMemsetAsync(d, v, n, (cudaStream_t)st); }
FTA_EXPORT int fta_stream_create(void** s) { return (int)cudaStreamCreateWithFlags((cudaStream_t*)s, cudaStreamNonBlocking); }
FTA_EXPORT int fta_stream_destroy(void* s) { return (int)cudaStreamDestroy((cudaStream_t)s); }
FTA_EXPORT int fta_stream_sync(void* s) { return (int)cudaStreamSynchronize((cudaStream_t)s); }
// blocking-sync events: a host wait sleeps instead of spinning (spin-wait-event-sync)
FTA_EXPORT int fta_event_create(void** e, int timing) {
    unsigned f = cudaEventBlockingSync | (timing ? 0 : cudaEventDisableTiming);
    return (int)cudaEventCreateWithFlags((cudaEvent_t*)e, f);
}
FTA_EXPORT int fta_event_destroy(void* e) { return (int)cudaEventDestroy((cudaEvent_t)e); }
FTA_EXPORT int fta_event_record(void* e, void* s) { return (int)cudaEventRecord((cudaEvent_t)e, (cudaStream_t)s); }
FTA_EXPORT int fta_stream_wait_event(void* s, void* e) { return (int)cudaStreamWaitEvent((cudaStream_t)s, (cudaEvent_t)e, 0); }
FTA_EXPORT int fta_event_sync(void* e) { return (int)cudaEventSynchronize((cudaEvent_t)e); }
FTA_EXPORT int fta_event_query(void* e) { return (int)cudaEventQuery((cudaEvent_t)e); }
FTA_EXPORT int fta_event_elapsed(float* ms, void* a, void* b) { return (int)cudaEventElapsedTime(ms, (cudaEvent_t)a, (cudaEvent_t)b); }

FTA_EXPORT int fta_capture_begin(void* s) { return (int)cudaStreamBeginCapture((cudaStream_t)s, cudaStreamCaptureModeThreadLocal); }
// ends capture, instantiates, returns exec and node count
FTA_EXPORT int fta_capture_end(void* s, void** exec, size_t* nodes) {
    cudaGraph_t g = nullptr;
    cudaError_t e = cudaStreamEndCapture((cudaStream_t)s, &g);
    if (e) return (int)e;
    e = cudaGraphGetNodes(g, nullptr, nodes);
    if (e) { cudaGraphDestroy(g); return (int)e; }
    e = cudaGraphInstantiate((cudaGraphExec_t*)exec, g, 0);
    cudaGraphDestroy(g);
    return (int)e;
}
FTA_EXPORT int fta_capture_abort(void* s) {
    cudaGraph_t g = nullptr;
    cudaError_t e = cudaStreamEndCapture((cudaStream_t)s, &g);
    if (g) cudaGraphDestroy(g);
    cudaGetLastError();
    return (int)e;
}
FTA_EXPORT int fta_stream_capturing(void* s, int* on) {
    cudaStreamCaptureStatus st;
    cudaError_t e = cudaStreamIsCapturing((cudaStream_t)s, &st);
    *on = st == cudaStreamCaptureStatusActive;
    return (int)e;
}
FTA_EXPORT int fta_graph_launch(void* exec, void* s) { return (int)cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)s); }
FTA_EXPORT int fta_graph_destroy(void* exec) { return (int)cudaGraphExecDestroy((cudaGraphExec_t)exec); }

FTA_EXPORT void fta_nvtx_push(const char* name) { nvtxRangePushA(name); }
FTA_EXPORT void fta_nvtx_pop() { nvtxRangePop(); }
FTA_EXPORT void fta_nvtx_mark(const char* name) { nvtxMarkA(name); }

// ---- utility kernels ----
__global__ void k_fill_u32(uint32_t* p, uint32_t v, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = v;
}
FTA_EXPORT int fta_fill_u32(void* p, uint32_t v, size_t n, void* s) {
    if (!n) return 0;
    int g = fta_cdiv(n, 256); if (g > 4096) g = 4096;
    k_fill_u32<<<g, 256, 0, (cudaStream_t)s>>>((uint32_t*)p, v, n);
    FTA_LAUNCH_RETURN();
}
// counts bytes != v in [p, p+n) into *bad (red-zone check)
__global__ void k_count_ne(const uint8_t* p, uint8_t v, size_t n, unsigned long long* bad) {
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += p[i] != v;
    if (c) atomicAdd(bad, c);
}
FTA_EXPORT int fta_count_ne(const void* p, uint8_t v, size_t n, unsigned long long* bad, void* s) {
    if (!n) return 0;
    int g = fta_cdiv(n, 256); if (g > 1024) g = 1024;
    k_count_ne<<<g, 256, 0, (cudaStream_t)s>>>((const uint8_t*)p, v, n, bad);
    FTA_LAUNCH_RETURN();
}
// device step counter advance (last node of a captured step)
__global__ void k_step_advance(FtaStepCtl* c) { c->step += 1; }
FTA_EXPORT int fta_step_advance(void* ctl, void* s) {
    k_step_advance<<<1, 1, 0, (cudaStream_t)s>>>((FtaStepCtl*)ctl);
    FTA_LAUNCH_RETURN();
}
