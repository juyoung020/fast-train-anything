// GPU fixture for the graph / op / region / memory / comm / zone features of fta-prof.
//   prof_features <steps> <mode> [ops] [comm] [regions] [oom] [zones] [allocstep] [extra=<us>]
// mode: eager (many tiny launches per step), graph (captured once, replayed), recapture (captured
// and instantiated every step). Options:
//   ops      mark ops with fta_op_begin/end (resolved from the loaded fta_gpu_trace injection)
//   comm     run an "ncclDevKernel_AllReduce" stand-in on a second stream, half overlapped
//   regions  time two regions inside `work` with fta_region.cuh (FTA_REGION_OUT)
//   oom      request 1 TiB at the end (allocation fails -> OOM snapshot)
//   zones    host zones through fta_instr's C ABI (library from FTA_INSTR_LIB)
//   allocstep cudaMalloc/cudaFree inside every step
//   extra=N  N us of host busy-work per step (straggler rank)
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <windows.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define FTA_REGIONS
#include "../../../fta-instr/include/fta_region.cuh"
#include "../../../fta-instr/include/fta_ops.h"
#include "../../../fta-instr/include/fta_zone.h"

__global__ void work(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.f;
    FTA_REGION_SCOPE(4);
    FTA_REGION_BEGIN(a);
    for (int k = 0; k < 400; k++) v = v * 0.999f + 0.001f;
    FTA_REGION_END_AFTER(a, 0, v);
    FTA_REGION_BEGIN(b);
    for (int k = 0; k < 1200; k++) v = v * 0.999f + 0.002f;
    FTA_REGION_END_AFTER(b, 1, v);
    FTA_REGION_COMMIT();
    if (i < n) x[i] = v;
}
__global__ void tiny(float* x) { if (threadIdx.x == 0) x[0] += 1.0f; }
__global__ void ncclDevKernel_AllReduce_Sum_f32_RING_LL(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; float v = i < n ? x[i] : 0.f;
    for (int k = 0; k < 1500; k++) v = v * 0.9999f + 0.0001f;
    if (i < n) x[i] = v;
}

static fta_op_begin_fn op_begin; static fta_op_end_fn op_end;
typedef void (*zb_fn)(const fta_zone_loc*); typedef void (*ze_fn)(); typedef void (*zf_fn)();
static zb_fn zb; static ze_fn ze; static zf_fn zf;
static const fta_zone_loc z_step = {"host_step", __FILE__, __LINE__}, z_prep = {"prepare_batch", __FILE__, __LINE__};

static std::vector<unsigned char> payload(const char* func, int line, long long rows) {
    std::vector<unsigned char> p; auto u16 = [&](unsigned v) { p.push_back(v & 255); p.push_back(v >> 8); };
    auto str16 = [&](const char* s) { u16((unsigned)strlen(s)); p.insert(p.end(), s, s + strlen(s)); };
    u16(2);
    str16("train.py"); str16("main"); unsigned l0 = 10; p.insert(p.end(), (unsigned char*)&l0, (unsigned char*)&l0 + 4);
    str16("model.py"); str16(func); unsigned l1 = line; p.insert(p.end(), (unsigned char*)&l1, (unsigned char*)&l1 + 4);
    u16(1); p.push_back(7); p.insert(p.end(), "float32", "float32" + 7); p.push_back(2);
    long long d[2] = {rows, 1024}; p.insert(p.end(), (unsigned char*)d, (unsigned char*)d + 16);
    return p;
}

int main(int argc, char** argv) {
    int steps = argc > 1 ? atoi(argv[1]) : 100;
    const char* mode = argc > 2 ? argv[2] : "eager";
    bool ops = false, comm = false, regions = false, oom = false, zones = false, allocstep = false; int extra_us = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "ops")) ops = true; else if (!strcmp(argv[i], "comm")) comm = true; else if (!strcmp(argv[i], "regions")) regions = true;
        else if (!strcmp(argv[i], "oom")) oom = true; else if (!strcmp(argv[i], "zones")) zones = true; else if (!strcmp(argv[i], "allocstep")) allocstep = true;
        else if (!strncmp(argv[i], "extra=", 6)) extra_us = atoi(argv[i] + 6);
    }
    const int n = 1 << 20;
    float *d, *c;
    cudaMalloc(&d, n * sizeof(float)); cudaMalloc(&c, n * sizeof(float));
    if (ops) { HMODULE m = GetModuleHandleA("fta_gpu_trace.dll"); if (m) { op_begin = (fta_op_begin_fn)GetProcAddress(m, "fta_op_begin"); op_end = (fta_op_end_fn)GetProcAddress(m, "fta_op_end"); } printf("ops: %s\n", op_begin ? "on" : "injection not loaded"); }
    if (zones) { const char* lib = getenv("FTA_INSTR_LIB"); HMODULE m = lib ? LoadLibraryA(lib) : 0; if (m) { zb = (zb_fn)GetProcAddress(m, "fta_zone_begin"); ze = (ze_fn)GetProcAddress(m, "fta_zone_end"); zf = (zf_fn)GetProcAddress(m, "fta_zone_flush"); } printf("zones: %s\n", zb ? "on" : "off"); }
    if (regions) { fta_region_init(1 << 20, 4); fta_region_name(0, "phase_a"); fta_region_name(1, "phase_b"); }
    cudaStream_t s, s2; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
    cudaEvent_t ev; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    auto body = [&](cudaStream_t st) {
        work<<<(n + 255) / 256, 256, 0, st>>>(d, n);
        for (int t = 0; t < 30; t++) tiny<<<1, 32, 0, st>>>(d);
    };
    cudaGraphExec_t exec = 0;
    auto capture = [&]() {
        cudaGraph_t g; cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); body(s); cudaStreamEndCapture(s, &g);
        if (exec) cudaGraphExecDestroy(exec);
        cudaGraphInstantiate(&exec, g, 0); cudaGraphDestroy(g);
    };
    if (!strcmp(mode, "graph")) capture();
    for (int i = 0; i < steps; i++) {
        nvtxRangePushA("train_step");
        if (zb) zb(&z_step);
        if (extra_us > 0) { if (zb) zb(&z_prep); auto t = std::chrono::steady_clock::now(); while (std::chrono::steady_clock::now() - t < std::chrono::microseconds(extra_us)) {} if (ze) ze(); }
        if (allocstep) { float* tmp; cudaMalloc(&tmp, 1 << 22); cudaFree(tmp); }
        uint64_t op = 0;
        if (op_begin) { auto p = payload("forward", 42, 4096); op = op_begin("aten::linear", p.data(), (uint32_t)p.size()); }
        if (!strcmp(mode, "graph")) cudaGraphLaunch(exec, s);
        else if (!strcmp(mode, "recapture")) { capture(); cudaGraphLaunch(exec, s); }
        else body(s);
        if (op_end) op_end(op);
        if (comm) {
            uint64_t op2 = 0;
            if (op_begin) { auto p = payload("allreduce_grads", 77, 1024); op2 = op_begin("c10d::allreduce_", p.data(), (uint32_t)p.size()); }
            // starts with the step's compute and runs past it: about half overlapped
            ncclDevKernel_AllReduce_Sum_f32_RING_LL<<<(n + 255) / 256, 256, 0, s2>>>(c, n);
            if (op_end) op_end(op2);
        }
        cudaStreamSynchronize(s); cudaStreamSynchronize(s2);
        if (regions && (i % 10 == 9)) fta_region_flush(s, i % 50 == 49);
        if (ze) ze();
        nvtxRangePop();
    }
    if (regions) fta_region_flush(s, 1);
    if (zf) zf();
    if (oom) { void* big = 0; cudaError_t e = cudaMalloc(&big, (size_t)1 << 40); printf("oom request: %s\n", cudaGetErrorString(e)); cudaGetLastError(); }
    cudaDeviceSynchronize();
    printf("done %d steps mode %s\n", steps, mode);
    return 0;
}
