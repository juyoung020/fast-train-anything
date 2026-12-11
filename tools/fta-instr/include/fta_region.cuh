// fta_region.cuh — time regions *inside* CUDA kernels with %globaltimer (header-only).
//
//   #include "fta_region.cuh"
//   __global__ void k(...) {
//       FTA_REGION_BEGIN(load);  ...  FTA_REGION_END(load, 0);
//       FTA_REGION_BEGIN(math);  ...  FTA_REGION_END(math, 1);
//   }
//   host: fta_region_init(); fta_region_name(0, "load"); fta_region_name(1, "math");
//         ... launches ...; fta_region_flush(stream);   // e.g. once per step
//
// Thread (0,0,0) of each sampled block records {t0, t1, region, block, smid} into a device
// buffer (one atomicAdd per record; full buffer -> counted as dropped). Block sampling:
// fta_region_init(cap, shift) records blocks whose linear id is a multiple of 2^shift.
// fta_region_flush appends the records to $FTA_REGION_OUT (set by `fta-prof run`); without it
// recording is off (capacity 0). The file also carries GPU<->host clock calibrations: a
// ping-pong through mapped host memory brackets one %globaltimer read between two host clock
// reads (QueryPerformanceCounter on Windows = the CUPTI clock, CLOCK_MONOTONIC_RAW elsewhere),
// keeping the tightest of 32 rounds: host = globaltimer + offset +- half-width.
// Single translation unit per buffer (the device symbols are static).
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#include <unistd.h>
#endif

struct fta_region_rec { unsigned long long t0, t1; unsigned int region, block, smid, warp; };

static __device__ fta_region_rec* fta_region_buf_d;
static __device__ unsigned int fta_region_cap_d;
static __device__ unsigned int fta_region_idx_d;
static __device__ unsigned int fta_region_mask_d;

__device__ __forceinline__ unsigned long long fta_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
// timer read that cannot be scheduled before `dep` is computed (end of a register-only region)
__device__ __forceinline__ unsigned long long fta_gt_after(float dep) { unsigned long long t; asm volatile("{ .reg .f32 d; mov.f32 d, %1; mov.u64 %0, %%globaltimer; }" : "=l"(t) : "f"(dep) : "memory"); return t; }
__device__ __forceinline__ unsigned int fta_smid() { unsigned int r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

__device__ __forceinline__ void fta_region_record_t(unsigned int id, unsigned long long t0, unsigned long long t1) {
    if (threadIdx.x | threadIdx.y | threadIdx.z) return;
    unsigned int b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    if (b & fta_region_mask_d) return;
    unsigned int i = atomicAdd(&fta_region_idx_d, 1u);
    if (i >= fta_region_cap_d) return;
    fta_region_rec r; r.t0 = t0; r.t1 = t1; r.region = id; r.block = b; r.smid = fta_smid(); r.warp = 0;
    fta_region_buf_d[i] = r;
}
__device__ __forceinline__ void fta_region_record(unsigned int id, unsigned long long t0) { fta_region_record_t(id, t0, fta_gt()); }
#define FTA_REGION_BEGIN(var) unsigned long long var##_fta_t0 = fta_gt()
#define FTA_REGION_END(var, id) fta_region_record((id), var##_fta_t0)
// End a region whose work is register-only: `value` (float) is its result, so the end time is read after it is computed.
#define FTA_REGION_END_AFTER(var, id, value) fta_region_record_t((id), var##_fta_t0, fta_gt_after(value))

__global__ void fta_region_cal_kernel(volatile unsigned int* flag, volatile unsigned long long* out, int n) {
    for (int i = 0; i < n; i++) {
        while (flag[0] != (unsigned int)(i + 1)) {}
        out[i] = fta_gt();
        __threadfence_system();
    }
}

struct fta_region_state { FILE* f; fta_region_rec* d; unsigned int cap; unsigned int shift; int ready; };
static fta_region_state& fta_rs() { static fta_region_state s = {0, 0, 0, 0, 0}; return s; }

static unsigned long long fta_host_ns() {
#ifdef _WIN32
    LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f);
    unsigned long long s = (unsigned long long)c.QuadPart / f.QuadPart, r = (unsigned long long)c.QuadPart % f.QuadPart;
    return s * 1000000000ull + r * 1000000000ull / f.QuadPart;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return (unsigned long long)t.tv_sec * 1000000000ull + t.tv_nsec;
#endif
}
static void fta_region_frame(unsigned int tag, const void* p, unsigned int len) {
    FILE* f = fta_rs().f; if (!f) return;
    fwrite(&tag, 4, 1, f); fwrite(&len, 4, 1, f); if (len) fwrite(p, 1, len, f);
}

// Measure host = globaltimer + offset; writes a CAL frame. Returns the half-width (ns) or -1.
static double fta_region_calibrate(int rounds = 32) {
    unsigned int* hflag = 0; unsigned long long* hout = 0;
    if (cudaHostAlloc((void**)&hflag, 64, cudaHostAllocMapped) != cudaSuccess) return -1;
    if (cudaHostAlloc((void**)&hout, rounds * 8, cudaHostAllocMapped) != cudaSuccess) { cudaFreeHost(hflag); return -1; }
    memset(hflag, 0, 64); memset(hout, 0, rounds * 8);
    unsigned int* dflag; unsigned long long* dout;
    cudaHostGetDevicePointer((void**)&dflag, hflag, 0); cudaHostGetDevicePointer((void**)&dout, hout, 0);
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    fta_region_cal_kernel<<<1, 1, 0, s>>>(dflag, dout, rounds);
    volatile unsigned int* vf = hflag; volatile unsigned long long* vo = hout;
    double best_w = 1e18, best_off = 0; unsigned long long best_h = 0;
    for (int i = 0; i < rounds; i++) {
        unsigned long long h0 = fta_host_ns();
        vf[0] = (unsigned int)(i + 1);
        unsigned long long g = 0, h1 = 0;
        for (;;) { g = vo[i]; h1 = fta_host_ns(); if (g || h1 - h0 > 200000000ull) break; }
        if (!g) break;  // kernel did not start (e.g. device busy): give up
        double w = (double)(h1 - h0) / 2.0;
        if (w < best_w) { best_w = w; best_off = ((double)h0 + (double)h1) / 2.0 - (double)g; best_h = (h0 + h1) / 2; }
    }
    vf[0] = 0xffffffffu;
    cudaStreamSynchronize(s); cudaStreamDestroy(s);
    cudaFreeHost(hflag); cudaFreeHost(hout);
    if (best_w >= 1e17) return -1;
    unsigned char p[24]; long long off = (long long)best_off; unsigned long long w = (unsigned long long)best_w;
    memcpy(p, &best_h, 8); memcpy(p + 8, &off, 8); memcpy(p + 16, &w, 8);
    fta_region_frame(2, p, 24);
    return best_w;
}

// capacity: records kept between flushes; shift: record blocks with id % 2^shift == 0.
static int fta_region_init(unsigned int capacity = 1u << 20, unsigned int shift = 0) {
    fta_region_state& st = fta_rs();
    if (st.ready) return 0;
    const char* path = getenv("FTA_REGION_OUT");
    unsigned int cap = 0;
    if (path && *path) {
        st.f = fopen(path, "wb");
        if (st.f) {
            unsigned char h[16]; memcpy(h, "FTARG001", 8);
#ifdef _WIN32
            unsigned int pid = GetCurrentProcessId();
#else
            unsigned int pid = (unsigned int)getpid();
#endif
            unsigned int rs = 32; memcpy(h + 8, &pid, 4); memcpy(h + 12, &rs, 4);
            fta_region_frame(0, h, 16);
            cap = capacity;
        }
    }
    st.cap = cap; st.shift = shift;
    if (cap && cudaMalloc((void**)&st.d, (size_t)cap * sizeof(fta_region_rec)) != cudaSuccess) { st.d = 0; cap = st.cap = 0; }
    unsigned int zero = 0, mask = (1u << shift) - 1u;
    cudaMemcpyToSymbol(fta_region_buf_d, &st.d, sizeof(st.d));
    cudaMemcpyToSymbol(fta_region_cap_d, &cap, 4);
    cudaMemcpyToSymbol(fta_region_idx_d, &zero, 4);
    cudaMemcpyToSymbol(fta_region_mask_d, &mask, 4);
    st.ready = 1;
    if (st.f) { fta_region_calibrate(); fflush(st.f); }
    return 0;
}

static void fta_region_name(unsigned int id, const char* name) {
    if (!fta_rs().f) return;
    unsigned int n = (unsigned int)strlen(name);
    unsigned char buf[260]; if (n > 255) n = 255;
    memcpy(buf, &id, 4); memcpy(buf + 4, name, n);
    fta_region_frame(1, buf, 4 + n);
}

// Copy recorded regions to the file and reset the device buffer (synchronizes `stream`).
static void fta_region_flush(cudaStream_t stream = 0, int calibrate = 0) {
    fta_region_state& st = fta_rs();
    if (!st.f || !st.cap) return;
    unsigned int n = 0, zero = 0;
    cudaStreamSynchronize(stream);
    cudaMemcpyFromSymbol(&n, fta_region_idx_d, 4);
    unsigned int k = n < st.cap ? n : st.cap;
    if (k) {
        fta_region_rec* h = (fta_region_rec*)malloc((size_t)k * sizeof(fta_region_rec));
        cudaMemcpy(h, st.d, (size_t)k * sizeof(fta_region_rec), cudaMemcpyDeviceToHost);
        fta_region_frame(3, h, k * (unsigned int)sizeof(fta_region_rec));
        free(h);
    }
    unsigned char info[16]; unsigned long long dropped = n - k;
    memcpy(info, &dropped, 8); memcpy(info + 8, &st.cap, 4); memcpy(info + 12, &st.shift, 4);
    fta_region_frame(4, info, 16);
    cudaMemcpyToSymbol(fta_region_idx_d, &zero, 4);
    if (calibrate) fta_region_calibrate(8);
    fflush(st.f);
}
