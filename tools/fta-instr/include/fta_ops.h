/* fta_ops.h — mark framework ops so fta-prof links them to their CUDA kernels.
 *
 * The functions live in the fta-prof GPU trace injection library (fta_gpu_trace.dll /
 * libfta_gpu_trace.so), which CUDA loads into the process under `fta-prof run`. Resolve them at
 * run time (GetModuleHandleA("fta_gpu_trace.dll") + GetProcAddress, or dlsym(RTLD_DEFAULT));
 * when they are absent, do nothing. From Python: ctypes.CDLL(os.environ["CUDA_INJECTION64_PATH"]).
 *
 *   uint64_t fta_op_begin(const char* name, const void* payload, uint32_t len); // 0 = not tracing
 *   void     fta_op_end(uint64_t id);
 *
 * Every CUDA API call made between begin and end is tagged (CUPTI external correlation), so the
 * op's kernels/memcpys are attributed to it. Ops nest per thread.
 *
 * payload (little endian, optional):
 *   u16 nframes; nframes x { u16 file_len; file; u16 func_len; func; u32 line }   caller stack, root..leaf
 *   u16 ntensors; ntensors x { u8 dtype_len; dtype; u8 ndim; i64 dims[ndim] }    input shapes
 */
#pragma once
#include <stdint.h>
typedef uint64_t (*fta_op_begin_fn)(const char*, const void*, uint32_t);
typedef void (*fta_op_end_fn)(uint64_t);
