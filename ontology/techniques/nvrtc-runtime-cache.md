# NVRTC runtime compilation + disk cache (`nvrtc-runtime-cache`)

- Category: `codegen`
- Bottleneck: `developer-time`, `recompilation`, `register-pressure`
- Repositories: 6

Also known as: CUBIN compile via torch-bundled NVRTC + disk cache keyed by SHA1 of (source, options, CUDA version, SM), atomic rename / Compile user source at runtime with NVRTC and file-cache the CUBIN / Disk-cache modules by hash of kernel source and options (kernel cache), with options included in the hash / Disk-cache runtime-compiled binaries by (source, options, device, md5 of included headers) / NVRTC runtime compilation + hash-keyed disk cache including driver version / Runtime JIT (DeepJIT) compile of communication kernels + disk cache; option to reject kernels with spills/local memory

## Cases

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [warp/_src/context.py · Module.hash_kernel](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- Use in training: Do not recompile the same kernel every experiment
- Pitfalls: Generic functions hash only the template (comment) - avoids instance hash cost

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/backends/cuda/compiler.py · CUDACompiler.build](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/compiler.py), [pyfr/cache.py · ObjectCache](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/cache.py)
- Use in training: Eliminate recompile cost every time the reward expression changes via the cache, so training restarts are fast
- Pitfalls: Cache writes go to a uuid temp file then rename (atomic) - safe for concurrent writes from multiple ranks
- Pitfalls: When the cache exceeds 128MB, delete oldest by atime first

```
ckey = digest(self.version, name, src, flags)
code = self.cache.get_bytes(ckey)
if code is None:
    code = self.nvrtc.compile(name, src, flags)
    self.cache.set_with_bytes(ckey, code)
```

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- Evidence: [csrc/runtime/jit.hpp · DeepJIT](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/runtime/jit.hpp), [README.md · EP_JIT_CHECK_NO_SPILLS / EP_JIT_CHECK_NO_LOCAL_MEMORY / EP_JIT_CACHE_DIR](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)
- Use in training: Runtime-compile kernels with baked template constants (expert count, hidden size) and make zero spills a CI condition

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- Evidence: [pyopencl/cache.py · get_cache_key, get_dependencies, check_dependencies, _create_built_program_from_source_cached](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/cache.py)
- Use in training: When generating reward/dynamics kernels at runtime, include header dependencies in the key to avoid stale binaries
- Pitfalls: #include header changes make the cache stale, so md5 of dependency files is checked too (get_dependencies)

```
checksum = new_hash()
update_checksum(checksum, src)
update_checksum(checksum, options_bytes)
update_checksum(checksum, str(get_device_cache_id(device)))
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/nvrtc.py · load](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/nvrtc.py)
- Use in training: Runtime-compile kernels even on training PCs without CUDA toolkit/MSVC, and use temp file+rename so concurrent processes writing the cache do not corrupt it.
- Pitfalls: Do not use float kernel arguments (Python floats are passed as C double)
- Pitfalls: torch._compile_kernel forcibly looks for CUDA_HOME include and fails without a toolkit; call via ctypes directly

```
key = hashlib.sha1("\0".join([src, name, *opts, str(torch.version.cuda),
                              f"{props.major}{props.minor}"]).encode()).hexdigest()[:20]
tmp = f"{path}.{os.getpid()}.tmp"
...
os.replace(tmp, path)
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/cuda_exec.cpp · loadCache (MADRONA_MWGPU_KERNEL_CACHE)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- Use in training: Skip the megakernel JIT, which takes tens of seconds per experiment, with a cache
- Pitfalls: If config and source changes are not reflected in the cache key a stale CUBIN is used (the user must delete the file, inferred)

