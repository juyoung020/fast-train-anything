# 통신 커널을 런타임 JIT(DeepJIT) 컴파일 + 디스크 캐시, 스필·로컬메모리 있는 커널 거부 옵션 (`nvrtc-runtime-cache`)

- 분류: `codegen`
- 병목: `developer-time`, `recompilation`, `register-pressure`
- 사용 저장소: 6개

다른 이름: NVRTC 런타임 컴파일 + 드라이버 버전 포함 해시 디스크 캐시 / torch 동봉 NVRTC 로 CUBIN 컴파일 + (소스·옵션·CUDA 버전·SM) SHA1 키 디스크 캐시, 원자적 rename / 런타임 컴파일 바이너리를 (소스, 옵션, 장치, 포함 헤더 md5)로 디스크 캐시 / 사용자 소스를 NVRTC로 런타임 컴파일, CUBIN을 파일 캐시 / 커널 소스·옵션 해시로 모듈을 디스크 캐시(커널 캐시), 옵션도 해시에 포함 / 통신 커널을 런타임 JIT(DeepJIT) 컴파일 + 디스크 캐시, 스필·로컬메모리 있는 커널 거부 옵션

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/_src/context.py · Module.hash_kernel](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- 학습에 쓰는 법: 같은 커널을 실험마다 다시 컴파일하지 않음
- 함정: 제네릭 함수는 템플릿만 해시(주석) — 인스턴스 해시 비용 회피

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/backends/cuda/compiler.py · CUDACompiler.build](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/compiler.py), [pyfr/cache.py · ObjectCache](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/cache.py)
- 학습에 쓰는 법: 보상 식을 바꿀 때마다 재컴파일 비용을 캐시로 없애 학습 재시작을 빠르게
- 함정: 캐시 쓰기는 uuid 임시 파일 후 rename(원자적) — 다중 랭크 동시 쓰기 안전
- 함정: 캐시 128MB 초과 시 atime 오래된 순 삭제

```
ckey = digest(self.version, name, src, flags)
code = self.cache.get_bytes(ckey)
if code is None:
    code = self.nvrtc.compile(name, src, flags)
    self.cache.set_with_bytes(ckey, code)
```

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [csrc/runtime/jit.hpp · DeepJIT](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/runtime/jit.hpp), [README.md · EP_JIT_CHECK_NO_SPILLS / EP_JIT_CHECK_NO_LOCAL_MEMORY / EP_JIT_CACHE_DIR](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)
- 학습에 쓰는 법: 템플릿 상수(전문가 수·hidden 크기)를 박은 커널을 런타임 컴파일하고 스필 0 을 CI 조건으로 둔다

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- 근거: [pyopencl/cache.py · get_cache_key, get_dependencies, check_dependencies, _create_built_program_from_source_cached](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/cache.py)
- 학습에 쓰는 법: 보상·동역학 커널을 런타임 생성할 때 헤더 의존까지 키에 넣어 낡은 바이너리 방지
- 함정: #include 헤더가 바뀌면 캐시가 낡으므로 의존 파일 md5까지 검사(get_dependencies)

```
checksum = new_hash()
update_checksum(checksum, src)
update_checksum(checksum, options_bytes)
update_checksum(checksum, str(get_device_cache_id(device)))
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/nvrtc.py · load](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/nvrtc.py)
- 학습에 쓰는 법: CUDA 툴킷·MSVC 없는 학습 PC 에서도 커널을 런타임 컴파일하고, 여러 프로세스가 동시에 캐시를 써도 깨지지 않게 임시파일+rename 을 쓴다.
- 함정: 커널 인자에 float 를 두지 말 것(파이썬 실수는 C double 로 전달)
- 함정: torch._compile_kernel 은 CUDA_HOME include 를 강제로 찾아 툴킷 없으면 실패 → 직접 ctypes 호출

```
key = hashlib.sha1("\0".join([src, name, *opts, str(torch.version.cuda),
                              f"{props.major}{props.minor}"]).encode()).hexdigest()[:20]
tmp = f"{path}.{os.getpid()}.tmp"
...
os.replace(tmp, path)
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/cuda_exec.cpp · loadCache (MADRONA_MWGPU_KERNEL_CACHE)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- 학습에 쓰는 법: 실험마다 수십 초 걸리는 메가커널 JIT를 캐시로 건너뜀
- 함정: 캐시 키에 설정·소스 변경이 반영되지 않으면 오래된 CUBIN을 씀(사용자가 파일 삭제해야 함, 추정)

