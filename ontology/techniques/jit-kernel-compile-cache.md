# 프리미티브 캐시 — 생성된 프리미티브를 키(연산·형태·속성) 로 LRU 보관해 JIT 재생성 회피 (`jit-kernel-compile-cache`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `lock-contention`, `recompilation`
- 사용 저장소: 5개

다른 이름: CUDA 커널을 첫 사용 때 형태·dtype 별로 JIT 컴파일하고 디스크 캐시(tvm-ffi) / CodeCache — shared_lock 으로 조회, 없을 때만 unique_lock + promise/shared_future 로 한 스레드만 생성하고 나머지는 future 를 기다림 / 서술자 CRC32 해시 → 고정 용량 레지스트리(선형 탐사), 같은 형태 재요청 시 생성 생략 / 캐시 키 = 길이 접두 FNV-1a(extra_signature, nvcc --version, 실효 플래그, post_hook, 소스+추적 include 트리) / 프리미티브 캐시 — 생성된 프리미티브를 키(연산·형태·속성) 로 LRU 보관해 JIT 재생성 회피

## 사례

### [deepseek-ai/DeepJIT](../../analyses/deepseek-ai__DeepJIT.md)

- 근거: [README.md · Cache-key and artifact rules](https://github.com/deepseek-ai/DeepJIT/blob/c1d103f455beace5b3d79f94581acbd88877f1e7/README.md), [include/deep_jit/utils/hash.hpp · hash](https://github.com/deepseek-ai/DeepJIT/blob/c1d103f455beace5b3d79f94581acbd88877f1e7/include/deep_jit/utils/hash.hpp)
- 학습에 쓰는 법: 모양 특화 JIT 커널을 쓰는 학습에서 재시작마다 재컴파일을 막는다.
- 함정: NVCC_PREPEND_FLAGS, CPATH 같은 암묵 입력은 키에 안 들어감 — extra_signature 로.

### [libxsmm/libxsmm](../../analyses/libxsmm__libxsmm.md)

- 근거: [src/libxsmm_main.c · internal_registry / libxsmm_crc32 / LIBXSMM_CAPACITY_REGISTRY](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/libxsmm_main.c)
- 학습에 쓰는 법: 핫루프 밖에서 dispatch 해 함수 포인터를 들고 있다가 루프 안에서는 호출만
- 함정: 레지스트리 용량 근접 시 충돌 증가(주석)

```
libxsmm_crc32(LIBXSMM_HASH_SEED, desc, LIBXSMM_MIN(size_desc, size)), LIBXSMM_CAPACITY_REGISTRY);
i = LIBXSMM_MOD2(i + 1, LIBXSMM_CAPACITY_REGISTRY);
```

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- 근거: [src/CodeCache.h · CodeCache::getOrCreate](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/CodeCache.h)
- 학습에 쓰는 법: 여러 스레드가 같은 커널·리소스를 첫 사용할 때 생성 중복과 쓰기 락 경합을 없앰

```
folly::F14FastMap<KEY, std::shared_future<VALUE>> values_;
std::shared_lock<std::shared_timed_mutex> sharedLock(mutex_);
...
std::unique_lock<std::shared_timed_mutex> uniqueLock(mutex_);
std::promise<VALUE> returnPromise;
```

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/kernels/jit/__init__.py · module docstring](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/__init__.py), [python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh · L2PrefetchKernel::run](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh)
- 학습에 쓰는 법: 템플릿 상수(헤드 수·차원)를 JIT 로 박아 특수화된 커널을 만들고 캐시한다(nvrtc-runtime-cache 와 같은 계열)
- 함정: 첫 호출 지연 — 서버 기동 시 예열 필요

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- 근거: [src/common/primitive_cache.cpp · primitive cache](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/common/primitive_cache.cpp), [doc/functional_api/caching/primitive_cache.md · 문서](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/functional_api/caching/primitive_cache.md)
- 학습에 쓰는 법: 가변 배치는 몇 가지 크기로 버킷팅해 캐시 적중 유지
- 함정: 형태가 매번 바뀌면 캐시 용량 초과로 계속 축출 — 형태 버킷팅 필요

```
To mitigate primitive creation overhead, oneDNN provides the primitive cache
which automatically caches created primitives to avoid repeating JIT compilation
```

