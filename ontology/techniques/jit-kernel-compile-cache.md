# CUDA 커널을 첫 사용 때 형태·dtype 별로 JIT 컴파일하고 디스크 캐시(tvm-ffi) (`jit-kernel-compile-cache`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/kernels/jit/__init__.py · module docstring](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/__init__.py), [python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh · L2PrefetchKernel::run](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh)
- 학습에 쓰는 법: 템플릿 상수(헤드 수·차원)를 JIT 로 박아 특수화된 커널을 만들고 캐시한다(nvrtc-runtime-cache 와 같은 계열)
- 함정: 첫 호출 지연 — 서버 기동 시 예열 필요

