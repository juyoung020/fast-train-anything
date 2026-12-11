# inducer/pyopencl 분석 (relevance: partial)
OpenCL Python 바인딩 + 커널 생성기. 커밋 `2a79474`. 속도 주장 없음.

## 기법
1. **바이너리 캐시** `pyopencl/cache.py::get_cache_key/get_dependencies` — 소스·옵션·장치 + `#include` 헤더 md5.
2. **인자 마샬링 코드 생성** `pyopencl/invoker.py::generate_enqueue_and_set_args` — 시그니처별 파이썬 코드 생성, `WriteOncePersistentDict` 영속 캐시.
3. **빈 메모리 풀** `src/mempool.hpp::bin_number` — 지수+가수 비트 빈.
4. **카운터 기반 RNG** `clrandom.py::PhiloxGenerator`.
5. **템플릿 커널** elementwise/reduction/scan(세그먼트).
6. 장치 특성 측정 `characterize/performance.py`.

## 학습에 쓰는 법
개체별 카운터 RNG로 재현 가능한 병렬 리셋, 세그먼트 스캔으로 GAE, 메모리 풀로 가변 버퍼.

## 출처
- https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/cache.py
- https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/invoker.py
- https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/src/mempool.hpp
- https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/clrandom.py
