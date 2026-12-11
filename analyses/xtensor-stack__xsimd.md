# xtensor-stack/xsimd

## 개요
`batch<T, Arch>` 값 타입으로 SIMD 를 감싼 헤더 전용 라이브러리. ISA 별 구현은 `requires_arch<neon>` 같은 태그 인자로 오버로드되고, 상위 ISA 에 없으면 상속 체인(neon64→neon→common) 을 따라 폴백한다.

## 속도 주장
없음(README 수치 없음).

## 기법
1. **태그 디스패치 래퍼** (`portable-simd-wrapper`) — `include/xsimd/arch/xsimd_neon.hpp` 의 `broadcast(T, requires_arch<neon>)` 등. 함정: 빠진 구현은 조용히 common(스칼라 루프) 로.
2. **런타임 ISA 선택** (`isa-feature-tiered-kernels`) — `docs/source/api/dispatching.rst`:
   ```cpp
   auto dispatched = xsimd::dispatch<xsimd::arch_list<xsimd::avx2, xsimd::sse2>>(sum{});
   ```
   ISA 판은 각각 그 플래그로 컴파일한 cpp 에 둔다.
3. **SVE 고정 길이** (`vector-length-agnostic-code`) — `xsimd_sve.hpp`: `arm_sve_vector_bits` 고정 타입 저장, 연산 때 sizeless 로 변환, `svptrue_b32()` 전체 술어. 길이가 다른 SVE 장비와 바이너리 공유 불가.
4. **벡터 수학** (`vector-math-library`) — `xsimd_common_math.hpp`, `xsimd_rem_pio2.hpp`.

## 검증·측정
`test/test_basic_math.cpp`, CI 벤치 워크플로 `.github/workflows/benchmark.yml`.

## 반면교사
상위 ISA 구현 누락 시 성능 절벽이 경고 없이 발생 — 디스어셈블로 확인.

## 출처
- https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/docs/source/api/dispatching.rst
- https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_sve.hpp
- https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_neon.hpp
