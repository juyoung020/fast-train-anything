# intel/optimization-manual — Intel 최적화 매뉴얼 예제 코드 (공식, 보관됨)

## 개요
Intel 64/IA-32 Optimization Reference Manual의 예제를 C·Intel 문법 어셈블리(GCC/Clang/MSVC)로 빌드하고 단위 테스트까지 붙인 공식 저장소. 2024년 보관. chap5(CPU 기능 검사), chap7(AoS/SoA 셔플), chap8(VNNI, 합성곱), chap15/18(AVX-512), chap19(AVX-512 FP16), chap20(AMX). 매뉴얼 요약은 ref__intel-optimization-manual.md.

## 기법
- **reciprocal-newton-raphson**: `vrcp14pd`(14비트) → 필요하면 FMA 2개로 NR 1회(26비트), 더 필요하면 2회. 정밀도 단계별 함수를 따로 둔다.
- **masked-tail-handling**: `kmovw k1` + `{k1}{z}` 0 마스킹 — 병합 마스킹의 거짓 의존을 끊는 비교 예제.
- **aos-soa-shuffle-transpose**: SSE shuffle/unpck으로 xyz 교차 배열을 SoA로(chap7).
- **amx-tile-gemm**: ldtilecfg(16행x64B 타일 7개), 누산 타일 2x2 + A 2 + B 1, tileloadd를 tdpbssd 사이에 끼워 A/B 재사용. B는 VNNI 배치로 사전 재배치(chap20 ex22~25).
- **vnni-dot-product**: vpdpbusd 한 명령 vs 기존 3명령.
- **isa-feature-tiered-kernels**: scalar/AVX/AVX2/AVX-512 압축 함수 4판 + cpuid 검사.

## 검증
예제마다 단위 테스트, 일부 Google Benchmark.

## 학습에 쓰는 법
CPU 시뮬에서 나눗셈·sqrt가 핫하면 근사+NR로 정밀도만큼만, 종료 개체는 마스크로, AoS 상태는 입구에서만 SoA 변환(근본은 SoA 저장). Xeon(AMX)이면 INT8/BF16 정책 추론을 타일 엔진으로.

## 출처
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex33/double_div_26.s
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex5/mul_zeromask_avx512.s
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap20/ex10/amx_interleaved_gemm_ass.s
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap7/ex3/swizzling_sse.c
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/README.md
