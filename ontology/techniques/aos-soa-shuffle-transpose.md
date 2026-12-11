# AoS(xyz xyz…)를 셔플/unpack으로 SoA(xxx yyy zzz)로 바꿔 SIMD 처리 후 되돌리기 (`aos-soa-shuffle-transpose`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- 근거: [chap7/ex3/swizzling_sse.c · swizzling_sse](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap7/ex3/swizzling_sse.c), [chap7/ex6/deswizzling_rgb_sse.c · deswizzling_rgb_sse](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap7/ex6/deswizzling_rgb_sse.c)
- 학습에 쓰는 법: 기존 AoS 시뮬 상태를 SIMD 커널 입구에서만 SoA로 바꾸는 과도기 해법
- 함정: 매 스텝 변환하면 셔플 비용이 이득을 먹음 — 저장 배치를 SoA로 바꾸는 게 근본 해결(soa-layout)

