# 삼진 가중치를 2비트 4개/바이트로 패킹 → 시프트·마스크 (`ternary-2bit-int8-dot-simd`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: 삼진 가중치를 2비트 4개/바이트로 패킹 → 시프트·마스크(0x03)로 풀고 INT8 활성과 _mm256_maddubs_epi16(NEON vdotq_s32)로 곱해 INT16 누적 32회 후 madd 로 INT32 확장

## 사례

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- 근거: [src/ggml-bitnet-mad.cpp · ggml_vec_dot_i2_i8_s (AVX2 / ARM_FEATURE_DOTPROD 경로)](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/ggml-bitnet-mad.cpp)
- 효과: claim: x86 2.37~6.17배, ARM 1.37~5.07배; source: README.md; conditions: 전정밀 llama.cpp 대비
- 학습에 쓰는 법: CPU 롤아웃 워커에서 저비트 정책의 GEMV 를 메모리 대역 4~8배 절감 + 정수 SIMD 로
- 함정: 가중치를 {0,1,2}(부호 없는)로 저장해 maddubs 의 u8 x s8 조건을 맞추고, 오프셋(-1)은 활성 합으로 따로 보정(추정)
- 함정: INT16 누적은 오버플로 한계 때문에 32 블록마다 INT32 로 넓혀야 함
- 함정: QK_I2_S 는 x86 128, ARM 64 로 블록 크기가 다름

```
__m256i xq8_3 = _mm256_loadu_si256((const __m256i*)(px));
__m256i xq8_2 = _mm256_srli_epi16(xq8_3, 2);  ... xq8_0 = _mm256_srli_epi16(xq8_3, 6);
xq8_3 = _mm256_and_si256(xq8_3, mask);         // mask = 0x03
xq8_0 = _mm256_maddubs_epi16(xq8_0, yq8_0);    // u8(0..2) x s8 → s16 쌍합
accu32 = _mm256_add_epi16(accu32, _mm256_add_epi16(xq8_0, xq8_1));
accu = _mm256_add_epi32(_mm256_madd_epi16(accu32, one16), accu);   // 32회마다 INT32 로
```

