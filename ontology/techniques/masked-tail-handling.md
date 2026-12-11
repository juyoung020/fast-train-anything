# 남은 꼬리는 FirstN 마스크 또는 '마지막 원소가 최상위 레인에 오도록 겹쳐 읽기' 로 처리, 스칼라 꼬리 루프 제거 (`masked-tail-handling`)

- 분류: `simd-intrinsics`
- 병목: `branch-divergence`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 4개

다른 이름: AVX-512 opmask(k 레지스터) 병합/0 마스킹으로 분기 없는 부분 연산 / memcpy — 0..32·33..128 바이트는 앞·뒤에서 겹쳐 쓰는 고정 로드/저장으로 분기 최소화, 큰 복사는 16B 정렬 후 64B 루프, 마지막은 끝에서 64B 겹쳐 복사 / 꼬리(mr<16)를 정렬된 마스크 표에서 잘라 maskload/maskstore로 — 스칼라 꼬리 루프 제거 / 남은 꼬리는 FirstN 마스크 또는 '마지막 원소가 최상위 레인에 오도록 겹쳐 읽기' 로 처리, 스칼라 꼬리 루프 제거

## 사례

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- 근거: [string/aarch64/memcpy-advsimd.S · Small copies: 0..32 bytes / Write the last iteration and copy 64 bytes from the end](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/string/aarch64/memcpy-advsimd.S)
- 학습에 쓰는 법: 가변 길이 버퍼 복사·패딩 제거에서 꼬리를 겹쳐 쓰기로 처리

```
/* Small copies: 0..32 bytes.  */
/* Copy 0..3 bytes using a branchless sequence.  */
/* Copy 16 bytes and then align src to 16-byte alignment.  */
/* Write the last iteration and copy 64 bytes from the end.  */
```

### [google/highway](../../analyses/google__highway.md)

- 근거: [hwy/contrib/dot/dot-inl.h · Dot::Compute (kPaddedToVector / FirstN / i += remaining - N)](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/dot/dot-inl.h)
- 학습에 쓰는 법: 개체 수가 벡터 폭의 배수가 아닐 때 버퍼를 패딩해 꼬리 분기를 없애고 마스크 1회로 마무리
- 함정: 겹쳐 읽기는 원소 수 ≥ N 일 때만 가능, 이미 센 레인은 마스크로 0 처리 필요
- 함정: kAssumptions 템플릿 플래그(kMultipleOfVector, kPaddedToVector) 로 호출자가 패딩을 보장하면 꼬리 코드 자체 삭제

```
if (kIsPaddedToVector) {
  const auto mask = FirstN(d, remaining);
  sum1 = MulAdd(IfThenElseZero(mask, a), IfThenElseZero(mask, b), sum1);
} else {
  // Unaligned load such that the last element is in the highest lane
  i += remaining - N;
  const auto skip = FirstN(d, N - remaining);
```

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- 근거: [chap18/ex5/mul_zeromask_avx512.s · vmulps zmm0{k1}{z}](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex5/mul_zeromask_avx512.s), [chap18/ex5/mul_mask_avx512.s · 병합 마스크](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex5/mul_mask_avx512.s)
- 학습에 쓰는 법: 종료된 환경·경계 셀을 마스크로 건너뛰는 SIMD 스텝
- 함정: 병합 마스크({k1})는 목적 레지스터 이전 값에 의존(가짜 의존성) — 0 마스크({z})가 의존 사슬을 끊는다(예제가 셋을 비교하는 이유)

```
mov r8, 0x5555
kmovw k1, r8d
vmulps zmm0{k1}{z}, zmm9, zmm8
```

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- 근거: [src/kernel.c · build_masks / maskload_accum_00](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/kernel.c)
- 학습에 쓰는 법: 개체 수가 벡터 폭 배수가 아닐 때 마지막 묶음을 마스크로 처리

```
static int8_t mask[32] __attribute__((aligned(64))) = {-1,...,-1, 0,...,0};
*packed_mask_0 = _mm256_cvtepi8_epi32(_mm_loadu_si64(&mask[16 - mr]));
*C_accum_00 = _mm256_maskload_ps(C, packed_mask_0);
```

