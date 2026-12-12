# 스칼라 상수 4개(ln2_hi, ln2_lo, c0 (`lane-indexed-constant-packing`)

- 분류: `registers-occupancy`
- 병목: `instruction-throughput`, `register-pressure`
- 사용 저장소: 1개

다른 이름: 스칼라 상수 4개(ln2_hi, ln2_lo, c0, c2) 를 구조체에 나란히 두고 vld1q 한 번으로 한 레지스터에 적재, vfmsq_laneq/vfmaq_laneq 로 레인 지정 FMA — 상수 레지스터 4개를 1개로

## 사례

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- 근거: [math/aarch64/advsimd/la/expf.c · ln2_c02 / vfmsq_laneq_f32](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c)
- 학습에 쓰는 법: NEON 커널에서 상수 벡터가 레지스터를 잡아먹으면 레인 지정 FMA 로 묶음
- 함정: x86 에는 레인 지정 FMA 가 없어 그대로 이식 불가(브로드캐스트 필요)

```
float32x4_t ln2_c02 = vld1q_f32 (&d->ln2_hi);
float32x4_t n = vrndaq_f32 (vmulq_f32 (x, d->inv_ln2));
float32x4_t r = vfmsq_laneq_f32 (x, n, ln2_c02, 0);
r = vfmsq_laneq_f32 (r, n, ln2_c02, 1);
float32x4_t p = vfmaq_laneq_f32 (d->c1, r, ln2_c02, 2);
float32x4_t q = vfmaq_laneq_f32 (d->c3, r, ln2_c02, 3);
```

