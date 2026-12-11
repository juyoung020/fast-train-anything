# ARM-software/optimized-routines

## 개요
glibc·bionic·LLVM libc 에 들어가는 Arm 최적화 수학·문자열 루틴.

## 기법
### 정확도 등급 + ULP 테스트 주석 (`ulp-accuracy-tiers`)
`cr/ ha/ la/ pa/` 디렉터리. `math/aarch64/advsimd/la/expf.c`: `TEST_ULP(..., 1.49)`, 구간별 `TEST_SYM_INTERVAL`.

### 상수 레인 묶기 (`lane-indexed-constant-packing`)
```c
float32x4_t ln2_c02 = vld1q_f32 (&d->ln2_hi);          // ln2_hi, ln2_lo, c0, c2
float32x4_t r = vfmsq_laneq_f32 (x, n, ln2_c02, 0);
r = vfmsq_laneq_f32 (r, n, ln2_c02, 1);
float32x4_t p = vfmaq_laneq_f32 (d->c1, r, ln2_c02, 2);
```
상수 4개가 레지스터 1개. `ptr_barrier(&data)` 로 컴파일러가 상수를 따로 materialize 하지 않게.

### 빠른 경로 검사 (`uniform-fastpath-vector-check`)
`if (unlikely (v_any_u32 (cmp))) return expf_special(...)` — 특수 경로 NOINLINE.

### memcpy 겹쳐 쓰기 (`masked-tail-handling`) — `string/aarch64/memcpy-advsimd.S`.
### 지수 비트 조작 exp (`vector-math-library`).

## 출처
- https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c
- https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/README.md
- https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/string/aarch64/memcpy-advsimd.S
