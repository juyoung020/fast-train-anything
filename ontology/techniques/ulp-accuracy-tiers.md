# 디렉터리로 정확도 등급 구분 — cr(정확 반올림)·ha(<1 ULP)·la(<3.5 ULP)·pa(맞춤 절충), 함수마다 TEST_ULP 로 실측 최대 오차 기록 (`ulp-accuracy-tiers`)

- 분류: `precision`
- 병목: `instruction-throughput`, `numerical-drift`
- 사용 저장소: 2개

다른 이름: 같은 함수를 xsinf_u1(1.0 ULP, double-float 연산) / xsinf(3.5 ULP) / xfastsinf_u3500 로 나눠 정확도-속도 선택을 호출자에게 / 디렉터리로 정확도 등급 구분 — cr(정확 반올림)·ha(<1 ULP)·la(<3.5 ULP)·pa(맞춤 절충), 함수마다 TEST_ULP 로 실측 최대 오차 기록

## 사례

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- 근거: [math/README.md · cr/ ha/ la/ pa/](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/README.md), [math/aarch64/advsimd/la/expf.c · TEST_ULP (MATH_NAME (advsimd, la, f32, exp), 1.49)](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c)
- 학습에 쓰는 법: 활성 함수는 la, 누적 물리량은 ha — 오차 한계를 테스트 주석으로 고정

```
/* Single-precision vector expf routine.
   The maximum error is 1.44 +0.5 ULP: */
TEST_ULP (MATH_NAME (advsimd, la, f32, exp), 1.49)
TEST_SYM_INTERVAL (MATH_NAME (advsimd, la, f32, exp), 0x1p-23, SpecialBound, 50000)
```

### [shibatch/sleef](../../analyses/shibatch__sleef.md)

- 근거: [src/libm/sleefsimdsp.c · xsinf / xsinf_u1 / xfastsinf_u3500](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c)
- 학습에 쓰는 법: 신경망 활성화·관측 특징은 3.5 ULP 판, 보상·물리 적분처럼 누적되는 값만 1 ULP 판
- 함정: u1 판은 float 두 개(df) 로 오차를 들고 다녀 연산량이 수 배
- 함정: fast 판은 범위 밖이면 xsinf 로 다시 계산(vsel) — 입력 범위를 알면 진짜 빠름

```
EXPORT CONST vfloat xsinf(vfloat d) {           // 3.5 ULP
EXPORT CONST vfloat xsinf_u1(vfloat d) {        // 1.0 ULP, dfmul_vf2_* (double-float)
EXPORT CONST vfloat xfastsinf_u3500(vfloat d) { // 3500 ULP
```

