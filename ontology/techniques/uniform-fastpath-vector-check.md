# 범위 축소를 Cody-Waite 3항으로 먼저 하고, 벡터 전체가 작은 범위인지 vtestallones 로 한 번 검사해 큰 인자 경로(Payne-Hanek rempif) 는 드물 때만 실행 (`uniform-fastpath-vector-check`)

- 분류: `divergence`
- 병목: `branch-divergence`, `instruction-throughput`, `register-pressure`
- 사용 저장소: 2개

다른 이름: vcageq 로 |x| 가 경계를 넘는 레인이 하나라도 있는지(v_any_u32) 검사, 특수 경로는 NOINLINE 별도 함수로 빼 핫패스 레지스터·코드 크기 보호 / 범위 축소를 Cody-Waite 3항으로 먼저 하고, 벡터 전체가 작은 범위인지 vtestallones 로 한 번 검사해 큰 인자 경로(Payne-Hanek rempif) 는 드물 때만 실행

## 사례

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- 근거: [math/aarch64/advsimd/la/expf.c · vcageq_f32 / v_any_u32 / expf_special](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c)
- 학습에 쓰는 법: 정상 입력 위주 함수는 '하나라도 특수?' 검사 1회 + 느린 경로 분리
- 함정: 주석: 경계를 실제 오버플로보다 앞당겨 잡아 일부 정상 입력도 특수 경로로 감(절대값 비교 하나로 단순화한 대가)

```
uint32x4_t cmp = vcageq_f32 (x, d->special_bound);
if (unlikely (v_any_u32 (cmp)))
  return expf_special (poly, n, e, cmp, scale, &d->special_data);
return vfmaq_f32 (scale, poly, scale);
```

### [shibatch/sleef](../../analyses/shibatch__sleef.md)

- 근거: [src/libm/sleefsimdsp.c · xsinf (vtestallones_i_vo32 / rempif)](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c)
- 학습에 쓰는 법: 정상 입력이 대부분인 함수(각도 정규화 등) 는 '모든 레인 정상' 검사 1회로 분기 비용을 레인 수만큼 나눔
- 함정: 한 레인이라도 큰 값이면 벡터 전체가 느린 경로 비용을 냄(마스크로 합침)

```
d = vmla_vf_vf_vf_vf(u, vcast_vf_f(-PI_A2f), d);
d = vmla_vf_vf_vf_vf(u, vcast_vf_f(-PI_B2f), d);
d = vmla_vf_vf_vf_vf(u, vcast_vf_f(-PI_C2f), d);
vopmask g = vlt_vo_vf_vf(vabs_vf_vf(r), vcast_vf_f(TRIGRANGEMAX2f));
if (!LIKELY(vtestallones_i_vo32(g))) { ... rempif(r) ... }
```

