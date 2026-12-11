# shibatch/sleef

## 개요
SIMD 초월함수 라이브러리(PyTorch `Vectorized` 수학이 사용). 한 소스(`src/libm/sleefsimdsp.c`) 를 헬퍼 매크로(`vmla_vf_vf_vf_vf` 등) 로 ISA 별 생성.

## 속도 주장
README 에 수치 없음(TPDS 2019 논문 링크만).

## 기법
1. **정확도 단계** (`ulp-accuracy-tiers`): `xsinf`(3.5 ULP), `xsinf_u1`(1 ULP, double-float `dfmul_vf2_*`), `xfastsinf_u3500`.
2. **벡터 전체 빠른 경로 검사** (`uniform-fastpath-vector-check`):
```c
d = vmla_vf_vf_vf_vf(u, vcast_vf_f(-PI_A2f), d);   // Cody-Waite 3항 범위 축소
vopmask g = vlt_vo_vf_vf(vabs_vf_vf(r), vcast_vf_f(TRIGRANGEMAX2f));
if (!LIKELY(vtestallones_i_vo32(g))) { ... rempif(r) ... }   // 드문 큰 인자
```
π 를 3~4개 float 로 쪼개 FMA 로 빼면 큰 정밀도 없이 범위 축소 가능. 큰 인자(Payne-Hanek, `Sleef_rempitabsp` gather) 는 벡터 전체 검사 후에만.
3. **다항 근사** (`vector-math-library`): 홀수 다항식 4항 Horner.
4. **디스패처 생성** (`isa-feature-tiered-kernels`): `mkdisp.c`, `dispavx.c.org`.

## 검증
TLFloat 다중 정밀도 기준 ULP 테스터, DFT 는 FFTW 대조.

## 학습에 쓰는 법
누적되는 물리량만 1 ULP, 나머지는 3.5 ULP. 정상 입력이 대부분인 함수는 "모든 레인 정상" 검사로 분기 비용 상각.

## 출처
- https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c
- https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/README.adoc
