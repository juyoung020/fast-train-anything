# 복소 스텝 빌드(TacsScalar=complex)로 기계 정밀도 미분 검증 (`complex-step-derivative-check`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 객체 전체를 복소화해 도구 연쇄 전체를 복소 스텝으로 검증 / 복소 스텝 빌드(TacsScalar=complex)로 기계 정밀도 미분 검증

## 사례

### [mdolab/pygeo](../../analyses/mdolab__pygeo.md)

- 근거: [pygeo/parameterization/DVGeo.py · DVGeo.__init__(isComplex), _complexifyCoef](https://github.com/mdolab/pygeo/blob/c3dc89f78add0aa040e6647512a164c0c91076c3/pygeo/parameterization/DVGeo.py)
- 학습에 쓰는 법: 미분 가능 파이프라인 전체를 복소 스텝으로 한 번에 대조
- 함정: 디버깅 전용 — 운영 실행에선 복소 연산 비용 2~4배(추정)

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- 근거: [src/TacsComplexStep.h · TacsRealPart, atan(complex)](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TacsComplexStep.h)
- 학습에 쓰는 법: 손으로 쓴 시뮬 미분·adjoint를 복소 스텝으로 대조해 FD 잡음 없이 검증
- 함정: abs·atan 등 복소 해석 확장이 표준 라이브러리와 다르게 필요(재정의)

```
// There are issues with noise in the complex version of std::arctan
inline std::complex<double> atan(const std::complex<double> &c) { ... }
```

