# float 은 rel 1e-9, 절대 허용은 같은 리스트·배열 최대 크기 기준(1e-9*scale) (`peak-relative-tolerance`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 2개

다른 이름: float 은 rel 1e-9, 절대 허용은 같은 리스트·배열 최대 크기 기준(1e-9*scale), -0.0≠0.0·3≠3.0·NaN 위치 일치·dtype/shape 일치 / 원소별 비교 대신 기대 신호 피크 대비 상대 오차 허용

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/python/runner.py · same / largest / same_floats](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/python/runner.py)
- 학습에 쓰는 법: 관측 벡터처럼 크기가 섞인 배열은 배열 최대값 대비 오차로 비교해 0 근처 원소의 상대오차 폭주를 피한다
- 함정: 2차원 배열은 배열 전체 하나의 scale 이라 중첩 리스트보다 느슨함(코드 주석)
- 함정: 허용오차는 고정 1e-9, 사용자 설정 불가

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [CHANGELOG.md · Tests now allow an error relative to the peak of the expected signal (1e-6 ... 3e-5 for the mesh tests)](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- 학습에 쓰는 법: FP32 화·연산 순서 변경 후에도 깨지지 않는 회귀 테스트 허용오차 설계

