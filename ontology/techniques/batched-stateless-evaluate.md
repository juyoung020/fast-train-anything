# 인스턴스 상태 변경 없는 배치 평가 경로(fast_evaluate)로 객체 갱신 오버헤드 제거 (`batched-stateless-evaluate`)

- 분류: `vectorization`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- 근거: [Web/coolprop/SVDSBTL.rst · fast_evaluate (batched, no instance mutation)](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/SVDSBTL.rst)
- 학습에 쓰는 법: 물성·표 조회를 개체 배열 단위 순수 함수로 만들어 벡터화·GPU 이식 쉽게

