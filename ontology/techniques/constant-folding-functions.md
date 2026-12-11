# XML 함수 트리에서 상수 인자 연산을 로드 시 상수로 치환 + 값 캐시 (`constant-folding-functions`)

- 분류: `codegen`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [JSBSim-Team/jsbsim](../../analyses/JSBSim-Team__jsbsim.md)

- 근거: [src/math/FGFunction.cpp · Optimize functions applied on constant parameters ... replacing them by their constant result / cacheValue](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/math/FGFunction.cpp)
- 학습에 쓰는 법: 데이터 구동 모델(표·식 트리)을 GPU 코드로 생성할 때 상수 부분식을 미리 접어 커널 연산 감소

