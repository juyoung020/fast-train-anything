# 제자리(in-place) f(du,u,p) 형식 + remake 로 문제 재생성 시 할당 최소화 (`inplace-rhs-remake`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [SciML/ModelingToolkitCourse](../../analyses/SciML__ModelingToolkitCourse.md)

- 근거: [docs/src/lectures/lecture1.md · in-place form / remake](https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture1.md)
- 학습에 쓰는 법: 에피소드마다 문제를 새로 만들지 말고 초기값·파라미터만 바꿔 재사용.

