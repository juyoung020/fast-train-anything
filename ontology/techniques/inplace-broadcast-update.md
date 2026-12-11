# 출력 구조체 필드를 제자리 융합 브로드캐스트(.=)로 갱신해 스텝당 할당 없음 (`inplace-broadcast-update`)

- 분류: `memory-saving`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [sandialabs/UnsteadyKineticRotorDynamics.jl](../../analyses/sandialabs__UnsteadyKineticRotorDynamics.jl.md)

- 근거: [src/UnsteadyKineticRotorDynamics.jl · _filter_outputs! / unsteady_step!](https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/src/UnsteadyKineticRotorDynamics.jl)
- 학습에 쓰는 법: Julia 시뮬 스텝 상태 갱신은 .= 로 써서 GC 를 피한다.
- 함정: _ifw_ops 경로는 similar(Vx_base) 로 매 호출 할당

