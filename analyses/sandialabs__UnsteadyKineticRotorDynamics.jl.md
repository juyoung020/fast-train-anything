# sandialabs/UnsteadyKineticRotorDynamics.jl

- 커밋 `73faed72`, Julia, 소스 1파일. relevance: partial(모델 축약 사례 하나).
- 기법: 비정상 로터 동역학을 "정상 CCBlade 해 + 1차 저역통과"로 대체(`quasi-steady-lowpass-rom`). 갱신식은 `prev .= prev .* w .+ cur .* (1-w)`, w=exp(-dt/τ), τ는 Rtip/V_wake 로 무차원화. 제자리 브로드캐스트라 스텝당 할당이 없다(`inplace-broadcast-update`).
- 검증: ForwardDiff↔FiniteDiff 자코비안 대조(rtol 1e-2). 속도 주장·벤치 없음.
- 출처: https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/src/UnsteadyKineticRotorDynamics.jl , https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/docs/src/theory.md
