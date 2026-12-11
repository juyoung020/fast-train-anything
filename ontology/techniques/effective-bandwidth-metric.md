# T_eff = A_eff / t_it (A_eff = 2×갱신 필드 + 고정 필드, 재계산 가능한 필드는 제외) 를 memcopy 상한과 비교 (`effective-bandwidth-metric`)

- 분류: `diagnose`
- 병목: `measurement-error`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- 근거: [docs/src/miniapps.md · Performance metric (T_eff)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/docs/src/miniapps.md)
- 학습에 쓰는 법: 환경 스텝 커널의 '꼭 필요한 바이트/시간'을 memcopy 상한과 비교해 남은 여지를 판단.
- 함정: FLOP/s 는 대역폭 한계 코드에서 오해를 부른다.

