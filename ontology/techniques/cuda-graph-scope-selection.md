# 전체 반복(fwd+bwd) 그래프와 층별(TE attn·mlp·moe_router) 범위 그래프 중 선택 (`cuda-graph-scope-selection`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `launch-overhead`, `python-overhead`
- 사용 저장소: 1개

다른 이름: 전체 반복(fwd+bwd) 그래프와 층별(TE attn·mlp·moe_router) 범위 그래프 중 선택 — 정적 모양, 워밍업 3, RNG 추적기 필수, NaN 검사·CPU 오프로딩과 비호환

## 사례

### [NVIDIA/skills](../../analyses/NVIDIA__skills.md)

- 근거: [skills/nemo-mbridge-perf-cuda-graphs/SKILL.md · cuda_graph_impl / cuda_graph_scope](https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/nemo-mbridge-perf-cuda-graphs/SKILL.md)
- 학습에 쓰는 법: PPO 업데이트 등 학습 스텝도 정적 모양이면 그래프로 묶어 호스트 발사 오버헤드를 없애되, 데이터 의존 분기·검사는 그래프 밖에 둔다.
- 함정: full_iteration 은 NaN 검사를 꺼야 함
- 함정: expandable_segments 와 함께 쓰면 NCCL_GRAPH_REGISTER=0 필요

