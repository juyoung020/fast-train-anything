# MoE 토큰을 전문가별로 permute 후 all-to-all(또는 DeepEP/HybridEP)로 디스패치·결합, 퓨즈드 permute와 공유 전문가 겹침 (`expert-parallel-all-to-all`)

- 분류: `parallelism-model`
- 병목: `communication`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/transformer/moe/token_dispatcher.py · MoEAlltoAllTokenDispatcher / MoEAllGatherTokenDispatcher (moe_permute_fusion, moe_shared_expert_overlap)](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/transformer/moe/token_dispatcher.py)
- 학습에 쓰는 법: MoE 정책·모델 학습 시 전문가 축 병렬화.
- 함정: 벤치 수치는 강제 균형 라우팅 기준 — 실제 불균형 라우팅은 더 느리다.

