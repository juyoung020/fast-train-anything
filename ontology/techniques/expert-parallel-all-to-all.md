# all-to-all 과 전문가 FFN 을 용량 축으로 degree 조각 나눠 파이프라인 겹침 (`expert-parallel-all-to-all`)

- 분류: `parallelism-model`
- 병목: `communication`, `gpu-idle`, `load-imbalance`
- 사용 저장소: 2개

다른 이름: MoE 토큰을 전문가별로 permute 후 all-to-all(또는 DeepEP/HybridEP)로 디스패치·결합, 퓨즈드 permute와 공유 전문가 겹침 / all-to-all 과 전문가 FFN 을 용량 축으로 degree 조각 나눠 파이프라인 겹침

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/transformer/moe/token_dispatcher.py · MoEAlltoAllTokenDispatcher / MoEAllGatherTokenDispatcher (moe_permute_fusion, moe_shared_expert_overlap)](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/transformer/moe/token_dispatcher.py)
- 학습에 쓰는 법: MoE 정책·모델 학습 시 전문가 축 병렬화.
- 함정: 벤치 수치는 강제 균형 라우팅 기준 — 실제 불균형 라우팅은 더 느리다.

### [microsoft/Tutel](../../analyses/microsoft__Tutel.md)

- 근거: [tutel/impls/overlap.py · a2a_ffn_overlap_forward](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/overlap.py)
- 학습에 쓰는 법: EP 통신을 전문가 계산 뒤에 숨긴다.

```
split_size = input.shape[split_dim] // a2a_ffn_overlap_degree
input_split = input.split(split_size, dim=split_dim)
```

