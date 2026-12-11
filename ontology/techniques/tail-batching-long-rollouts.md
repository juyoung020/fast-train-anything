# 긴 응답을 낼 프롬프트를 소수의 '긴 라운드'로 몰고 나머지 스텝은 짧은 응답만으로 균형(RollPacker) (`tail-batching-long-rollouts`)

- 분류: `scheduling-batching`
- 병목: `gpu-idle`, `load-imbalance`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [alibaba/ROLL](../../analyses/alibaba__ROLL.md)

- 근거: [https://arxiv.org/abs/2509.21009 · tail batching](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/https://arxiv.org/abs/2509.21009)
- 효과: claim: veRL 대비 2.03~2.56배, RLHFuse 대비 최대 2.24배; source: https://arxiv.org/abs/2509.21009; conditions: 최대 128 H800, Qwen2.5
- 학습에 쓰는 법: 동기 RL 을 유지해야 할 때 롤아웃 거품을 줄인다.
- 함정: 동기 on-policy 를 유지하는 대신 긴 응답 프롬프트의 학습 시점이 늦어짐

