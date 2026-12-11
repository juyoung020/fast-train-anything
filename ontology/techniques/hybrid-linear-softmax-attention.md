# 7개 lightning(선형) 어텐션 층마다 softmax 1층(1/8), 블록 내 left-product·블록 간 KV 상태 right-product (`hybrid-linear-softmax-attention`)

- 분류: `attention-kernels`
- 병목: `algorithmic-complexity`, `kv-cache-memory`
- 사용 저장소: 1개

## 사례

### [ref/minimax](../../analyses/ref__minimax.md)

- 근거: [https://arxiv.org/abs/2501.08313 · Lightning Attention](https://github.com/ref/minimax/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2501.08313)
- 효과: claim: 100K 생성에서 DeepSeek-R1 FLOPs 의 약 25%, 64K 50% 미만; source: https://arxiv.org/abs/2506.13585; conditions: M1
- 학습에 쓰는 법: 장문 RL 롤아웃·학습 비용 감소(M1 RL 512 H800 3주, 53.47만 달러).

