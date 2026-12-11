# ref/thinkingmachines

- URL: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- commit: `0`
- relevance: core

## 개요

Thinking Machines 블로그 — 배치 불변성과 진짜 on-policy RL, LoRA Without Regret.

## 기법

### true-on-policy-bitwise-sampler — 샘플러와 학습기를 비트 동일하게 만들어 샘플-학습 로그확률 KL 을 0 으로(중요도 보정 불필요)

- 분류 `verification`, 병목 correctness-risk, sample-efficiency
- 근거: [https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ · True on-policy RL](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- 효과: 보정 없으면 318스텝쯤 보상 붕괴, 보정 시 KL ~0.001, 비트 동일이면 KL 0 (Qwen2.5-VL 8B, BigMath RLVR)
- 학습에 쓰는 법: RL 학습 불안정의 원인에서 수치 불일치를 제거.

