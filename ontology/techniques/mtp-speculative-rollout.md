# 사전학습 MTP 층을 롤아웃 추측 디코딩 초안으로(1층 수락률 약 90%) (`mtp-speculative-rollout`)

- 분류: `speculative-decoding`
- 병목: `latency-bound`
- 사용 저장소: 1개

## 사례

### [ref/xiaomi](../../analyses/ref__xiaomi.md)

- 근거: [https://arxiv.org/abs/2505.07608 · MTP](https://github.com/ref/xiaomi/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2505.07608)
- 효과: claim: AIME24 수락률 1층 약 90%, 3층 75% 초과; source: https://arxiv.org/abs/2505.07608; conditions: MiMo-7B
- 학습에 쓰는 법: RL 롤아웃 디코드 가속.

