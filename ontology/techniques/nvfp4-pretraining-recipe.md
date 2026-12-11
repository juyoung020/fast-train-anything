# NVFP4 사전학습 — 16원소 블록 E4M3 스케일+FP32 텐서 스케일, 가중치 16x16 2D 스케일, Wgrad 입력에만 16x16 랜덤 하다마드, 기울기 확률적 반올림, 선형층 ~16%(앞 2·뒤 8 블록) BF16, 감쇠 직전 BF16 전환 (`nvfp4-pretraining-recipe`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [ref/nvidia](../../analyses/ref__nvidia.md)

- 근거: [https://arxiv.org/abs/2509.25149 · NVFP4 recipe](https://github.com/ref/nvidia/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2509.25149)
- 효과: claim: MMLU-Pro 62.58 vs FP8 62.62; 8.2T 토큰 후 BF16 전환으로 손실 상대오차 1.5%→0.5%; MXFP4 는 같은 손실에 토큰 36% 더; source: https://arxiv.org/html/2509.25149v2; conditions: 12B, 10T 토큰
- 학습에 쓰는 법: Blackwell FP4 학습 시 층 선택·하다마드·SR 조합.
- 함정: 고정밀 층은 15% 미만, 주로 끝쪽

