# FP8 학습에서 역전파용 활성은 FP8(어텐션 뒤 Linear 입력은 E5M6, 2의 거듭제곱 스케일)로 캐시하고 Adam 모멘트는 BF16, 마스터 가중치·기울기는 FP32; 임베딩·출력헤드·게이트·정규화·어텐션은 원래 정밀도 (`fp8-activation-cache-bf16-moments`)

- 분류: `low-precision-training`
- 병목: `activation-memory`, `optimizer-state-memory`
- 사용 저장소: 1개

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2412.19437 · 3.3 FP8 Training (Low-Precision Storage and Communication)](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2412.19437)
- 효과: claim: BF16 대비 상대 손실 오차 0.25% 미만; source: https://arxiv.org/abs/2412.19437; conditions: 16B·230B 검증
- 학습에 쓰는 법: FP8 도입 시 어디를 낮추고 어디를 남길지의 기준표.
- 함정: 활성 기울기를 128x128 블록 양자화하면 16B MoE 300B 토큰에서 발산 — 1x128/128x1 타일 사용.
- 함정: H800 FP8 누적은 약 14비트 — K=4096 에서 상대 오차 약 2%, N_C=128 마다 FP32 승격 필요.

