# 주 모델 뒤에 순차 MTP 모듈(깊이 D=1, 임베딩·출력 헤드 공유)로 다음다음 토큰도 예측해 학습 신호 밀도를 높이고, 추론에서는 추측 디코딩 초안으로 재사용 (`multi-token-prediction`)

- 분류: `optimizer-design`
- 병목: `latency-bound`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2412.19437 · 2.2 Multi-Token Prediction](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2412.19437)
- 효과: claim: 두 번째 토큰 수락률 85~90%, TPS 1.8배; source: https://arxiv.org/abs/2412.19437; conditions: λ=0.3(10T)→0.1
- 학습에 쓰는 법: 시퀀스 모델(정책 포함)에 여러 스텝 앞 예측 보조 헤드 — 학습 신호↑, 추론 초안으로 재사용.
- 함정: MTP 손실 가중치를 학습 후반 낮춘다.

