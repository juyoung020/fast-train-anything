# 큰 RL 모델이 만든 추론 데이터로 소형 모델을 SFT — 소형 모델에 RL 을 직접 하는 것보다 낫다 (`reasoning-trace-distillation`)

- 분류: `model-reduction`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepSeek-R1](../../analyses/deepseek-ai__DeepSeek-R1.md)

- 근거: [README.md · Distillation: Smaller Models Can Be Powerful Too](https://github.com/deepseek-ai/DeepSeek-R1/blob/0cf78561f1d51c84a21b2190626b21116d5c68bb/README.md)
- 학습에 쓰는 법: 작은 정책은 RL 대신 큰 정책의 궤적 증류로 시작.

