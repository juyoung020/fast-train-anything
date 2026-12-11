# 초안 토큰별 수락 확률을 신뢰도 헤드로 예측해, 측정한 처리량 곡선 기준 기대 처리량을 최대화하는 접두 길이만 검증(고정 5 대신 가변) (`confidence-scheduled-verification`)

- 분류: `speculative-decoding`
- 병목: `compute-bound`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [doc/inference_deployment_qa.md · Speculative decoding](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py · schedule_mtp_varlen](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py)
- 효과: claim: 검증 토큰 5.00→3.2~4.4, 수락 길이 3.29 vs 3.20, 랭크당 60 동시에서 +5.4%, 96 에서 +11.0%; source: doc/inference_deployment_qa.md; conditions: EP64/DP64, Open-PerfectBlend
- 학습에 쓰는 법: 롤아웃 생성 가속 시 검증 계산을 기대 이득이 큰 토큰에만.
- 함정: 동시성 16 에서는 -1.5% — 계산이 남을 때는 고정이 낫다.

