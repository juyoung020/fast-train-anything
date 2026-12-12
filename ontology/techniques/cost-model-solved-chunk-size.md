# 프리필 청크 크기를 고정하지 않고, 적합한 이차 비용모델 cost(q,c) 를 스텝 시간 예산으로 풀어 최대 q(≤32,768)를 구함 (`cost-model-solved-chunk-size`)

- 분류: `scheduling-batching`
- 병목: `load-imbalance`, `tail-latency`
- 사용 저장소: 1개

다른 이름: 프리필 청크 크기를 고정하지 않고, 적합한 이차 비용모델 cost(q,c) 를 스텝 시간 예산으로 풀어 최대 q(≤32,768)를 구함; 예산은 DP 그룹 all-reduce MIN

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [doc/inference_deployment_qa.md · Prefill Load Balancer](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [csrc/engine/flops_estimator.hpp · flops_estimator](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/csrc/engine/flops_estimator.hpp)
- 효과: claim: 부하 분산 전체로 완전 균형 오프라인 벤치의 약 80%; source: doc/inference_deployment_qa.md; conditions: 운영
- 학습에 쓰는 법: 가변 길이 배치를 토큰 수가 아니라 예측 시간으로 채운다(어텐션의 이차항 반영).

