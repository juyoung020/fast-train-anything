# 액터들의 추론 요청을 모아 batch_size 단위로 장치에서 한 번에 실행, 모자라면 timeout 후 패딩해 고정 형상 유지 (`central-batched-inference`)

- 분류: `scheduling-batching`
- 병목: `communication`, `gpu-idle`, `launch-overhead`, `recompilation`
- 사용 저장소: 2개

다른 이름: 모든 액터의 관측을 학습자 TPU/GPU 에서 inference_batch_size 고정 배치로 추론(tf.function input_signature 고정) / 액터들의 추론 요청을 모아 batch_size 단위로 장치에서 한 번에 실행, 모자라면 timeout 후 패딩해 고정 형상 유지

## 사례

### [google-deepmind/acme](../../analyses/google-deepmind__acme.md)

- 근거: [acme/jax/inference_server.py · InferenceServer, InferenceServerConfig(batch_size, update_period, timeout)](https://github.com/google-deepmind/acme/blob/59d9a6769d9b082c636186e14fa27a557eca0703/acme/jax/inference_server.py)
- 학습에 쓰는 법: CPU 환경 다수 + GPU 정책: 액터별 소배치 추론 대신 중앙 배치

### [google-research/seed_rl](../../analyses/google-research__seed_rl.md)

- 근거: [agents/vtrace/learner.py · inference (tf.function input_signature, inference_batch_size), UnrollStore, Aggregator](https://github.com/google-research/seed_rl/blob/0e1e0ac9178a670ad1e1463baed92020e88905ec/agents/vtrace/learner.py)
- 효과: claim: 40% to 80% cost reduction; millions of frames per second; source: https://arxiv.org/abs/1910.06591; conditions: 논문 실험
- 학습에 쓰는 법: CPU 환경 + 단일 가속기 학습자 구조

