# Pathways 가 슬라이스 장애를 알리면 같은 파이썬 프로세스에서 예외를 잡고 마지막 commit 체크포인트로 복구 → XLA 재컴파일 생략 (`in-process-elastic-retry`)

- 분류: `training-loop`
- 병목: `gpu-idle`, `recompilation`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/run_maxtext/run_maxtext_elastic_training.md · elastic_retry](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/run_maxtext/run_maxtext_elastic_training.md)
- 학습에 쓰는 법: 장애 복구 시 컴파일 시간 절약

