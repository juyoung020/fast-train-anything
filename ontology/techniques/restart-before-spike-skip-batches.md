# 손실 급등 시 약 100 스텝 전 체크포인트로 돌아가 200~500 배치 건너뜀(비트 결정성 전제) (`restart-before-spike-skip-batches`)

- 분류: `training-loop`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2204.02311 · Section 5 Training Instability](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2204.02311)
- 학습에 쓰는 법: 불안정 대응

