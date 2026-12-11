# Pathways: 단일 파이썬 클라이언트가 샤딩된 비동기 dataflow(퓨처) 로 수천 가속기를 gang-schedule (`single-controller-async-dataflow`)

- 분류: `multi-device`
- 병목: `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2203.12533 · abstract](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2203.12533)
- 효과: claim: ~100% accelerator utilization on 2048 TPUs SPMD; 16-stage pipeline comparable; source: https://arxiv.org/abs/2203.12533; conditions: MLSys 2022
- 학습에 쓰는 법: 멀티 포드·파이프라인을 한 프로세스에서

