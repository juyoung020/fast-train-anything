# 문맥 병렬은 링 대신 K/V all-gather, 시퀀스를 2×CP 조각으로 나눠 인과 마스크 부하 균형(GQA라 K/V 작음) (`cp-allgather-kv`)

- 분류: `parallelism-model`
- 병목: `communication`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [ref/meta](../../analyses/ref__meta.md)

- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.2 Context parallelism](https://github.com/ref/meta/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2407.21783)
- 학습에 쓰는 법: 128K 문맥 학습.

