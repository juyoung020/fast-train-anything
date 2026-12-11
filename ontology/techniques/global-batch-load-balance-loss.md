# MoE 부하 균형 손실을 마이크로배치가 아닌 전역 배치 통계로 (`global-batch-load-balance-loss`)

- 분류: `optimizer-design`
- 병목: `load-imbalance`
- 사용 저장소: 1개

## 사례

### [ref/alibaba](../../analyses/ref__alibaba.md)

- 근거: [https://arxiv.org/abs/2505.09388 · global-batch load balancing](https://github.com/ref/alibaba/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2505.09388)
- 학습에 쓰는 법: 전문가 특화를 막지 않으면서 균형.
- 함정: 전역 통계 all-reduce 필요

