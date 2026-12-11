# 4D 병렬 순서 [TP, CP, PP, DP(FSDP)] — 대역폭이 가장 필요한 축을 가장 안쪽(서버 안 NVLink)에 (`parallelism-dim-ordering-bandwidth`)

- 분류: `parallelism-model`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [ref/meta](../../analyses/ref__meta.md)

- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.2 Parallelism for Model Scaling, Table 4](https://github.com/ref/meta/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2407.21783)
- 효과: claim: 16K H100 에서 BF16 MFU 38-43%; source: https://arxiv.org/abs/2407.21783; conditions: Table 4
- 학습에 쓰는 법: 병렬 축 배치는 통신량 큰 순서대로 안쪽 링크에.

