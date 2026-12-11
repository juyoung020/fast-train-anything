# Domino — 배치를 독립 조각으로 나눠 한 조각의 TP 통신을 다른 조각 계산과 겹침 (`tp-batch-split-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개

## 사례

### [ref/microsoft](../../analyses/ref__microsoft.md)

- 근거: [https://arxiv.org/abs/2409.15241 · Domino](https://github.com/ref/microsoft/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2409.15241)
- 효과: claim: Megatron-LM 대비 최대 1.3x; source: https://arxiv.org/abs/2409.15241; conditions: DGX-H100
- 학습에 쓰는 법: TP 통신 숨기기.

