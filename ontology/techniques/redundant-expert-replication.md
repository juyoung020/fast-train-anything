# 부하 통계로 가장 무거운 논리 전문가를 반복 복제(최대 부하/복제수 최소화)해 물리 전문가 슬롯을 채운다 (`redundant-expert-replication`)

- 분류: `parallelism-model`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/EPLB](../../analyses/deepseek-ai__EPLB.md)

- 근거: [eplb.py · replicate_experts](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py)
- 학습에 쓰는 법: MoE 학습·추론에서 핫 전문가가 있는 GPU가 전체 스텝을 붙잡는 꼬리 지연을 줄인다. 여러 개체를 GPU에 나눌 때(시뮬 환경 샤딩 등)도 같은 복제+포장 구조가 쓰인다.
- 함정: 부하 예측(이동평균 등)은 범위 밖 — 통계가 틀리면 복제가 오히려 낭비.
- 함정: 복제본은 가중치 메모리를 추가로 쓴다(V3 추론은 GPU당 1~4개 수준).

```
for i in range(num_log, num_phy):
    redundant_indices = (weight / logcnt).max(dim=-1).indices
    phy2log[:, i] = redundant_indices
    rank[:, i] = logcnt[arangen, redundant_indices]
    logcnt[arangen, redundant_indices] += 1
```

