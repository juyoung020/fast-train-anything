# 무게 내림차순 정렬 후 '아직 자리가 남은 가장 가벼운 팩'에 넣는 개수 고정 탐욕 포장(LPT)으로 그룹→노드, 복제본→GPU 배치 (`greedy-balanced-bin-packing`)

- 분류: `problem-structure`
- 병목: `communication`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/EPLB](../../analyses/deepseek-ai__EPLB.md)

- 근거: [eplb.py · balanced_packing / rebalance_experts_hierarchical (Step 1~3)](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py)
- 학습에 쓰는 법: 작업량이 다른 조각(전문가, 환경 배치, 시퀀스)을 장치에 나눌 때 기본 해법. 계층(노드 먼저, 장치 나중)으로 하면 느린 링크 트래픽이 준다.
- 함정: 파이썬 이중 루프라 층·전문가가 많으면 CPU 시간이 든다(재배치 주기가 길어 허용).
- 함정: 계층 정책은 num_groups % num_nodes == 0 일 때만 — 같은 그룹 전문가를 같은 노드에 둬 노드 간 트래픽을 줄이는 것이 목적.

```
indices = weight.float().sort(-1, descending=True).indices.cpu()
for group in indices[i]:
    pack = min((i for i in range(num_packs) if pack_items[i] < groups_per_pack),
               key=pack_weights.__getitem__)
```

