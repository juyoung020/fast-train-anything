# 전문가를 그룹(노드)으로 묶어 그룹 점수(상위2 합)로 상위 topk_groups 그룹만 남기고 그 안에서 top-k (`node-limited-group-routing`)

- 분류: `parallelism-model`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

다른 이름: 전문가를 그룹(노드)으로 묶어 그룹 점수(상위2 합)로 상위 topk_groups 그룹만 남기고 그 안에서 top-k — 토큰이 가는 노드 수 상한(V3 학습 M=4)

## 사례

### [deepseek-ai/DeepSeek-V3](../../analyses/deepseek-ai__DeepSeek-V3.md)

- 근거: [inference/model.py · Gate.forward](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)
- 효과: claim: 토큰당 최대 4노드, 노드당 평균 3.2 전문가 → 같은 통신비로 13 전문가까지; source: https://arxiv.org/abs/2412.19437; conditions: IB 50GB/s vs NVLink 160GB/s
- 학습에 쓰는 법: 느린 링크(IB) 트래픽을 라우팅 단계에서 상한.

```
group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)
indices = group_scores.topk(self.topk_groups, dim=-1)[1]
mask = scores.new_ones(x.size(0), self.n_groups, dtype=bool).scatter_(1, indices, False)
```

