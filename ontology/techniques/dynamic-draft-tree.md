# 깊이마다 누적 로그확률 상위 top_k 가지만 확장하고, 마지막에 전체 후보 중 상위 total_tokens 개만 남겨 트리 어텐션 마스크로 한 번에 검증 (`dynamic-draft-tree`)

- 분류: `speculative-decoding`
- 병목: `compute-bound`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [SafeAILab/EAGLE](../../analyses/SafeAILab__EAGLE.md)

- 근거: [eagle/model/cnets.py · Model.topK_genrate](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/cnets.py), [eagle/model/utils.py · tree_decoding, evaluate_posterior](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py)
- 효과: claim: EAGLE-2 일반 디코딩 대비 4배, EAGLE-1 대비 1.4배; source: README.md; conditions: Vicuna 13B
- 학습에 쓰는 법: 검증 한 번에 여러 후보 경로를 넣어 수락 길이 기대값을 키운다 — 큰 배치 학습형 롤아웃에서는 효과가 줄어드는지 측정
- 함정: 수락 길이는 cumprod(posterior_mask) 합의 최대 — 가장 긴 수락 경로 하나만 채택
- 함정: total_tokens(기본 63)·depth(5)·top_k(8)가 GPU 여유 계산량과 맞아야 한다(배치가 크면 이득 감소)

```
cu_scores = topk_p + scores[:, None]
topk_cs = torch.topk(cu_scores.view(-1), top_k, dim=-1)
...
tree_mask = torch.cat((tree_mask[:, :, out_ids], self.tree_mask_init), dim=3)
...
top_scores = torch.topk(scores_list, total_tokens, dim=-1)
```

