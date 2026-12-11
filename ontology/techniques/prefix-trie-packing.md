# 공통 접두사를 가진 롤아웃들을 트라이로 접어 공유 토큰은 한 번만 순전파(트리 어텐션) (`prefix-trie-packing`)

- 분류: `scheduling-batching`
- 병목: `activation-memory`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [trl/trainer/async_grpo_trainer.py · TreeRow](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py), [trl/trainer/async_grpo_trainer.py · tree_attention](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py)
- 학습에 쓰는 법: GRPO 그룹(같은 프롬프트 G개 응답)·다회 대화 롤아웃에서 프롬프트 순전파를 G배 줄인다
- 함정: 노드 키를 (토큰, 다음 토큰)으로 해야 노드마다 다음 토큰 레이블이 하나 — 분기당 토큰 1개 추가 비용
- 함정: 토큰 예산은 원시가 아닌 고유 토큰 기준, 같은 group_id 는 같은 행으로 보냄

```
One DP rank's forward: its samples folded into a prefix trie, so a token shared by several samples is forwarded
once. ... the decoder's per-token work drops by the packing ratio (raw tokens ÷ unique tokens).
A node is keyed on its token *and* the next one, so samples share a token only when they also agree on what follows
```

