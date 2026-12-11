# 생산자-소비자·형제 노드 융합을 절약되는 메모리 접근 바이트 점수 순으로 탐욕 결합 (`fusion-by-saved-bytes`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/scheduler.py · Scheduler.fuse_nodes_once / Scheduler.score_fusion_memory](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/scheduler.py), [torch/_inductor/config.py · max_fusion_size / score_fusion_memory_threshold](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- 학습에 쓰는 법: 보상·관측·정규화 같은 원소별 연산 사슬은 torch.compile 에 맡기면 한 커널로 묶여 HBM 왕복이 줄어든다. 직접 짤 때도 '공유 버퍼 바이트'로 융합 우선순위를 정한다
- 함정: max_fusion_size=64 노드 상한, 공유 데이터 점수가 score_fusion_memory_threshold(10) 미만이면 형제 융합을 막음 — 무조건 융합은 레지스터 압력·재계산을 늘린다
- 함정: fusion_prevent_too_many_reads_and_writes 로 융합 뒤 고유 입출력 버퍼 수가 임계를 넘으면 거부(커널 인자·레지스터 폭증 방지)

```
The first term in our fusion score that estimates number of saved
memory operations.
1. If nodes share exact memory deps (same buffer + same indexing), return
   the sum of shared dep sizes (original behavior).
2. ... same-buffer reads with different indexing ...
   High overlap (>50%) suggests good cache locality benefit from fusion
```

