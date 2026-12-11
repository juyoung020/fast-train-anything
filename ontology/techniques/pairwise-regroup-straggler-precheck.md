# 학습 전 노드를 짝지어 DDP 과제 실행 → 느린 노드를 빠른 노드와 다시 짝지어 2회 모두 느린 노드를 straggler 로 판정 (`pairwise-regroup-straggler-precheck`)

- 분류: `diagnose`
- 병목: `straggler`
- 사용 저장소: 1개

## 사례

### [intelligent-machine-learning/dlrover](../../analyses/intelligent-machine-learning__dlrover.md)

- 근거: [docs/design/straggler-detection.md · Straggler Detection with Automatic Group](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/design/straggler-detection.md), [docs/design/training-pre-check.md · pre-check](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/design/training-pre-check.md)
- 학습에 쓰는 법: 수작업 이분 탐색 없이 2라운드로 느린 노드를 찾아 학습 전에 뺀다.

```
1회: [{0,1},{2,3},{4,5}] → 시간 정렬
2회: [{0,5},{1,4},{2,3}] (느린+빠른 짝)
t_i = min(t_i0, t_i1);  t5 >> max(나머지) 이면 5 가 straggler
```

