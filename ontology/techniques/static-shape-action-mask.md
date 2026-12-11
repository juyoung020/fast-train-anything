# 가변 길이 조합 문제를 최대 크기 고정 배열 + 불리언 행동 마스크로 표현(.at[].set 갱신) (`static-shape-action-mask`)

- 분류: `divergence`
- 병목: `branch-divergence`, `recompilation`
- 사용 저장소: 1개

## 사례

### [instadeepai/jumanji](../../analyses/instadeepai__jumanji.md)

- 근거: [jumanji/environments/routing/tsp/env.py · TSP._update_state (visited_mask.at[action].set(True)), observe (action_mask=~state.visited_mask)](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/environments/routing/tsp/env.py)
- 학습에 쓰는 법: 개체·후보 수가 변하는 환경은 최대 크기 버퍼 + 유효 마스크로 정적 형상을 유지해 jit 재컴파일과 분기를 없앤다

```
visited_mask=state.visited_mask.at[action].set(True),
trajectory=state.trajectory.at[state.num_visited].set(action),
action_mask=~state.visited_mask,
```

