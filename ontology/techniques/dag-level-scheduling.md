# 블록 그래프를 비순환 레벨(깊이)과 대수 루프로 분해해 한 번의 순서 평가 (`dag-level-scheduling`)

- 분류: `integrator-solver`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [pathsim/pathsim](../../analyses/pathsim__pathsim.md)

- 근거: [src/pathsim/utils/graph.py · Graph._assemble / Graph.depth](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/utils/graph.py)
- 학습에 쓰는 법: 모듈형 시뮬(센서→제어→플랜트)의 평가 순서를 미리 위상정렬해 매 스텝 반복 수렴을 없앤다.
- 함정: 루프가 없으면 고정점 반복 없이 레벨 순서 1회 평가로 끝남 - 루프 유무가 비용을 좌우

```
Analyzes the graph structure to separate acyclic (DAG) and cyclic (loop)
components. Computes depths for all blocks and organizes them into levels
```

