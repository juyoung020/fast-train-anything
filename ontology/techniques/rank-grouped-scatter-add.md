# 반복 인덱스 금지 DSL에서 같은 위치 항목을 순위별로 묶어 몇 번의 set으로 조립 (`rank-grouped-scatter-add`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LSDOlab/aframe](../../analyses/LSDOlab__aframe.md)

- 근거: [aframe/core/frame.py · _scatter_add](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/frame.py)
- 학습에 쓰는 법: 미분 가능 프레임워크에서 원자적 scatter-add가 없을 때 그래프 노드 수를 최대 중복도로 제한하는 조립 방식.
- 함정: set 호출 수가 한 위치에 겹치는 최대 항목 수(노드 연결도)만큼

```
unique, first, inverse = np.unique(positions[order], return_index=True, return_inverse=True)
rank = np.arange(order.size) - first[inverse]
for r in range(1, rank.max() + 1):
    out = out.set(csdl.slice[at], out[at] + values[order[rank == r].tolist()])
```

