# 필요한 개수만큼 순위가 매겨지면 정렬 중단(n_stop_if_ranked, n_fronts) (`early-stop-partial-sort`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/util/nds/non_dominated_sorting.py · NonDominatedSorting.do](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/util/nds/non_dominated_sorting.py)
- 학습에 쓰는 법: 생존 선택처럼 상위 k 개만 필요하면 전체 정렬 대신 부분 정렬로 멈춘다.

```
if n_stop_if_ranked is not None and n_ranked >= n_stop_if_ranked:
    break
```

