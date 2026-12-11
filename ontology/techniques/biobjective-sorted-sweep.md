# 2목적은 사전식 정렬 후 두 번째 목적 최소값 스윕으로 전선 배정 (`biobjective-sorted-sweep`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/functions/standard/non_dominated_sorting.py · _fast_biobjective_nondominated_sort](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/standard/non_dominated_sorting.py)
- 학습에 쓰는 법: 목적이 2개뿐이면 일반 O(MN²) 정렬 대신 정렬 기반 스윕을 쓴다.
- 함정: 첫 목적 동률은 두 번째 목적 오름차순이어야 함(주석)
- 함정: 추정: 문서는 O(N log N) 이라 하나 전선마다 전체를 다시 훑어 전선 수 K 에 대해 O(N·K)
- 함정: 추정: 완전히 같은 점 둘은 >= 비교로 서로 다른 전선에 배정됨

```
sorted_indices = np.lexsort((F[:, 1], F[:, 0]))
...
if sorted_F[i, 1] >= min_second_obj:
    is_dominated = True
```

