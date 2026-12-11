# 비지배 정렬·하이퍼볼륨을 C 라이브러리(moocore)에 위임, 한도 밖만 자체 구현 (`delegate-to-native-library`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/util/nds/non_dominated_sorting.py · NonDominatedSorting.do](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/util/nds/non_dominated_sorting.py), [pymoo/indicators/hv/__init__.py · from moocore import hypervolume](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/indicators/hv/__init__.py)
- 학습에 쓰는 법: 다목적 HPO·리그 평가에서 파레토 순위·HV 는 검증된 네이티브 라이브러리를 쓰고 직접 짜지 않는다.
- 함정: 사용자 정의 dominator 가 있으면 네이티브 경로를 못 씀

```
# moocore's native functions support at most 255 objectives (the range of its
# C dimension type); beyond that pymoo falls back to its own implementation
elif self.dominator is None and F.shape[1] <= MOOCORE_MAX_OBJECTIVES:
    ranks = pareto_rank(F_sort)
```

