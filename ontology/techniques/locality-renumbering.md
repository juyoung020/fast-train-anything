# 요소를 Morton 순서 등으로 재번호해 메모리 지역성 확보, 기존보다 margin 이상 좋을 때만 채택 (`locality-renumbering`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/partitioners/renumber.py · ElementRenumberer._morton_order](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/partitioners/renumber.py)
- 학습에 쓰는 법: 여러 개체가 이웃을 참조하는 다중 에이전트·격자 시뮬은 공간 순서로 정렬해 coalescing을 높인다

```
def __init__(self, codec, grpsz=32, linesz=16, blksz=256, margin=0.05):
    # Fraction by which a new ordering must beat the native ordering
```

