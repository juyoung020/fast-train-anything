# 요소를 Morton 순서 등으로 재번호해 메모리 지역성 확보, 기존보다 margin 이상 좋을 때만 채택 (`locality-renumbering`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 3개

다른 이름: SCOTCH k-분할로 정점 재번호화(캐시 지역성) / 셀 번호를 RCM 또는 Morton 순으로 재정렬, 이웃 평균 인덱스 거리 10 % 이상 줄 때만 적용 / 요소를 Morton 순서 등으로 재번호해 메모리 지역성 확보, 기존보다 margin 이상 좋을 때만 채택

## 사례

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- 근거: [src/common/librnbg.c · MMG5_kPartBoxCompute](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/librnbg.c), [src/mmg3d/libmmg3d.c · MMG5_scotchCall (적응 전·후 두 번)](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c)
- 학습에 쓰는 법: 그래프·격자·입자 데이터를 이웃끼리 가까운 인덱스로 재정렬해 gather 접근을 연속화
- 함정: USE_SCOTCH 빌드 옵션일 때만, 없으면 경고만(MMG5_warnScotch)

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/partitioners/renumber.py · ElementRenumberer._morton_order](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/partitioners/renumber.py)
- 학습에 쓰는 법: 여러 개체가 이웃을 참조하는 다중 에이전트·격자 시뮬은 공간 순서로 정렬해 coalescing을 높인다

```
def __init__(self, codec, grpsz=32, linesz=16, blksz=256, margin=0.05):
    # Fraction by which a new ordering must beat the native ordering
```

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- 근거: [src/Mesh/Mesh_2_reorder.jl · reorder_mesh!(mesh; method=:rcm | :morton)](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Mesh/Mesh_2_reorder.jl)
- 학습에 쓰는 법: 개체(입자·셀·에이전트) 배열을 공간 이웃이 메모리에서도 가깝도록 정렬해 캐시·병합 접근을 높인다.
- 함정: 직렬 메시만, adapt·distribute 전에 호출. 출력 필드도 새 순서

```
# The mesh is left unchanged unless the new order shortens the mean index distance
# between neighbouring cells by at least 10%.
```

