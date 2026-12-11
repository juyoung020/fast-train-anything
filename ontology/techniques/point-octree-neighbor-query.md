# 점 옥트리로 삽입 후보 근접 거리 검사 (`point-octree-neighbor-query`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- 근거: [src/mmg3d/PRoctree_3d.c · MMG3D_PROctreein_iso / MMG3D_getListSquare / MMG3D_movePROctree](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/PRoctree_3d.c)
- 학습에 쓰는 법: 개체 근접 질의(충돌·센서 범위)를 전수 O(N²) 대신 공간 트리로
- 함정: 점 이동 시 트리 갱신 필요(MMG3D_movePROctree)

