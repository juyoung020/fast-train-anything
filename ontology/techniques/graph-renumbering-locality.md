# SCOTCH k-분할로 정점 재번호화(캐시 지역성) (`graph-renumbering-locality`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- 근거: [src/common/librnbg.c · MMG5_kPartBoxCompute](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/librnbg.c), [src/mmg3d/libmmg3d.c · MMG5_scotchCall (적응 전·후 두 번)](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c)
- 학습에 쓰는 법: 그래프·격자·입자 데이터를 이웃끼리 가까운 인덱스로 재정렬해 gather 접근을 연속화
- 함정: USE_SCOTCH 빌드 옵션일 때만, 없으면 경고만(MMG5_warnScotch)

