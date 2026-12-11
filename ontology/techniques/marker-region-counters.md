# 코드 구간 마커(LIKWID_MARKER_START/STOP)로 관심 구간만 카운터 측정 (`marker-region-counters`)

- 분류: `diagnose`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/likwid](../../analyses/RRZE-HPC__likwid.md)

- 근거: [src/libperfctr.c · likwid_markerStartRegion, likwid_markerStopRegion](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/src/libperfctr.c)
- 학습에 쓰는 법: 학습 루프 중 환경 스텝 구간만 감싸 카운터를 본다
- 함정: 구간이 너무 짧으면 카운터 읽기 비용이 지배

