# 관측을 에이전트 기준 좌표계(위치·heading 상대값)로 변환 (`relative-coordinates`)

- 분류: `precision`
- 병목: `numerical-drift`
- 사용 저장소: 3개

다른 이름: big_space 격자 셀(100 m) + 셀 내부 국소 좌표로 큰 월드 정밀도 유지 / 격자를 단위 상자로 정규화 후 계산, 끝에 되돌림 / 관측을 에이전트 기준 좌표계(위치·heading 상대값)로 변환

## 사례

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- 근거: [src/knn.hpp · relativeObservation](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/knn.hpp)
- 학습에 쓰는 법: 지도 절대좌표(수 km) 대신 상대좌표로 fp32 정밀도·정책 일반화

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- 근거: [src/common/scalem.c · MMG5_boundingBox / MMG5_scale_meshAndSol](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/scalem.c), [src/mmg3d/libmmg3d.c · MMG5_unscaleMesh](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c)
- 학습에 쓰는 법: 상태·관측을 고정 상자로 정규화해 FP32 에서도 허용오차·비교 연산이 일관되게
- 함정: 크기 지도(metric)·허용오차도 같은 배율로 바꿔야 함(scalem.c 가 함께 처리)

```
*dd = 1.0 / mesh->info.delta;
for (k=1; k<=mesh->np; k++) { ... ppt->c[i] = dd * (ppt->c[i] - mesh->info.min[i]); }
```

### [wesfly/kestrel](../../analyses/wesfly__kestrel.md)

- 근거: [src/big_space_compatibility.rs · CELL_SIZE / sync_to_avian / sync_from_avian](https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/src/big_space_compatibility.rs)
- 학습에 쓰는 법: 넓은 공역 시뮬을 fp32 로 돌릴 때 큰 절대좌표 대신 셀+국소 좌표로 정밀도 손실을 막는다.
- 함정: 물리 엔진과 격자 좌표를 매 FixedPostUpdate 마다 양방향 동기화

```
pub const CELL_SIZE: f64 = 100.0;
```

