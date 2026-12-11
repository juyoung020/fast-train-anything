# 격자를 단위 상자로 정규화 후 계산, 끝에 되돌림 (`relative-coordinates`)

- 분류: `precision`
- 병목: `numerical-drift`
- 사용 저장소: 1개

## 사례

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- 근거: [src/common/scalem.c · MMG5_boundingBox / MMG5_scale_meshAndSol](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/scalem.c), [src/mmg3d/libmmg3d.c · MMG5_unscaleMesh](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c)
- 학습에 쓰는 법: 상태·관측을 고정 상자로 정규화해 FP32 에서도 허용오차·비교 연산이 일관되게
- 함정: 크기 지도(metric)·허용오차도 같은 배율로 바꿔야 함(scalem.c 가 함께 처리)

```
*dd = 1.0 / mesh->info.delta;
for (k=1; k<=mesh->np; k++) { ... ppt->c[i] = dd * (ppt->c[i] - mesh->info.min[i]); }
```

