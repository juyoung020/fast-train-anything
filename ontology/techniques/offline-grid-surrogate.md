# 비싼 해석을 격자에서 미리 돌려 보간 대리모델로 대체 (`offline-grid-surrogate`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py · train_model](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py), [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/build_VLM_surrogates.py · build_surrogate](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/build_VLM_surrogates.py), [RCAIDE/Library/Mission/Common/Pre_Process/aerodynamics.py · aerodynamics](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Mission/Common/Pre_Process/aerodynamics.py)
- 학습에 쓰는 법: 공력·추진 같은 비싼 하위 모델을 학습 전 한 번 격자로 표로 만들어 환경 스텝에서는 조회만 한다
- 함정: 격자가 받음각 7개 x 마하 11개로 성김, 아음속·초음속을 따로 학습하고 천음속은 따로 이어 붙임
- 함정: fill_value=None 이라 격자 밖은 선형 외삽
- 함정: 대리모델·와류 분포를 이전 구간 것과 공유해 구간마다 재학습하지 않음

```
AoAs  = np.atleast_2d(np.tile(AoA,len_Mach).T.flatten()).T
Machs = np.atleast_2d(np.repeat(Mach,len_AoA)).T
...
surrogates.Clift_alpha = RegularGridInterpolator((AoA_data, mach_data), training.Clift_alpha,
                             method='linear', bounds_error=False, fill_value=None)
```

