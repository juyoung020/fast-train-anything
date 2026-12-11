# 호환되는 다중 레이놀즈 수 폴라를 하나의 (N_re*N_alpha, 25) 행렬로 묶어 단일 GEMM 배치 추론 후 슬라이스 분배 (`multi-re-vectorized-surrogate-batch`)

- 분류: `vectorization`
- 병목: `memory-bandwidth`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- 근거: [airfoileditor/model/nf_driver.py · Neuralfoil_Evaluator.get_polar_data_sets](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py), [airfoileditor/model/nf_driver.py · Neuralfoil_Evaluator.t1_batch_key](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py)
- 학습에 쓰는 법: 다수의 조건(Re, Mach, 받음각 등) 스윕을 파이썬 루프 대신 단일 행렬곱 배치로 평탄화해 BLAS 활용률을 극대화한다.
- 함정: 레이놀즈 수 외 설정(ncrit, 플랩, 천이 위치 등)이 다르면 t1_batch_key로 배치 그룹을 분리해야 함

```
alpha_batch = np.tile(alpha_arr, len(metas))
re_batch = np.repeat(re_values, n_points)
predict = get_aero_from_kulfan_parameters(..., alpha=alpha_batch, Re=re_batch, ...)
```

