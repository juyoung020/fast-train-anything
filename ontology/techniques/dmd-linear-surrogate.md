# 시뮬 데이터에서 DMD 행렬(x' ≈ A[x;u]) 을 의사역행렬로 적합해 선형 대리모델로 대체 (`dmd-linear-surrogate`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [nasa/progpy](../../analyses/nasa__progpy.md)

- 근거: [src/progpy/data_models/dmd.py · from_data (dmd_matrix = np.dot(xprime_mat, np.linalg.pinv(x_mat))), from_model](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/data_models/dmd.py)
- 학습에 쓰는 법: 비싼 물리 모델을 선형 대리모델로 바꿔 대량 MC·RL 롤아웃.
- 함정: 비선형 이벤트 근처에서 정확도 저하 가능(추정).

