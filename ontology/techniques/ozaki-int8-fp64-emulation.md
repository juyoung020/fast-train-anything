# Ozaki-I — FP64 행렬을 행/열 지수 정렬 후 INT8 조각으로 나눠 INT8 텐서코어 곱 + 오차 없는 변환으로 FP64 복원 (`ozaki-int8-fp64-emulation`)

- 분류: `precision`
- 병목: `fp64-throughput`
- 사용 저장소: 1개

## 사례

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- 근거: [tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.01-UnfusedEmulation.ipynb · Slicing / Slice Multiplication / Error-free transformation](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.01-UnfusedEmulation.ipynb), [tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.03-FusedEmulation.ipynb · 완전 융합판](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.03-FusedEmulation.ipynb)
- 학습에 쓰는 법: FP64가 약한 소비자 GPU에서 FP64 정확도가 필요한 시뮬 선형대수(강성 행렬 등)를 INT8 텐서코어로
- 함정: 하위 조각 곱 일부를 생략하는 최적화는 정확도 영향 — cuBLAS는 ADP로 필요 조각 수를 자동 판단(arXiv 2511.13778)
- 함정: 슬라이싱은 FP64 연산 대신 비트 연산으로
- 함정: 비융합(IGEMM+에필로그) → 부분 융합 → 완전 융합(cuBLASDx) 순서로 HBM 왕복 제거

