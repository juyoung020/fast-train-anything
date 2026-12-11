# 핫 측정은 목표 시간에 맞게 배치 반복 수를 예측·증가시켜 타이머 해상도 문제 제거 (`hot-batch-size-prediction`)

- 분류: `measurement`
- 병목: `launch-overhead`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- 근거: [nvbench/detail/measure_hot.cu · predict_batch_size, grow_batch_size](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_hot.cu)
- 학습에 쓰는 법: 아주 짧은 커널은 여러 번 묶어 재고 반복 수로 나눈다
- 함정: 콜드 샘플 수만큼 핫 최소 샘플 수를 올림(콜드가 이미 수렴한 경우)

