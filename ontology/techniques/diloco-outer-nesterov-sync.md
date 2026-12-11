# DiLoCo: 복제본별 내부 스텝 여러 번 후 바깥 Nesterov SGD 로 동기화(DCN 통신 빈도 감소) (`diloco-outer-nesterov-sync`)

- 분류: `parallelism-data`
- 병목: `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/src/maxtext/trainers/diloco/diloco.py · build_diloco_state outer sgd nesterov](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/src/maxtext/trainers/diloco/diloco.py)
- 학습에 쓰는 법: 느린 망으로 연결된 클러스터 학습

