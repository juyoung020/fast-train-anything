# 작은 모델은 CPU 가 가장 빠르다며 장치 기본값을 CPU 로(NNODELY_DEVICE=gpu 로 전환) (`cpu-default-small-models`)

- 분류: `algo-selection`
- 병목: `launch-overhead`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [tonegas/nnodely](../../analyses/tonegas__nnodely.md)

- 근거: [README.md · nnodely computes on the CPU, where its small models run fastest](https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/README.md)
- 학습에 쓰는 법: 파라미터 수천 개 수준 모델·소배치 학습은 GPU 커널 실행·전송 오버헤드가 지배하므로 CPU 와 비교 측정 후 선택.
- 함정: 수치 근거는 저장소에 없음

