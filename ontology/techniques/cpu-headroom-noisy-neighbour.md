# 데이터 로딩 CPU 사용률을 40% 이하로 유지 — CPU 가 바쁘면 GPU 커널 실행이 늦어져 학습이 느려짐 (`cpu-headroom-noisy-neighbour`)

- 분류: `diagnose`
- 병목: `gpu-idle`, `launch-overhead`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- 근거: [docs/source/optimization_guide/noisy_neighbour.rst · Noisy Neighbour](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_guide/noisy_neighbour.rst)
- 학습에 쓰는 법: env·로더 워커 수를 코어 수만큼 늘리지 말고 학습 프로세스의 커널 실행용 CPU 여유를 남긴다

```
This turned out to be an anti-pattern.
We now recommend keeping CPU utilization at a maximum of 40% for efficient training.
```

