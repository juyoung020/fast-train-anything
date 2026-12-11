# 같은 커널을 모델 예측과 실측 벤치(likwid perfctr)로 함께 돌려 모델 오차 확인 (`staticcheck-model-vs-measurement`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/kerncraft](../../analyses/RRZE-HPC__kerncraft.md)

- 근거: [kerncraft/models/benchmark.py · Benchmark.analyze](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/benchmark.py)
- 학습에 쓰는 법: 최적화 전에 이론 상한을 계산하고, 실측이 상한의 몇 %인지로 남은 여지를 판단

