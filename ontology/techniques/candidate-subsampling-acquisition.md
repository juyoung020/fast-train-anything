# SMBO 획득함수는 전체 격자 대신 표본 후보(기본 random 1,000,000, max_sample_size)에서만 최대화 (`candidate-subsampling-acquisition`)

- 분류: `surrogate-optimization`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [src/gradient_free_optimizers/optimizers/smb_opt/smbo.py · SMBO.__init__ (sampling, max_sample_size)](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/optimizers/smb_opt/smbo.py)
- 학습에 쓰는 법: 고차원 HPO 에서 획득함수 최대화를 후보 부분표본으로 제한해 제안 비용을 고정한다.
- 함정: 후보 수가 크면 대리모델 예측 비용이 반복마다 지배(추정)

```
max_sample_size : int, default=10000000
    Maximum number of positions to consider for sampling.
self.sampling = sampling if sampling is not None else {"random": 1000000}
```

