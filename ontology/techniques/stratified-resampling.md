# 층화 재표집 (`stratified-resampling`)

- 분류: `algo-selection`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/resampler_rngs.py · stratified](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/resampler_rngs.py)
- 학습에 쓰는 법: 우선순위 리플레이·PBT 선택에서 분산이 작은 재표집

```
def stratified(mcmc_kernel, N):
    return 1 / N * (np.arange(N) + mcmc_kernel.rng.uniform(0, 1, N))
```

