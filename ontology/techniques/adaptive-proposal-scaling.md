# 수락률에 따라 제안 공분산 자동 조정 (`adaptive-proposal-scaling`)

- 분류: `convergence-control`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/mcmc/vector_mcmc.py · VectorMCMC.smc_metropolis](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py), [smcpy/smc/mutator.py · Mutator.mutate (입자 가중 공분산으로 제안)](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/mutator.py)
- 학습에 쓰는 법: 진화 전략·탐색 노이즈 폭을 수락/개선 비율로 자동 조정(1/5 규칙과 같은 계열)
- 함정: 공분산이 PSD 가 아니면 고유값 0 으로 잘라 재구성(_ensure_psd_cov_and_do_chol_decomp)

```
if num_accepted < inputs.shape[0] * 0.3: cov = cov * 1 / 5
if num_accepted > inputs.shape[0] * 0.7: cov = cov * 2
```

