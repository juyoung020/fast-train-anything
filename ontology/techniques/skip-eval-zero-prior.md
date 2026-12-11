# 사전확률 0 인 후보는 모델 평가 생략 (`skip-eval-zero-prior`)

- 분류: `divergence`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/mcmc/vector_mcmc.py · VectorMCMC._eval_log_like_if_prior_nonzero](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py)
- 학습에 쓰는 법: 비싼 시뮬 평가 전에 값싼 타당성 검사(경계·제약)로 후보를 걸러 평가 횟수 절감
- 함정: 남은 행만 압축해 평가하므로 배치 크기가 매번 바뀜 — jit 백엔드라면 재컴파일 유발(추정)

```
pos_rows = self._row_has_nonzero_prior_probability(log_priors)
log_likes = np.zeros((log_priors.shape[0], 1))
if inputs[pos_rows].size != 0:
    log_likes[pos_rows] = self.evaluate_log_likelihood(inputs[pos_rows])
```

