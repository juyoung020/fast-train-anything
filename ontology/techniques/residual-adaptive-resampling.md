# 잔차 큰 점은 남기고 나머지는 새로 뽑는 R3 콜로케이션 재표본(개수 고정) (`residual-adaptive-resampling`)

- 분류: `training-loop`
- 병목: `iteration-count`, `sample-efficiency`
- 사용 저장소: 3개

다른 이름: 잔차 기반 적응 샘플링(RAR) + 주기적 콜로케이션 재샘플(PDEPointResampler) / 잔차 제곱 비례 확률 + 균등 혼합으로 배치점 재표집(RAR) / 잔차 큰 점은 남기고 나머지는 새로 뽑는 R3 콜로케이션 재표본(개수 고정)

## 사례

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- 근거: [pina/_src/callback/refinement/r3_refinement.py · R3Refinement.sample](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/callback/refinement/r3_refinement.py)
- 학습에 쓰는 법: 학습 초기조건·시나리오 풀을 손실(실패율) 큰 것은 유지하고 나머지는 새로 뽑는 커리큘럼에 그대로
- 함정: 점 개수를 초기 개체 수로 고정해 메모리·배치 모양 유지(재컴파일·재할당 방지)
- 함정: sample_every 에폭마다 잔차 전체 평가 비용

```
mask = (residuals >= residuals.mean()).flatten()
high_residual_pts = current_points[mask]
num_new_pts = max(num_old_points - len(high_residual_pts), 0)
samples = domain.sample(num_new_pts, "random").to(device)
```

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/collocation.py · AdaptiveCollocationSampler._resample](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/collocation.py)
- 효과: claim: can halve the number of epochs needed to reach a target accuracy (문헌 인용); source: pinneapple_neural/trainer/collocation.py; conditions: 날카로운 기울기 문제
- 학습에 쓰는 법: RL 초기조건·커리큘럼 풀에서 TD 오차/실패율 비례 + 균등 혼합 표집(우선순위 재표집과 같은 구조).
- 함정: 균등 성분(1-α)이 없으면 한 점으로 붕괴
- 함정: 표집이 NumPy(호스트)에서 이뤄져 GPU 학습 시 잔차를 호스트로 복사(추정)

```
p_i = α · r_i² / Σ r_j²  +  (1-α) / N_pool
idx_res = np.random.choice(self._n_pool, size=n_res, replace=False, p=p)
remaining = np.setdiff1d(np.arange(self._n_pool), idx_res, assume_unique=True)
```

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- 근거: [deepxde/callbacks.py · PDEPointResampler](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/callbacks.py), [README.md · residual-based adaptive sampling](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/README.md)
- 학습에 쓰는 법: 오차가 큰 영역(상태 공간)에 샘플을 더 배치해 같은 스텝 수로 정확도를 올린다 — RL 의 우선순위 리셋 분포와 같은 발상.
- 함정: 재샘플 주기가 짧으면 L-BFGS 같은 결정론 최적화기의 상태와 충돌(추정)

