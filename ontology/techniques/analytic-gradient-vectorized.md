# 불확실성 기울기를 해석식 + einsum 으로 질의점 일괄 계산 (`analytic-gradient-vectorized`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DLR-RM/CAPOF](../../analyses/DLR-RM__CAPOF.md)

- 근거: [capof/gp_scikit.py · epistemic_gradient](https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/capof/gp_scikit.py)
- 학습에 쓰는 법: 정책의 보조 항(불확실성 회피 등) 기울기는 자동미분 대신 해석식을 배치로 계산해 실시간 제어 주기를 맞춘다.
- 함정: RBF 커널만 구현

```
weighted_diff = K_trans[:, :, None] * (X[:, None, :] - self.X_train_[None, :, :])
K_grad = -np.einsum("ij,njt->nit", np.diag(length_scale ** (-2)), weighted_diff.transpose(0, 2, 1))
epistemic_grad = -2 * K_grad @ beta
```

