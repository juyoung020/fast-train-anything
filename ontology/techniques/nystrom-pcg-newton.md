# NNCG — 랜덤 Nyström 근사 헤시안 전처리 CG 로 뉴턴 방향 + Armijo 선탐색 (`nystrom-pcg-newton`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- 근거: [deepxde/optimizers/pytorch/nncg.py · _nystrom_pcg / _apply_nys_precond_inv / _armijo](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/optimizers/pytorch/nncg.py)
- 학습에 쓰는 법: PINN 처럼 손실 지형이 나쁜 조건수일 때 저랭크 Nyström 전처리로 2차 방법을 현실적인 비용에 쓴다.
- 함정: 헤시안-벡터곱(torch.func.vmap) 반복 필요 — 파라미터 수 큰 망에서 메모리 부담

```
def _apply_nys_precond_inv(U, S_mu_inv, mu, lambd_r, x):
    z = U.T @ x
    z = (lambd_r + mu) * (U @ (S_mu_inv * z)) + (x - U @ z)
```

