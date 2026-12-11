# 다항 손실 가중 자동화(ReLoBRaLo·SoftAdapt·LR annealing·증강 라그랑주·PCGrad) (`relative-loss-balancing`)

- 분류: `training-loop`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/loss_balancer.py · ReLoBRaLo.step](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/loss_balancer.py), [pinneapple_neural/trainer/multiadam.py · MultiAdam](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/multiadam.py)
- 학습에 쓰는 법: RL의 정책·가치·엔트로피·보조 손실 가중을 추가 역전파 없이 상대 감소율로 자동 조정.
- 함정: ReLoBRaLo는 갱신마다 손실별 .item() 호출 → GPU 동기화, update_every로 빈도 조절
- 함정: PCGrad는 손실별 역전파가 필요해 비쌈(문서 명시)

```
rho = l_cur / self._L0[name]
self._rho_ema[name] = self.alpha * self._rho_ema[name] + (1.0 - self.alpha) * rho
w = n * e / sum_exp   # temperature softmax over rho_ema
```

