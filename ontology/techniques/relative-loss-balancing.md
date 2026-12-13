# Automatic multi-term loss weighting (ReLoBRaLo, SoftAdapt, LR annealing, augmented Lagrangian, PCGrad) (`relative-loss-balancing`)

- Category: `training-loop`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Automated weighting of multiple losses (ReLoBRaLo, SoftAdapt, LR annealing, augmented Lagrangian, PCGrad)

## Cases

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [pinneapple_neural/trainer/loss_balancer.py · ReLoBRaLo.step](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/loss_balancer.py), [pinneapple_neural/trainer/multiadam.py · MultiAdam](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/multiadam.py)
- Use in training: Automatically adjust RL policy, value, entropy and auxiliary loss weights by relative decrease rate without extra backward passes.
- Pitfalls: ReLoBRaLo calls .item() per loss on every update -> GPU sync, control frequency with update_every
- Pitfalls: PCGrad needs a backward pass per loss so it is expensive (stated in docs)

```
rho = l_cur / self._L0[name]
self._rho_ema[name] = self.alpha * self._rho_ema[name] + (1.0 - self.alpha) * rho
w = n * e / sum_exp   # temperature softmax over rho_ema
```

