# 보상 항을 사전 할당 [N, terms] 버퍼에 out= 로 쓰고 sum(out=)·add_(alpha=dt) 로 할당 없는 합산, 가중치 0 항은 건너뜀 (`preallocated-out-reductions`)

- 분류: `memory-layout`
- 병목: `launch-overhead`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- 근거: [source/isaaclab/isaaclab/managers/reward_manager.py · RewardManager.compute](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/managers/reward_manager.py)
- 학습에 쓰는 법: 보상·관측 매니저가 매 스텝 새 텐서를 만들지 않게 out= 와 in-place 를 쓴다
- 함정: 항마다 작은 커널이 여럿 — 항이 많으면 융합(jit/compile)이 더 이득(추정)

```
if term_cfg.weight == 0.0: self._step_reward[:, term_idx] = 0.0; continue
torch.mul(value, term_cfg.weight, out=step_reward)
torch.sum(self._step_reward, dim=1, out=self._reward_buf).mul_(dt)
self._episode_sum_buf.add_(self._step_reward, alpha=dt)
```

