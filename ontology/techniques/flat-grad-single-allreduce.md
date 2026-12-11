# 모든 파라미터 기울기를 하나의 평탄 버퍼로 cat 해 all_reduce 1회 (`flat-grad-single-allreduce`)

- 분류: `communication-overlap`
- 병목: `communication`, `launch-overhead`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: multi_gpu_grad_sync='flat_allreduce' 로 DDP 대신 평탄 기울기 all_reduce 선택 / 모든 파라미터 기울기를 하나의 평탄 버퍼로 cat 해 all_reduce 1회

## 사례

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- 근거: [rl_games/common/a2c_common.py · multi_gpu_grad_sync ('ddp' | 'flat_allreduce'), setup_multi_gpu](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- 학습에 쓰는 법: 작은 정책망은 평탄 all_reduce 가 단순하고 빠를 수 있음

```
self.multi_gpu_grad_sync = config.get('multi_gpu_grad_sync', 'ddp')
```

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- 근거: [cleanrl/ppo_atari_multigpu.py · batch allreduce ops 블록 (torch.cat 후 dist.all_reduce)](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_multigpu.py)
- 효과: claim: ppo_atari.py 대비 약 30% 빠름(샘플 효율 동일); source: docs/rl-algorithms/ppo.md; conditions: 같은 장비
- 학습에 쓰는 법: 작은 정책 네트워크 다중 GPU 학습에서 DDP 버킷 대신 직접 평탄화
- 함정: 작은 RL 모델은 파라미터별 all_reduce 수십 번이면 지연이 지배 — 묶어야 함

```
all_grads = torch.cat(all_grads_list)
dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
param.grad.data.copy_(all_grads[offset : offset + param.numel()].view_as(param.grad.data) / args.world_size)
```

