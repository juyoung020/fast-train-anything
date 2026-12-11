# 롤아웃 추론과 업데이트에 같은 autocast 를 써 PPO 비율 잡음 방지, 기본은 TF32 (`same-autocast-rollout-update`)

- 분류: `low-precision-training`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- 근거: [rl_games/common/a2c_common.py · A2CBase.__init__ (amp_dtype = resolve_mixed_precision, 주석 "bf16 rounds the policy mean by up to 0.4 %")](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- 학습에 쓰는 법: 혼합 정밀도 PPO 에서는 old logprob 를 계산한 정밀도와 새 logprob 정밀도를 반드시 맞춘다
- 함정: bf16 은 작은 σ 연속 정책에서 업데이트당 KL 0.01-0.03 잡음 — 기본 off, fp16 이 8배 정밀

```
# bf16 rounds the policy mean by up to 0.4 %, which at small sigma is a
# KL of 0.01-0.03 per update at any learning rate and noise in the PPO
# ratio. fp16 rounds 8x finer. Rollouts use the same autocast as the
# update, so both see the same policy.
```

