# MuonClip: if a head's max attention logit exceeds τ=100, rescale its Wq and Wk by γ=min(1,τ/Smax) (`qk-clip-per-head`)

- Category: `optimizer-design`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: MuonClip - if a head's max attention logit exceeds tau=100, shrink that head's Wq and Wk after the fact by gamma=min(1,tau/Smax)

## Cases

### [ref/moonshot](../../analyses/ref__moonshot.md)

- Evidence: [https://arxiv.org/abs/2507.20534 · MuonClip / QK-Clip](https://arxiv.org/abs/2507.20534)
- Effect: claim: 0 loss spikes over 15.5T tokens, vanilla Muon exceeds logit 1000 at 9B/53B; source: https://arxiv.org/abs/2507.20534; conditions: Kimi K2 1T MoE
- Use in training: Removes restarts and rollbacks from logit blow-up in large training with Muon.
- Pitfalls: Clip only the heads that exceed - clipping everything needlessly degrades training

```
gamma_h = min(1, tau / S_max_h), tau = 100
MLA: q_c,k_c *= sqrt(gamma_h); q_R *= gamma_h; the shared k_R unchanged
```

