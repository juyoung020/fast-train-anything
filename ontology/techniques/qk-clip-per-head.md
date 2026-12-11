# MuonClip — 헤드별 최대 어텐션 logit 이 τ=100 을 넘으면 그 헤드의 Wq·Wk 를 γ=min(1,τ/Smax) 로 사후 축소 (`qk-clip-per-head`)

- 분류: `optimizer-design`
- 병목: `numerical-drift`
- 사용 저장소: 1개

## 사례

### [ref/moonshot](../../analyses/ref__moonshot.md)

- 근거: [https://arxiv.org/abs/2507.20534 · MuonClip / QK-Clip](https://github.com/ref/moonshot/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2507.20534)
- 효과: claim: 15.5T 토큰 loss spike 0, 바닐라 Muon 은 9B/53B 에서 logit 1000 초과; source: https://arxiv.org/abs/2507.20534; conditions: Kimi K2 1T MoE
- 학습에 쓰는 법: Muon 으로 대형 학습 시 logit 폭주로 인한 재시작·롤백을 없앤다.
- 함정: 넘은 헤드만 클립 — 전체 클립은 불필요한 학습 저하

```
gamma_h = min(1, tau / S_max_h), tau = 100
MLA: q_c,k_c *= sqrt(gamma_h); q_R *= gamma_h; 공유 k_R 은 그대로
```

