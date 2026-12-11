# uniform 난수를 (seed, offset) 받는 상태 없는 Philox 로 바꿔 dropout 마스크를 저장하지 않고 역전파에서 재생성 (`stateless-philox-rng-recompute`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- 근거: [thunder/core/rematerialization.py · replace_uniform](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/core/rematerialization.py)
- 학습에 쓰는 법: 학습 루프의 dropout·노이즈 주입·도메인 무작위화 난수는 (seed, step) 카운터 기반으로 만들어 저장 대신 재생성
- 함정: RNG 상태를 장치별로 직접 갱신해야 eager 와 같은 난수열

```
"""For better rematerialization, replace the uniform operator with the stateless uniform_philox operator and manually update the RNG state."""
seed, offset = prims.get_and_update_rng_state(*prev_state[dev], dev)
out = prims.uniform_philox(*bsym.args, **bsym.kwargs, seed=seed, offset=offset)
```

