# 파이프라인 단계 차원을 메시 축에 샤딩한 상태 버퍼를 매 반복 오른쪽 1칸 시프트(jnp.pad)+where 로 입력 주입 → 하나의 SPMD 루프로 PP (`shift-buffer-spmd-pipeline`)

- 분류: `parallelism-model`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 1개

다른 이름: 파이프라인 단계 차원을 메시 축에 샤딩한 상태 버퍼를 매 반복 오른쪽 1칸 시프트(jnp.pad)+where 로 입력 주입 → 하나의 SPMD 루프로 PP, 반복수 = M+S-1

## 사례

### [google/praxis](../../analyses/google__praxis.md)

- 근거: [praxis/layers/pipeline.py · LayerwiseShardablePipelined (stream_io, num_circular_repeats, enable_bubble_grad_skipping)](https://github.com/google/praxis/blob/ed80fc4dae7dcbbd243c45ca971064cca8c949b6/praxis/layers/pipeline.py)
- 학습에 쓰는 법: JAX 에서 PP 를 별도 런타임 없이 scan 한 개로
- 함정: polluting_bubbles_with_nan 로 버블 입력 오염 검증 가능
- 함정: stream_io 로 입력도 단계에 샤딩해 메모리 절약

```
shifted_state = jnp.pad(state, [[1, 0], ...])[:-1]
stages_in = jnp.where(in_mask, padded_input[i],  shifted_state)
```

