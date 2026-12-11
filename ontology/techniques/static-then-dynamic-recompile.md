# 처음엔 모든 모양을 정적으로 컴파일, 가드 실패로 흔들린 차원만 동적으로 표시해 한 번 재컴파일 (`static-then-dynamic-recompile`)

- 분류: `jit-compilation`
- 병목: `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_dynamo/config.py · automatic_dynamic_shapes / assume_static_by_default / recompile_limit](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_dynamo/config.py)
- 학습에 쓰는 법: 마지막 미니배치 크기·가변 에피소드 길이는 처음부터 mark_dynamic 하거나 패딩해 재컴파일 폭주를 막는다
- 함정: recompile_limit(8) 초과 시 조용히 eager 로 떨어짐 — fail_on_recompile_limit_hit 로 잡는다
- 함정: .item() 은 capture_scalar_outputs 없으면 그래프 브레이크

```
# With this flag enabled, we always compile a frame as fully static for the first time, and, if we fail
# any guards due to wobbles in shape, we recompile with *all* the wobbled shapes as being marked dynamic.
recompile_limit = 8
accumulated_recompile_limit = 256
```

