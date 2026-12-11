# 대칭 변수(배치) 범위별로 다른 스케줄(배치 2·4 GEMV, 그 이상 Matmul)을 생성해 커널 안 스레드 불변 If 로 분기 (`shape-range-kernel-dispatch`)

- 분류: `codegen`
- 병목: `low-occupancy`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- 근거: [python/mlc_llm/compiler_pass/low_batch_specialization.py · LowBatchGemvSpecialize](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/low_batch_specialization.py)
- 학습에 쓰는 법: 배치 크기가 1~8 로 작은 평가·디코드와 큰 학습 배치를 한 커널 소스에서 서로 다른 스케줄로 처리
- 함정: 분기 조건은 스레드 불변이어야 워프 분기가 없다(gpu_thread_invariant)
- 함정: 대칭 변수가 정확히 하나일 때만 적용

```
low_batch_range = [2, 8]
buckets = [2, 4]
...
body = tvm_tirx.ir.If(
    tirx.op.gpu_thread_invariant(sym_var <= range_limit),
    low_batch_funcs[i].body, ...
```

