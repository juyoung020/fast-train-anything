# 튜닝 없이 연산 유형(matmul·gemv·reduction·elementwise)별 손으로 고른 스케줄 규칙을 적용, 튜닝은 선택 (`rule-based-schedule-fallback`)

- 분류: `codegen`
- 병목: `developer-time`, `low-occupancy`, `register-pressure`, `tensor-core-underuse`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 손 규칙 최적화 — 텐서코어 먼저(안 맞으면 패딩), 행렬-벡터는 행당 8스레드·스레드당 4행, 작은 출력 축소는 local 16 그룹, 그 외 upcast 3/4 로 레지스터 타일(최대 32) / 튜닝 없이 연산 유형(matmul·gemv·reduction·elementwise)별 손으로 고른 스케줄 규칙을 적용, 튜닝은 선택

## 사례

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [python/tvm/s_tir/dlight/gpu/gemv.py · GEMV.apply (LOAD_V_SHARED, LOAD_V_VEC=8, UNROLL=256, TS/TR=16/32)](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/gemv.py), [python/tvm/s_tir/dlight/gpu/matmul.py · Matmul.get_configs](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/matmul.py)
- 학습에 쓰는 법: 학습 중 자주 바뀌는 모양은 긴 자동 튜닝 대신 규칙형 기본 스케줄로 즉시 컴파일
- 함정: 타깃별 설정(CUDA/Metal/ROCm)을 따로 둬야 함

```
# rfactor: reduce to tx * vec_c
rf = sch.rfactor(tr_vec_c, 0)
# rfactor: reduce to tx
rf2 = sch.rfactor(tr, 0)
# When warp shuffle is not able, cross-thread allreduce
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- 근거: [tinygrad/codegen/opt/heuristic.py · hand_coded_optimizations](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/heuristic.py)
- 학습에 쓰는 법: 튜닝 없이 쓸 기본 커널 설정 규칙(행렬-벡터 분할·작은 축소 그룹·레지스터 upcast 상한 32)
- 함정: 마스크된 작은 축(≤7)은 먼저 upcast — 단 이미지 모드에선 남는 전역 작업항목이 OCCUPANCY_FLOOR(4096) 미만이면 생략

```
MV_BLOCKSIZE, MV_THREADS_PER_ROW, MV_ROWS_PER_THREAD = getenv("MV_BLOCKSIZE", 4), getenv("MV_THREADS_PER_ROW", 8), getenv("MV_ROWS_PER_THREAD", 4)
if resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) <= (240 if ... "QCOM" else 2048), False):
    k.apply_opt(Opt(OptOps.SPLIT, axis, (16, AxisType.LOCAL, True)))
while resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) >= 1024) and (k.upcast_size() < 32):
```

