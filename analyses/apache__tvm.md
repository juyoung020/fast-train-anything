# apache/tvm — Relax + TensorIR + MetaSchedule/dlight

커밋 `77f5bb6f91353a417178941c3e2569cf8d26f722`.

## 개요
그래프 수준(Relax): 연산 융합(`fuse_ops.cc`), 정적 메모리 계획, CUDA Graph 재작성. 루프 수준(TensorIR): 스케줄 프리미티브(split/reorder/bind/cache_read/compute_at/vectorize/storage_align/rfactor)를 dlight 규칙(즉시)이나 MetaSchedule(자동 튜닝)로 적용.

## 속도 주장
코드 안 공식 수치 없음.

## 기법

### 1. 다단 타일링 스케치 (`multi-level-tiling-sketch`)
`multi_level_tiling.cc` — 공간축 S, 축소축 R 을 구조 문자열대로 쪼개 블록·vthread·스레드·레지스터에 대응. 지정 단계 루프에 `CacheRead(scope="shared")` + `ComputeAt` + 반복자 fuse + 협력 적재 주석. 쓰기는 `local`(레지스터) 캐시 후 되쓰기. `max_innermost_factor` 로 레지스터 폭증 방지.

### 2. dlight Matmul 규칙 — 레지스터 타일·벡터화·패딩 (`register-blocked-microkernel`, `smem-row-padding`)
```python
by, vy, ty, yi = sch.split(y, [None, vthread_y, block_size_y, micro_size_y])
bx, vx, tx, xi = sch.split(x, [None, vthread_x, block_size_x, micro_size_x])
ko, ki = sch.split(k, factors=[None, micro_size_k])
l2g = sch.cache_write(main_block, 0, "local")   # 스레드당 micro 타일을 레지스터에
sch.storage_align(block, 0, axis=1, factor=8, offset=vec_len)  # 공유메모리 행 패딩
```
기본 설정 micro 4×4, micro_k 8~16, unroll 256, vector 1~2. `pad_einsum` 으로 경계 분기 제거.

### 3. GEMV 규칙 (`warp-shuffle-reduction`, `rule-based-schedule-fallback`)
`rfactor` 두 번(벡터×스레드 → 스레드)으로 부분합, 워프 셔플 불가 시 공유메모리 allreduce. LOAD_V_VEC=8, UNROLL=256, TS/TR=16/32.

### 4. 진화 탐색 + 학습 비용 모델 (`learned-cost-model-evolutionary-tuning`)
초기 모집단 샘플 → 돌연변이 진화 → XGBoost 예측 상위 + ε-탐욕 무작위만 실측 → 재학습. 측정 100개 전엔 모델 미사용. 결과는 JSON DB(`persistent-disk-result-cache`).

### 5. 소프트웨어 파이프라인 주입 (`multistage-async-copy-pipeline`)
주석 루프를 생산자/소비자 단계로 재작성, 버퍼를 단계 수만큼 복제하고 `floormod` 로 버전 선택.

### 6. CUDA Graph 재작성·정적 메모리 계획 (`cuda-graph-capture`, `liveness-buffer-reuse`)
상수 모양 내부 할당 + 커널 발사만 있는 구간을 캡처 함수로. 정적 메모리 계획으로 주소 고정.

## 검증
IR 변환 단위 테스트(`tests/python/relax/...`).

## 반면교사
- 튜닝 초반(측정 <100) 비용 모델 무용 → 측정 예산을 너무 작게 잡으면 무작위 탐색과 같다.

## 출처
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/matmul.py
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/gemv.py
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/search_strategy/evolutionary_search.cc
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/meta_schedule/cost_model/xgb_model.py
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/transform/inject_software_pipeline.cc
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/relax/transform/rewrite_cuda_graph.cc
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/relax/transform/static_plan_block_memory.cc
