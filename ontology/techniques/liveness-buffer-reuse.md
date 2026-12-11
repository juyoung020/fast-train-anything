# 할당 계획기가 텐서 생존 구간으로 버퍼 재사용 인덱스를 만들고, 반복 실행의 메모리 패턴을 기록해 한 번에 큰 블록 할당 (`liveness-buffer-reuse`)

- 분류: `memory-saving`
- 병목: `cache-miss`, `gpu-idle`, `host-sync`, `launch-overhead`, `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 8개

다른 이름: trace 에 마지막 사용 직후 del 문을 삽입해 텐서를 즉시 해제(최대 메모리 감소) / 그래프 수준 정적 메모리 계획 — 생존 구간이 겹치지 않는 텐서가 저장소를 공유 / 내부 버퍼 생존 구간 → TLSF 할당기로 장치별 아레나 하나에 하위 할당, 복사 버퍼와 계산 버퍼는 다른 레인(아레나)으로 분리해 거짓 의존 방지 / 버퍼 생존 구간 분석으로 죽은 중간 버퍼를 같은 크기 새 버퍼에 재사용, 가능하면 제자리 연산 / 식 그래프 노드별 참조 카운트로 수명 끝난 작업 배열 칸을 스택(LIFO)에서 재사용 / 위상 정렬 실행 순서에서 텐서 생존 구간으로 버퍼 인덱스를 재사용(최소 버퍼 수) / 텐서 사용 구간 기록을 크기 내림차순으로 정렬해 겹치지 않는 가장 낮은 오프셋에 배정(greedy-by-size, Pisarchyk 2020), 뷰는 원본 오프셋 공유 / 할당 계획기가 텐서 생존 구간으로 버퍼 재사용 인덱스를 만들고, 반복 실행의 메모리 패턴을 기록해 한 번에 큰 블록 할당

## 사례

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- 근거: [thunder/executors/passes.py · del_last_used / _del_last_used](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/executors/passes.py)
- 학습에 쓰는 법: 파이썬 학습 루프에서 큰 중간 텐서 참조를 마지막 사용 직후 끊는다

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [src/relax/transform/static_plan_block_memory.cc · StaticPlanBlockMemory](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/relax/transform/static_plan_block_memory.cc)
- 학습에 쓰는 법: CUDA Graph 와 함께 쓰면 주소가 고정되어 재캡처가 필요 없다
- 함정: 동적 모양은 상한(upper bound) 주석이 있어야 정적 계획 가능

### [casadi/casadi](../../analyses/casadi__casadi.md)

- 근거: [casadi/core/sx_function.cpp · SXFunction::init (refcount, std::stack<int> unused, live_variables_, worksize_)](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- 학습에 쓰는 법: 추정: 생성 커널에서 중간값 수를 노드 수가 아니라 동시 생존 수로 줄여 레지스터·캐시에 들게 한다.

```
casadi_int remaining = --refcount.at(ch_ind);
if (remaining==0) unused.push(place[ch_ind]);
...
if (live_variables_ && !unused.empty()) {
  res[c] = place[res[c]] = unused.top();
```

### [facebookincubator/AITemplate](../../analyses/facebookincubator__AITemplate.md)

- 근거: [python/aitemplate/compiler/transform/memory_planning.py · _greedy_by_size_memory_planning](https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/memory_planning.py)
- 학습에 쓰는 법: 정적 그래프 활성값을 하나의 블롭에 오프셋 배정
- 함정: 정적 모양 전제 — 동적 모양은 최대 크기로 잡힘

```
# sort tensor usage records in non-increasing order by their sizes
sorted_tensor_usage_records = sorted(
    tensor_usage_records, key=lambda r: r.size, reverse=True
)
```

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- 근거: [onnxruntime/core/framework/allocation_planner.cc · PlannerImpl](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/framework/allocation_planner.cc), [onnxruntime/core/framework/allocation_planner_reuse_index.h · reuse index](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/framework/allocation_planner_reuse_index.h)
- 학습에 쓰는 법: 고정 모양 추론은 메모리 패턴으로 매 호출 할당 제거
- 함정: 입력 모양이 바뀌면 메모리 패턴 재계산

### [onera/acetone](../../analyses/onera__acetone.md)

- 근거: [src/acetone_nnet/graph/graph_interpretor.py · assign_liveliness_index / tri_topo (max_path)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/graph/graph_interpretor.py)
- 학습에 쓰는 법: 고정 그래프(관측 전처리·정책망)의 중간 버퍼를 생존 구간으로 재사용하면 정적 메모리 사용량이 최소화된다
- 함정: 코드 주석 TODO 대로 선행 출력 해제 전에 할당해야 하는 경우를 아직 처리하지 않음

```
for p in n.previous_layer:
    if all(s.idx in indexes for s in p.next_layer if s.idx != n.idx):
        available_indexes.appendleft(indexes[p.idx])
if len(available_indexes) == 0:
    available_indexes.append(index_count); index_count += 1
indexes[n.idx] = available_indexes.popleft()
```

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/codegen/memory_planning.py · LiveRange / MemoryPlanner](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/memory_planning.py), [torch/_inductor/config.py · allow_buffer_reuse / inplace_buffers / memory_planning](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- 학습에 쓰는 법: 롤아웃 버퍼·중간 활성값을 사전 계획된 풀에 두면 할당기 호출과 단편화가 사라진다
- 함정: 전역 풀 계획(memory_planning)은 기본 꺼짐 — 동적 모양에서 크기 식이 복잡해짐

```
class LiveRange:
    A range where a given tensor is live.  Begin and end are both counters
    representing points in the program of grouped memory operations.
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- 근거: [tinygrad/codegen/memory.py · memory_plan_rewrite](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/memory.py)
- 학습에 쓰는 법: 비동기 H2D 복사 버퍼를 계산 버퍼와 같은 풀에서 재사용하면 복사-계산이 직렬화됨 — 풀을 분리
- 함정: 복사 버퍼는 생존 구간을 늘려(buf_hold) 비동기 복사가 끝나기 전 재사용 방지

```
# separate copy and compute buffers into different lanes to avoid introducing dependencies (copy->compute->copy)
def _key(b:UOp): return (b.device, 1 if b in copy_bufs else 0)
peaks = defaultdict(lambda: (0, TLSFAllocator(total_memory, block_size=block_size, lv2_cnt=32)))
print(f"memory reduced from {omem:.2f} MB -> {nmem:.2f} MB ...")
```

