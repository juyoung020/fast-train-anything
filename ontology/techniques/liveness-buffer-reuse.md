# 위상 정렬 실행 순서에서 텐서 생존 구간으로 버퍼 인덱스를 재사용(최소 버퍼 수) (`liveness-buffer-reuse`)

- 분류: `memory-saving`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 버퍼 생존 구간 분석으로 죽은 중간 버퍼를 같은 크기 새 버퍼에 재사용, 가능하면 제자리 연산 / 위상 정렬 실행 순서에서 텐서 생존 구간으로 버퍼 인덱스를 재사용(최소 버퍼 수)

## 사례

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

