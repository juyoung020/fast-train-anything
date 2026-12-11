# 컴파일러 스케줄러가 집합통신을 앞당기고 wait 를 늦춰 독립 계산과 겹침(최대 메모리 증가 시 중단) (`comm-compute-reorder`)

- 분류: `communication-overlap`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/comms.py · reorder_compute_for_overlap / reorder_communication_preserving_peak_memory / sink_waits / raise_comms](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/comms.py)
- 학습에 쓰는 법: FSDP/DDP 학습에서 all-gather·reduce-scatter 를 계산 뒤로 숨긴다
- 함정: 기본 꺼짐(reorder_for_compute_comm_overlap=False), 랭크마다 실행시간 추정이 다르면 순서가 달라져 교착 — align_runtime_estimations_across_all_distributed_ranks

```
Step 1: Given that we've currently scheduled comm N, we now schedule all compute nodes
    that are required for comm N + 1 but do not depend on comm N, to run at the same time with comm N.
... Stops moving a particular op if it reaches a point that would have increased the peak memory footprint.
```

