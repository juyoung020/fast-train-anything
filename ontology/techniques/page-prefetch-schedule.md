# 에폭 순서를 미리 알고 각 페이지의 첫·마지막 사용 배치를 계산해 슬롯 재사용 + 3 배치 앞 프리페치 (`page-prefetch-schedule`)

- 분류: `async-pipelining`
- 병목: `dataloader-stall`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- 근거: [ffcv/memory_managers/process_cache/schedule.py · compute_schedule](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/memory_managers/process_cache/schedule.py)
- 학습에 쓰는 법: 접근 순서를 미리 아는 데이터(고정 시드 셔플)는 오프라인 스케줄로 최소 메모리 슬롯 + 정확한 프리페치

```
prefetch_start = max(0, page_start[page] - prefetch_ahead)
can_prefetch_at[prefetch_start].add(page)
leaving_at[page_end[page] + 1].add(page)
...
if free_slots: slot = free_slots.pop()
else: slot = next_slot; next_slot += 1
```

