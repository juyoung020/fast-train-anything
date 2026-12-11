# 원소 몇 개를 표본 측정해 평균 크기로 RAM 예산 / 크기 = 워커 수·프리페치 버퍼 크기 자동 결정 (`ram-budget-autotune-workers`)

- 분류: `autotuning`
- 병목: `dataloader-stall`, `memory-capacity`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [google/grain](../../analyses/google__grain.md)

- 근거: [grain/_src/python/dataset/transformations/prefetch_autotune.py · _get_num_workers / _get_buffer_size](https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/prefetch_autotune.py)
- 학습에 쓰는 법: 로더 워커 수·큐 깊이를 고정 숫자 대신 메모리 예산과 실측 원소 크기로 정한다
- 함정: 표본 5개 기본 — 크기 편차가 큰 데이터는 과소 추정 위험

```
average_elem_size_mb = _get_average_element_size_mb([ds], samples_to_check=samples_to_check)
num_workers = int(ram_budget_mb / average_elem_size_mb)
return min(num_workers, max_workers)
```

