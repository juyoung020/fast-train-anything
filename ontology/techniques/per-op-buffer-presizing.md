# 메모리 통계(enable_memory_stats)로 연산자별 최대 출력 크기를 재고 bytes_per_sample_hint 로 사전 크기 지정 (`per-op-buffer-presizing`)

- 분류: `memory-layout`
- 병목: `host-sync`
- 사용 저장소: 1개

## 사례

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [docs/advanced_topics_performance_tuning.rst · Operator Buffer Presizing](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst)
- 학습에 쓰는 법: 한 번 실측한 최대 크기로 버퍼를 미리 잡는다

