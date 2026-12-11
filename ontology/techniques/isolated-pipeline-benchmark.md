# 합성 데이터로 목표 스텝 시간을 재고 standalone_dataloader로 데이터 적재만 따로 재서 데이터가 병목인지 판정 (`isolated-pipeline-benchmark`)

- 분류: `diagnose`
- 병목: `dataloader-stall`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- 근거: [docs/guides/data_input_pipeline/data_pipeline_perf.md · How to test your pipeline](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/data_input_pipeline/data_pipeline_perf.md), [src/maxtext/utils/standalone_dataloader.py · main](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/src/maxtext/utils/standalone_dataloader.py)
- 학습에 쓰는 법: RL 환경·데이터 쪽을 분리 측정해 Amdahl 상한부터 확인.
- 함정: 데이터가 계산보다 이미 빠르면 더 최적화해도 학습 속도는 안 빨라진다(문서).

