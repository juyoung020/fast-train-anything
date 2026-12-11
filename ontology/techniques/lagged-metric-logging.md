# 현재 스텝 손실을 출력하지 않고 지표 캐시에 넣어 지난 스텝 값만 출력 — 호스트가 장치를 기다리지 않아 다음 스텝 데이터 로딩과 겹침 (`lagged-metric-logging`)

- 분류: `thread-sync-reduction`
- 병목: `gpu-idle`, `host-sync`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- 근거: [docs/guides/data_input_pipeline/data_pipeline_perf.md · buffer_and_write_train_metrics](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/data_input_pipeline/data_pipeline_perf.md), [src/maxtext/common/metric_logger.py · buffer_and_write_train_metrics](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/src/maxtext/common/metric_logger.py)
- 학습에 쓰는 법: JAX·PyTorch 모두 로깅은 한 스텝 늦게 — 장치가 앞서 달리게.
- 함정: print(loss)나 block_until_ready()는 비동기 디스패치를 깬다(문서).

