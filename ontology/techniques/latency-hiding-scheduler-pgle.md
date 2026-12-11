# XLA 지연 숨김 스케줄러 + 프로파일 기반(PGLE) 재컴파일로 통신·계산 겹치기 (`latency-hiding-scheduler-pgle`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [docs/gpu_performance_tips.md · --xla_gpu_enable_latency_hiding_scheduler, Auto PGLE, --xla_gpu_pgle_profile_file_or_directory_path](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md)
- 학습에 쓰는 법: 다중 GPU 데이터 병렬 학습에서 all-reduce 를 역전파 계산 뒤에 숨긴다.
- 함정: Auto PGLE 프로파일 수집은 command buffer 와 같이 안 됨(수집 중 꺼짐)

