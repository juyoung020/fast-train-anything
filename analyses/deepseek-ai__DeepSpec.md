# deepseek-ai/DeepSpec — 추측 디코딩 초안 학습
DSpark(arXiv 2607.05147), DFlash, Eagle3 초안 모델 학습·평가.
- **precomputed-teacher-cache**: 타깃 출력을 샤드+패킹 인덱스로 오프라인 저장(Qwen3-4B 약 38TB) → 학습 스텝에 교사 forward 없음.
- **async-prefetch-overlap**: `CUDAPrefetcher` — 배경 스레드 next()+전용 스트림 non_blocking H2D, `wait_stream`+`record_stream`.
- **narrow-dtype-h2d-widen-on-gpu**: input_ids 는 GPU 에서 int64 로.
출처: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/cuda_prefetcher.py
