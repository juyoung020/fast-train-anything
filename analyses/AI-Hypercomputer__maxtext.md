# AI-Hypercomputer/maxtext — JAX/XLA 대규모 학습

## 개요
Google의 순수 JAX 학습기. 코드보다 `docs/guides/optimization/`, `docs/guides/data_input_pipeline/` 문서와 `.agents/skills/`(에이전트용 성능 스킬)가 값지다. README 수치 주장은 읽은 범위에 없음.

## 기법
1. **층 간 FSDP 프리페치** (`fsdp_prefetch.md`, `layers/fsdp_prefetch.py`): scan 루프를 custom_vjp로 바꿔 다음 층 가중치 all-gather를 현재 층 계산과 겹침, 역방향은 이전 층 gather + 지연 reduce-scatter.
2. **batch-split** (`batch_split.md`): 배치를 둘로 쪼개 8단계 핑퐁 — 한쪽 EP 통신 동안 다른 쪽 계산. jaxpr를 RoutedMoE 경계로 A/S/P 영역 자동 분할.
3. **remat 정책 자동 탐색** (`maxtext-remat-estimator/SKILL.md`): 텐서별 remat→offload→device 이동 + 배치 이분 탐색, 탐침마다 컴파일 메모리.
4. **지난 스텝 지표만 출력** (`buffer_and_write_train_metrics`): 호스트 동기 제거.
5. **데이터 병목 판정**: 합성 데이터 스텝 시간 vs 독립 데이터로더 시간. 이미 빠르면 더 최적화 무의미.
6. **goodput/badput**: 초기화·데이터·체크포인트·중단 손실 분해.

## 반면교사
`print(loss)`, `block_until_ready()` 를 루프 안에.

## 학습에 쓰는 법
RL 루프: 로깅 1스텝 지연, 환경·데이터를 합성 입력으로 분리 측정, 통신/환경 호출은 배치 반쪽 핑퐁으로 겹침.

## 출처
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/optimization/fsdp_prefetch.md
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/optimization/batch_split.md
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/data_input_pipeline/data_pipeline_perf.md
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/monitoring_and_debugging/monitor_goodput.md
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/.agents/skills/maxtext-remat-estimator/SKILL.md
