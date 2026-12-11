# 롤아웃 접두사 KV 블록을 외부 공유 저장소로 내려 요청·복제본 간 중복 제거, 가중치 갱신마다 초기화 (`shared-prefix-kv-store`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `load-imbalance`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [docs/perf/rollout_kv_offload.md · RL correctness - hard reset on every weight update](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/rollout_kv_offload.md)
- 학습에 쓰는 법: rollout.n 샘플·긴 시스템 프롬프트·에이전트 도구 이력의 재프리필을 없앤다
- 함정: 이전 정책의 KV 를 재사용하면 오프폴리시 오염 → 가중치 갱신 경계에서 로컬·외부 KV 모두 비움

