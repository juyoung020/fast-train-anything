# 어텐션·공유 전문가는 DP, 라우팅 전문가는 교차 노드 EP(프리필 EP32, 디코드 EP144)로 나눠 전문가당 배치를 키움 (`attention-dp-moe-ep`)

- 분류: `parallelism-model`
- 병목: `communication`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/open-infra-index](../../analyses/deepseek-ai__open-infra-index.md)

- 근거: [202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md · Large-scale Cross-node Expert Parallelism](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- 학습에 쓰는 법: 희소 MoE는 EP를 넓혀 전문가당 배치를 늘려야 GEMM 효율이 난다.
- 함정: DP 인스턴스 간 부하 분산이 필수(프리필·디코드·EP 분산기 3종).

