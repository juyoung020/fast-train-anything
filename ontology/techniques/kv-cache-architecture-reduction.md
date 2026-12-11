# MQA(GQA 대비 KV 8배↓) + 지역/전역 어텐션 교차 + 이웃 2-3층 KV 공유 → KV 캐시 20배 이상↓ (`kv-cache-architecture-reduction`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`
- 사용 저장소: 1개

## 사례

### [ref/characterai](../../analyses/ref__characterai.md)

- 근거: [https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html · 2차 요약](https://github.com/ref/characterai/blob/0000000000000000000000000000000000000000/https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html)
- 학습에 쓰는 법: 모델 설계 단계에서 추론 메모리 결정.
- 함정: 수치는 2차 요약 출처 — 원문 미확인

