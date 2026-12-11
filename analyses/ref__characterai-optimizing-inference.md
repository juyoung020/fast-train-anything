# ref/characterai

- URL: https://blog.character.ai/optimizing-ai-inference-at-character-ai/
- commit: `0`
- relevance: partial

## 개요

Character.AI 추론 최적화 글(원문 기술 글 주소 이동됨, 2차 요약으로 보완) — MQA, 지역/전역 어텐션 교차, 층간 KV 공유, 대화 턴 간 KV 호스트 캐시 95%, int8 네이티브 학습.

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| serving costs have dropped by at least 33X since the 2022 launch | unknown | ~20,000 QPS | 33 x |

## 기법

### kv-cache-architecture-reduction — MQA(GQA 대비 KV 8배↓) + 지역/전역 어텐션 교차 + 이웃 2-3층 KV 공유 → KV 캐시 20배 이상↓

- 분류 `kv-cache`, 병목 kv-cache-memory
- 근거: [https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html · 2차 요약](https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html)
- 함정: 수치는 2차 요약 출처 — 원문 미확인
- 학습에 쓰는 법: 모델 설계 단계에서 추론 메모리 결정.

### native-int8-train-serve — 가중치·활성·KV 를 int8 로 처음부터 학습해 학습-서빙 정밀도 일치

- 분류 `quantization`, 병목 memory-bandwidth, correctness-risk
- 근거: [https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html · int8](https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html)
- 학습에 쓰는 법: 사후 양자화 손실 없이.

## 메모

- 턴 간 KV 호스트 메모리 캐시 적중 95%(2차 요약).
