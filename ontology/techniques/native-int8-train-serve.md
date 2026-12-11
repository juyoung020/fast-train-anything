# 가중치·활성·KV 를 int8 로 처음부터 학습해 학습-서빙 정밀도 일치 (`native-int8-train-serve`)

- 분류: `quantization`
- 병목: `correctness-risk`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [ref/characterai](../../analyses/ref__characterai.md)

- 근거: [https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html · int8](https://github.com/ref/characterai/blob/0000000000000000000000000000000000000000/https://dsdanielpark.github.io/llm/2024-06-25-CharacterAIOptimizing.html)
- 학습에 쓰는 법: 사후 양자화 손실 없이.

