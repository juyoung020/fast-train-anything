# ref/openai

- URL: https://openai.com/index/techniques-for-training-large-neural-networks/
- commit: `0`
- relevance: partial

## 개요

OpenAI 'Techniques for training large neural networks' — 병렬화·메모리 기법 개관(수치 거의 없음). 코드 쪽 기여는 triton·tiktoken 기록.

## 기법

### activation-compression — 저장 활성 압축(Gist), 동기화 전 기울기 압축(DALL·E)

- 분류 `memory-saving`, 병목 activation-memory, communication
- 근거: [https://openai.com/index/techniques-for-training-large-neural-networks/ · Compression](https://openai.com/index/techniques-for-training-large-neural-networks/)
- 학습에 쓰는 법: 메모리·통신이 병목일 때 압축 후보.

