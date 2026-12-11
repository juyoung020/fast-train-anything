# 파라미터 EMA 를 CPU 메모리에 두고 스텝 뒤 비동기 갱신 — GPU 메모리·시간 0 (`ema-on-cpu-async`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2412.19437 · 3.2.3 Exponential Moving Average in CPU](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2412.19437)
- 학습에 쓰는 법: 평가용 EMA 사본을 GPU 에서 뺀다.

