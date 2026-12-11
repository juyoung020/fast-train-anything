# interleaved 1F1B 의 warm-up 마이크로배치 수를 늘려 EP all-to-all 을 계산과 겹치고 wgrad 분리로 PP 통신 겹침 (`ep-overlap-more-warmup-microbatches`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개

## 사례

### [ref/moonshot](../../analyses/ref__moonshot.md)

- 근거: [https://arxiv.org/abs/2507.20534 · EP overlap](https://github.com/ref/moonshot/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2507.20534)
- 학습에 쓰는 법: DualPipe 없이 기존 1F1B 를 고쳐 EP 통신을 숨긴다.
- 함정: warm-up 증가는 활성 메모리 증가 — 위 FP8 저장과 짝

