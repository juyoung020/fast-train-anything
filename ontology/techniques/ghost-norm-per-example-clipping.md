# custom_vjp 로 역전파 중 per-example 기울기 노름만 계산(per-example 기울기 미생성), 2패스 DP-SGD (`ghost-norm-per-example-clipping`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [google/paxml](../../analyses/google__paxml.md)

- 근거: [paxml/sgf.py · GhostClippingDpSgdStochasticGradient](https://github.com/google/paxml/blob/29db6850c30b57c92a0bc9d324ee7f73f9e63add/paxml/sgf.py), [paxml/ghostnorm/README.md · generic_wrapper.WrappedGhostNorm](https://github.com/google/paxml/blob/29db6850c30b57c92a0bc9d324ee7f73f9e63add/paxml/ghostnorm/README.md)
- 학습에 쓰는 법: 예제별 기울기 노름이 필요한 학습(DP, 예제 가중치)에서 B배 메모리 없이

