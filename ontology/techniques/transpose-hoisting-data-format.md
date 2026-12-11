# 연속 conv 블록 앞뒤에만 NCHW↔NHWC 전치를 두는 AST 최적화 (`transpose-hoisting-data-format`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [djl11/ivy](../../analyses/djl11__ivy.md)

- 근거: [ivy/tracer/graph_optimizer.py · DataFormatCheck / DataFormatApply](https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/graph_optimizer.py)
- 학습에 쓰는 법: 프레임워크 간 이식된 CNN 정책에서 층마다 생기는 전치를 블록 경계로 몰아 메모리 왕복을 줄인다.
- 함정: 활성화 목록이 relu·sigmoid 로 하드코딩

