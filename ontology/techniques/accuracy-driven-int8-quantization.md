# 정확도 기준 자동 튜닝 INT8 양자화(Intel Neural Compressor, QDQ) (`accuracy-driven-int8-quantization`)

- 분류: `quantization`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [onnx/models](../../analyses/onnx__models.md)

- 근거: [README.md · Usage - Model quantization](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/README.md)
- 학습에 쓰는 법: 제출·엣지 배포용 정책 추론을 INT8 로 줄일 때 정확도(승률) 하한을 두고 자동 탐색한다.
- 함정: 결과를 바꾸는 최적화라 정확도 하한으로 판정해야 함

