# channels_last 메모리 형식 + cudnn.benchmark (환경변수로 켜는 실험 토글) (`channels-last-cudnn-benchmark`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (PROF_CHANNELS_LAST, PROF_CUDNN_BENCHMARK)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: CNN 관측 인코더 학습에 channels_last 와 cudnn 자동 탐색을 켠다.
- 함정: 모델과 입력·타깃 모두 같은 memory_format 으로 바꿔야 변환 비용이 안 생긴다.

