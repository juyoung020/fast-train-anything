# GPU/NPU로 가중치를 옮기는 모델은 모델 파일 뷰를 읽기 전용으로 두어 copy-on-write 커밋 메모리 낭비 방지 (`readonly-model-view-for-offload`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개

## 사례

### [google-ai-edge/LiteRT](../../analyses/google-ai-edge__LiteRT.md)

- 근거: [litert/runtime/compiled_model.cc · LiteRtCompiledModelT::InitializeModel](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc)
- 학습에 쓰는 법: 가속기로 옮긴 가중치의 호스트 사본은 읽기 전용 mmap으로 두어 메모리 커밋을 줄인다
- 함정: CPU 전용 모델은 읽기 전용 전환 비용 때문에 COW 유지

```
// Windows charges a copy-on-write view of the model file in full; ... A model for NPU or GPU
// has its view made read-only: their weights are copied out (to the NPU or the GPU)
```

