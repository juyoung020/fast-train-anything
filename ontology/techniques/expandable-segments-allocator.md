# PYTORCH_CUDA_ALLOC_CONF=expandable_segments 로 장기 학습 단편화 억제 (`expandable-segments-allocator`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · PyTorch caching allocator](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- 학습에 쓰는 법: 생성·학습이 번갈아 도는 온라인 RL 에서 할당·예약 메모리 격차를 줄인다
- 함정: vLLM 슬립 모드는 PYTORCH_CUDA_ALLOC_CONF 만 읽으므로 새 이름만 설정하면 안 됨

```
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

