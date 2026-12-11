# 할당-해제 순변화가 임계(1MB)를 넘을 때만 샘플 기록하는 저비용 메모리 프로파일 (`threshold-allocation-sampling`)

- 분류: `diagnose`
- 병목: `measurement-error`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [plasma-umass/scalene](../../analyses/plasma-umass__scalene.md)

- 근거: [src/include/thresholdsampler.hpp · ThresholdSampler::increment, decrement](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/thresholdsampler.hpp), [src/source/libscalene.cpp · DefaultAllocationSamplingRate](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/source/libscalene.cpp), [src/include/sampleheap.hpp · SampleHeap::samplingWindow](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/sampleheap.hpp)
- 학습에 쓰는 법: 리플레이 버퍼·롤아웃 저장소가 어느 줄에서 메모리를 키우는지 저비용으로 추적
- 함정: 창이 0이면 매 할당마다 샘플 → 성능 붕괴, 그래서 0 이하는 기본값으로 클램프(형식 모델의 interval>0 전제)
- 함정: 할당·해제가 짧게 반복되면(churn) 순변화가 작아 샘플이 안 됨 — 의도된 성질

```
inline bool increment(uint64_t sample, void*, size_t& ret) {
  _increments += sample;
  if (unlikely(_increments >= _decrements + _sampleInterval)) {
    ret = _increments - _decrements; reset(); return true; }
  return false; }
constexpr uint64_t DefaultAllocationSamplingRate = 1 * 1048576ULL;  // 1 MB
```

