# memcpy 복사 바이트를 샘플링해 줄별 복사량(MB/s)으로 숨은 데이터 복사 노출 (`copy-volume-sampling`)

- 분류: `diagnose`
- 병목: `memory-bandwidth`, `pcie-transfer`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [plasma-umass/scalene](../../analyses/plasma-umass__scalene.md)

- 근거: [src/include/memcpysampler.hpp · MemcpySampler::memcpy](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/memcpysampler.hpp)
- 학습에 쓰는 법: numpy↔torch 변환·.cpu() 복사가 많은 줄을 찾아 zero-copy·GPU 상주로 바꾼다
- 함정: 샘플 간격은 할당 창의 7배(7MB)

