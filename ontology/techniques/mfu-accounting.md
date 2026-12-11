# GPU 모델별 이론 FLOPS 표로 MFU 를 매 스텝 출력 (`mfu-accounting`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/mfu.h · get_flops_promised](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/mfu.h)
- 학습에 쓰는 법: 속도 개선은 tokens/s 와 MFU 둘 다로 보고해야 상한 대비 위치를 안다.
- 함정: 코어 수·클럭으로 보정하지만 실제 부스트 클럭과 다를 수 있다.

