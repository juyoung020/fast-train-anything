# 핫루프에서 10 ms 마다 이벤트 루프에 양보 (`cooperative-time-slicing`)

- 분류: `cpu-parallel`
- 병목: `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [radarsimx/radarsimapp](../../analyses/radarsimx__radarsimapp.md)

- 근거: [dsp.ts · makeYielder](https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/dsp.ts)
- 학습에 쓰는 법: 단일 스레드 런타임에서 긴 후처리(FFT 등)를 하며 응답성을 유지할 때.

