# 핫 경로를 @nogc pure 로 표시해 GC 할당 금지 강제 (`nogc-hot-path`)

- 분류: `memory-layout`
- 병목: `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- 근거: [source/opencopter/math/vectorarray.d · @trusted @nogc ... pure nothrow 연산자](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/vectorarray.d), [source/opencopter/inflow/huangpeters/package.d · @nogc package auto to_eliptical](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/package.d)
- 학습에 쓰는 법: GC 언어 시뮬에서 컴파일러 속성으로 스텝 경로 할당을 막아 지연 튐을 없앤다.

