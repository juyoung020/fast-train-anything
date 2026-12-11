# CPU 다중 스레드에서 배열을 쓸 스레드가 먼저 초기화(first-touch) (`numa-first-touch`)

- 분류: `cpu-parallel`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- 근거: [src/Multithread/firsttouch.jl · first-touch 초기화](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Multithread/firsttouch.jl)
- 학습에 쓰는 법: 다중 소켓 CPU 에서 환경 버퍼를 작업 스레드가 직접 초기화해 원격 메모리 접근을 줄인다.
- 함정: CPU 전용, 단일 소켓에서는 효과 작음(추정)

