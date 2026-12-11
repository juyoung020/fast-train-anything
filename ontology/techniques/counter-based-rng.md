# 카운터 기반 Philox/Threefry 난수(키+카운터, 상태 저장 없음) (`counter-based-rng`)

- 분류: `training-loop`
- 병목: `correctness-risk`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- 근거: [pyopencl/clrandom.py · PhiloxGenerator, Random123GeneratorBase](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/clrandom.py), [pyopencl/cl/pyopencl-random123/philox.cl · (Philox)](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/cl/pyopencl-random123/philox.cl)
- 학습에 쓰는 법: 개체별 (시드, 스텝) 카운터로 난수를 만들어 RNG 상태 버퍼 없이 재현 가능한 병렬 리셋·잡음
- 함정: 카운터 관리(counter_max 넘김)를 호출자가 책임

