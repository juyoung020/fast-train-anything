# 루프 불변 전역 변수 로드를 루프 밖 지역 변수로 끌어올리고 끝에 한 번 저장 (`licm-global-loads`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- 근거: [taichi/transforms/cache_loop_invariant_global_vars.cpp · CacheLoopInvariantGlobalVars](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/cache_loop_invariant_global_vars.cpp), [taichi/transforms/loop_invariant_code_motion.cpp · LoopInvariantCodeMotion](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/loop_invariant_code_motion.cpp)
- 학습에 쓰는 법: 커널 안 내부 루프(하위 스텝·반복 솔버)에서 같은 전역 값을 반복해 읽지 않게

