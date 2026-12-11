# 워프가 꽉 찼으면 shfl_down 5단계 리덕션 후 레인 0만 원자 연산, 아니면 그냥 원자 (`warp-shuffle-reduce-then-atomic`)

- 분류: `kernel-structure`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- 근거: [taichi/runtime/llvm/runtime_module/runtime.cpp · DEFINE_REDUCTION (reduce_add_f32)](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/runtime.cpp)
- 학습에 쓰는 법: 같은 주소로 모이는 원자 연산을 워프당 1번으로 32배 줄임
- 함정: 분기로 일부 레인만 활성이면 리덕션 생략(원자 32번) — 활성 마스크 검사가 정확성의 핵심

```
uint32_t mask = cuda_active_mask();
if (mask != 0xFFFFFFFF) { atomic_add(result, val); }
else { warp_result = warp_reduce_add(0xFFFFFFFF, val);   // offset 16,8,4,2,1
       if ((thread_idx() & 31) == 0) atomic_add(result, warp_result); }
```

