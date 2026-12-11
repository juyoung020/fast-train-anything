# taichi-dev/taichi — 시뮬용 병렬 DSL 컴파일러

## 개요
`@ti.kernel` 파이썬 코드를 IR로 내려 LLVM(CUDA/CPU)·SPIR-V로 컴파일. 시뮬 코드에 흔한 패턴(전역 원자 합산, 이웃 격자 읽기, 루프 불변 전역 로드)을 컴파일러 패스가 자동으로 고친다. 시뮬 포팅 시 "손으로 하던 요령"이 패스 이름으로 정리돼 있어 체크리스트로 좋다.

## 속도 주장
저장소 코드에서 읽은 수치 없음.

## 기법 (컴파일러 패스 = 손 최적화 체크리스트)
| 패스 | 하는 일 | 손으로 할 때 |
|---|---|---|
| `make_thread_local.cpp` | 전역 원자 리덕션 → TLS 누적 + 스레드당 원자 1번 | 레지스터 누적 후 마지막에 atomic |
| `runtime.cpp: reduce_add_f32` | 활성 마스크가 꽉 차면 `shfl_down` 16→1 후 레인 0만 atomic | 워프 리덕션 |
| `demote_atomics.cpp` | 루프 유일 주소의 atomic → load/add/store | 소유권이 확실하면 atomic 제거 |
| `make_block_local.cpp` | struct-for 이웃 읽기 → 공유메모리 스크래치패드(BLS) | 스텐실 타일 캐시 |
| `cache_loop_invariant_global_vars.cpp` | 루프 불변 전역 → 지역 변수, 끝에 저장 | 레지스터 승격 |
| `check_out_of_bound.cpp` | 디버그 빌드 범위 검사 | assert |

### 워프 리덕션 코드
```cpp
uint32_t mask = cuda_active_mask();
if (mask != 0xFFFFFFFF) atomic_add(result, val);         // 일부만 활성: 안전하게
else { w = warp_reduce_add(0xFFFFFFFF, val);              // offset 16,8,4,2,1
       if ((thread_idx() & 31) == 0) atomic_add(result, w); }
```

### 희소 SNode
dense/bitmasked/pointer/dynamic 노드를 쌓아 계층 희소 격자. struct-for 전에 활성 요소 목록(listgen)을 만들고 그리드 스트라이드로 분배(`c_step = grid_dim()*block_dim()`).

## 학습에 쓰는 법
보상·통계 합산은 원자 연산 대신 TLS→워프→atomic 3단. 격자 시뮬은 BLS. Genesis가 같은 계열 DSL을 쓰므로 그 패스들이 Genesis 커널에도 적용된다.

## 반면교사
- BLS는 쓰기 미지원, 읽기+누적 혼합 미지원 → 커널을 읽기 전용/누적 전용으로 나눠야 이득.

## 출처
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_thread_local.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/demote_atomics.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_block_local.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/cache_loop_invariant_global_vars.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/runtime.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/node_bitmasked.h
