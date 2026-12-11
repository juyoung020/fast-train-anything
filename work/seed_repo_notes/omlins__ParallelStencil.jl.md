# omlins/ParallelStencil.jl

- 분야: 스텐실 계산용 고성능 병렬 코드 생성 / Julia 매크로 → CUDA·AMDGPU·Metal·Threads

## 속도 주장
- 2D 얕은 얼음 솔버가 GPU Array 방식보다 **약 20배**, P100에서 T_eff 상한의 **70 %** (`docs/src/overview.md`)
- Piz Daint GPU **1024장까지 거의 이상적인 약한 확장**

## 속도를 낸 방법
1. **매크로로 커널 생성 + 온칩 캐시**: `@parallel`이 백엔드별 커널 생성. `@parallel memopt=true` (`src/memopt.jl`, `src/parallel.jl`)는 한 차원(loopdim)을 스레드 안 루프로 돌리고 읽기 전용 스텐실 입력을 공유메모리·레지스터에 캐시(`optvars`, `useshmemhalos`)
2. **통신 숨기기** (`src/hide_communication.jl`, `@hide_communication`): 경계 영역 먼저 계산, MPI 헤일로 교환을 내부 계산과 겹침

## 측정 지표 — T_eff (`docs/src/miniapps.md`)
- A_eff = 2×(매 반복 갱신 필드) + (고정 필드). 다시 계산 가능한 필드(플럭스 등)는 셈에서 뺌
- T_eff = A_eff / t_it 를 memcopy 상한(`examples/memcopy3D.jl`)과 비교
- 메모리 대역폭에 묶인 코드에는 FLOP/s보다 정직한 지표
