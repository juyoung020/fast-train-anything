# omlins/ParallelStencil.jl — 스텐실 커널 생성 DSL (relevance: core)

## 개요
`@parallel`과 `@parallel_indices` 매크로로 쓴 커널을 여러 백엔드 코드로 생성한다(CUDA, AMDGPU, Metal, KernelAbstractions, Threads, Polyester). 다중 GPU는 ImplicitGlobalGrid.jl과 함께 쓴다.

## 속도 주장 (docs/src/overview.md)
| 항목 | 값 |
|---|---|
| 2D 얕은 얼음 솔버 | GPU Array 구현보다 약 20배, P100에서 T_eff 상한의 70 % |
| 3D 포로-수리-역학 | Piz Daint GPU 1024장까지 거의 이상적인 약한 확장 |

## 기법
1. **매크로 커널 생성** (`src/parallel.jl`, `init_parallel_stencil.jl`): 같은 소스로 GPU와 CPU 빌드를 함께 만든다.
2. **memopt** (`src/memopt.jl`): loopdim 차원은 스레드 안에서 루프로 돈다(`loopoffset = (blockIdx().z-1)*loopsize`). 읽기 전용 스텐실 입력은 공유메모리와 레지스터에 순환 캐시한다. `optvars`를 비워 두면 접근 횟수가 많은 배열부터 `MAX_AUTO_OPTVARS`개를 자동으로 고르고, 한 점만 읽는 배열은 제외한다. 2-index 커널에서는 공유메모리 옵션을 쓸 수 없다.
3. **@hide_communication** (`src/ParallelKernel/hide_communication.jl`): 경계 폭 영역을 먼저 계산해 경계 조건과 헤일로 통신을 시작하고, 그동안 내부를 계산한다. 함정이 둘 있다. 블록 안의 배열 브로드캐스트는 기본 스트림에서 돌아 겹침을 깬다. `computation_calls>1`은 경계 계산이 내부 점에 의존하면 결과가 틀린다.
4. **T_eff 지표** (`docs/src/miniapps.md`): A_eff는 2×(매 반복 갱신하는 필드) + (고정 필드)이고, 다시 계산할 수 있는 필드는 셈에서 뺀다. T_eff = A_eff / t_it를 memcopy 상한과 비교한다.
5. **Enzyme GPU AD** (`src/AD.jl`): `autodiff_deferred!`로 커널 자체를 역방향 미분한다.

## 반면교사
- GPU Array 브로드캐스트 스텐실은 연산마다 커널과 임시 배열이 생긴다. 직접 쓴 커널보다 약 20배 느리다.

## 학습에 쓰는 법
- 격자 환경 커널: z 루프를 스레드 안으로 넣고 레지스터 캐시를 쓴다.
- 커널 품질은 FLOP/s가 아니라 T_eff로 판정한다.
- 다중 GPU 환경 분할: 경계 먼저 계산하고 통신은 숨긴다.
- 미분 가능 시뮬: 커널 단위 AD로 역전파를 만든다.

## 출처
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/memopt.jl
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/ParallelKernel/hide_communication.jl
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/AD.jl
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/docs/src/overview.md
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/docs/src/miniapps.md
