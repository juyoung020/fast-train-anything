# NVIDIA/warp — 시뮬레이션용 파이썬→CUDA 커널 프레임워크

## 개요
`@wp.kernel` 파이썬 함수를 C++/CUDA로 코드 생성 → NVRTC/clang JIT. 자동 미분(역방향 커널 생성), 해시 커널 캐시, BVH·hashgrid·mesh 쿼리, tile API(블록 협력: matmul, Cholesky, LDLT, LU, FFT, scan, radix sort), CUDA graph와 조건 노드. MuJoCo Warp·Newton이 이 위에서 돈다.

## 속도 주장
저장소 코드에서 수치 없음(ASV 벤치는 저장소 밖 결과).

## 기법
### 1. 레지스터 블록 외적 GEMM (register-blocked-outer-product-gemm)
`tile_matmul.h::scalar_matmul`:
```cpp
constexpr int BM = (blocks_8x4 >= min_blocks_75) ? 8 : (blocks_4x4 >= min_blocks_75) ? 4
                 : (blocks_4x2 >= min_blocks_75) ? 4 : (blocks_2x2 >= min_blocks_full) ? 2 : 1;
T sum[BM][BN];                    // 누산기 레지스터
if constexpr (K <= 32) { /* 완전 언롤 */ }
sum[si][sj] = muladd<T>(a_reg[si], b_reg[sj], sum[si][sj]);
```
- 연산 강도(로드당 FMA) ≥1.33인 4×2 이상은 스레드 활용률 75%까지 허용, 2×2·1×1은 100% 요구.
- 행·열 오프셋은 K 루프 밖에서 미리 계산, `__restrict__`, 정렬되면 경계 검사 `if constexpr` 제거.
- 주석: 작은 타일에서는 cuBLASDx보다 빠를 수 있음(LTO·launch 준비 비용 없음), 교차점은 직접 벤치.

### 2. 128비트 벡터 복사 조건 (vectorized-128bit-tile-copy)
마지막 축 바이트 % 16 == 0, 전역 주소 16B 정렬, 바깥 stride 16B 배수일 때만 float4 경로.

### 3. 결정적 원자 연산 모드 (deterministic-atomics-scatter-sort)
- 패턴 A(누적, 반환값 미사용, float): scatter → 정렬 → 리덕션.
- 패턴 B(카운터 할당, 반환값 사용): 기록 → 정렬 → scan → 실행 2패스.
- 정수 누적은 그대로(이미 결정적, 오버헤드 0). RUN_TO_RUN / GPU_TO_GPU 두 수준.

### 4. 커널 데코레이터 옵션
`launch_bounds`, `cuda_max_registers`(`__maxnreg__`, CUDA 12.4+), `enable_cuda_smem_spilling`(CUDA 13+), `cluster_dim`(Hopper), `enable_backward=False`, `grid_stride`, 모듈 `fast_math`·`max_unroll`.

### 5. CUDA graph
`ScopedCapture` / `capture_launch`, `capture_while`·`capture_if` 장치 조건 노드(MuJoCo Warp 솔버가 사용).

## 학습에 쓰는 법
- 시뮬 커널 안 작은 신경망: 레지스터 블록 GEMM.
- 재현성 디버깅 시 결정 모드 on, 성능 측정 시 off.
- 미분 안 하는 롤아웃 커널은 `enable_backward=False`.

## 반면교사
- tile 기능 목록에 cp.async 파이프라인·TMA가 아직 없다고 스스로 표시 → 큰 GEMM은 libmathdx 경로가 맞음.

## 출처
- https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile_matmul.h
- https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile.h
- https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py
- https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/design/deterministic-execution.md
