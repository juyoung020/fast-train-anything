# pranjalssh/fast.cu — H100 BF16 GEMM으로 cuBLAS 넘기기 (작업 기록 코드)

## 개요
한 사람이 H100 BF16 GEMM을 12단계(matmul_1~12.cuh)로 처음부터 써서 cuBLAS를 넘긴 코드. 블로그 "Outperforming cuBLAS on H100: a Worklog"(https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)와 짝. 최종 커널 하나에 Hopper 전용 요령(TMA, mbarrier, wgmma, setmaxnreg, 클러스터 멀티캐스트, 지속 커널, stmatrix 에필로그)이 다 들어 있어 "레지스터·메모리 계층까지 내려간 GEMM"의 가장 짧은 교과서. GB300 NVFP4 10단 사다리와 엄격한 벤치 모드도 있다.

## 속도 주장
| 대상 | 값 | 기준 | 조건 |
|---|---|---|---|
| BF16 GEMM N=4096 | 763 TFLOPS | cuBLAS 716 | H100, fp32 누산 |
| BF16 GEMM N=8192 | 808 TFLOPS | cuBLAS 795 | H100 |
| int 합 2^30 | 3240 GB/s | cub 3193 GB/s | H100 |

## 기법
### 1. TMA + mbarrier 생산자/소비자 (warp-specialized-producer-consumer)
- 병목: HBM 지연과 텐서코어 공회전.
- 구현: 워프그룹 0의 스레드 1개가 `cp.async.bulk.tensor.3d` 로 A/B 타일을 QSIZE 단 링에 넣고 `mbarrier.arrive.expect_tx` 로 바이트 수 등록. 소비자 워프그룹은 `mbarrier.try_wait.parity` 로 full을 기다리고 계산 후 empty에 도착.
- 함정: 64열 초과 타일은 3D 텐서맵(64, row, col/64)으로만 가능(저자 주석 "Hope this gets documented"). 링 한 바퀴마다 위상 비트 p를 뒤집는다.

### 2. setmaxnreg 레지스터 재분배 (warpgroup-register-reallocation)
생산자 24~32개로 줄이고(`setmaxnreg.dec`) 소비자 160~256개로 늘림(`setmaxnreg.inc`). m64n256 fp32 누산기는 스레드당 128 레지스터라 이것 없이는 스필.

### 3. wgmma 비동기 텐서코어 (wgmma-async-warpgroup-mma)
공유메모리 디스크립터(주소>>4, LBO 16, SBO 1024, 비트62 = 128B 스위즐)로 `wgmma.mma_async.m64n256k16.f32.bf16.bf16` 발행. 첫 k만 ScaleD=0을 템플릿 인자로 줘 누산기 초기화 분기를 컴파일 시점에 없앰. `wgmma.fence` → 여러 wgmma → `commit_group` → `wait_group 0`.

### 4. 클러스터 TMA 멀티캐스트 (tma-multicast-cluster)
CLUSTER_M×CLUSTER_N 블록이 같은 A행/B열 타일을 `.multicast::cluster` 로 한 번만 읽어 여러 SM의 smem에 동시에 씀. 소비자는 `mapa.shared::cluster` 로 다른 CTA의 empty 배리어에 도착.

### 5. 지속 커널 + Hilbert 순서표 (persistent-tile-scheduler, l2-tile-rasterization-swizzle)
그리드 = SM 수(132). 호스트가 Hilbert 곡선으로 SM별 타일 목록(최대 128개)을 만들어 GPU에 올리고, 블록은 `schedule.next()` 로 꺼내 씀. 이웃 타일이 시간적으로 붙어 L2 재사용이 오름. NVFP4 r9는 L2 쪽(side) 소유권까지 고려한 순서표.

### 6. stmatrix + TMA 저장 에필로그 (stmatrix-tma-epilogue)
누산기 fp32→bf16 변환 후 `stmatrix.m8n8.x4.trans` 로 소비자당 8원소 패딩된 smem에 쓰고, named barrier(`bar.sync id,128`) 후 스레드 1개가 TMA 저장. wgmma 누산기 레이아웃과 stmatrix 레이아웃이 BF16에서 일치한다는 PTX 문서 근거가 주석에 있음.

### 7. 합 축약 (warp-shuffle-reduction)
int4 벡터 적재 + 스레드당 Batch개 누적 + `__shfl_down_sync` 워프 축약 + 워프 합을 smem 32칸 → 마지막 워프 축약 + atomicAdd. cub보다 1.5% 빠름.

### 8. 벤치 프로토콜 (interleaved-ab-measurement)
NVFP4: 입력 회전, 우리/cuBLASLt 순서 번갈아 5짝 라운드, SM 클럭 1305MHz 고정 모드, 60초 지속 모드, 측정마다 L2 256MiB 비우는 모드. 측정 전 정확도·결정성 검사 필수.

## 검증·측정
- H100: cuBLAS 결과와 원소 비교(첫 실행이 워밍업), cudaEvent 8회 평균.
- NVFP4: 매 실행 정확도·결정성 게이트 후 벤치, `--check-only`.

## 반면교사
- 텐서맵·스케줄 표를 크기 캐시 + assert로 처리 → 다른 크기에선 바로 실패. 학습 코드에 넣을 땐 모양별 캐시 사전으로.

## 학습에 쓰는 법
정책·가치망이 큰(폭 ≥ 1024) 학습에서 GEMM이 지배적이면 이 구조(TMA 링 + wgmma + 재분배)가 상한. 작은 MLP(폭 64~256)는 텐서코어 이전에 메가커널·레지스터 상주가 먼저.

## 출처
- https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh
- https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/sum.cu
- https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/README.md
- https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul.cu
