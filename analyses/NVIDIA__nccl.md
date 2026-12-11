# NVIDIA/nccl 분석

커밋 351f33fd087e0c4d0cfb99f1c61dc13da7996c28 · 2026-12-12

## 개요
다중 GPU 집합 통신(all-reduce, all-gather, reduce-scatter, broadcast, send/recv)의 사실상 표준. 구조는 세 층:
1. **토폴로지·탐색**(src/graph): PCIe·NVLink·NVSwitch·NIC 를 그래프로 만들고 링·트리 경로와 채널 수를 정한다.
2. **비용 모델**(src/tuning): 알고리즘(Ring/Tree/NVLS/CollNet/PAT) x 프로토콜(Simple/LL/LL128) 마다 `지연 + 바이트/유효대역폭` 표를 만들고 메시지 크기마다 최솟값을 고른다.
3. **장치 커널**(src/device): 채널 = CTA 하나, 프로토콜별 Primitives 템플릿이 FIFO 칸 단위로 수신·감산·송신을 한 루프에서 한다.

## 속도 주장
저장소 README·문서에 고정 수치 없음(성능 수치는 nccl-tests 로 측정하는 구조).

## 기법

### 1. 깃발 동봉 프로토콜 LL / LL128 (flag-in-data-protocol)
- 병목: 작은 메시지에서 "데이터 썼다" 알림에 필요한 메모리 펜스 + 별도 깃발 쓰기 왕복.
- 구현: `prims_ll.h` 는 16B 저장(`st.volatile.global.v4.u32`)에 데이터 4B·깃발 4B·데이터 4B·깃발 4B 를 함께 넣는다. 수신 측은 16B 를 한 번에 읽어 깃발 둘이 기대값일 때까지 폴링. 16B 저장이 원자적으로 보이므로 펜스가 필요 없다.
- LL128(`prims_ll128.h`): 워프가 128B 줄을 쓰고 줄마다 마지막 8B(flagThread)만 깃발 → 유효율 120/128. `__any_sync` 로 워프 전체가 재적재 여부를 결정.
```cpp
load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);
needReload |= flagThread && (vr[u + 1] != flag);
} while (__any_sync(WARP_MASK, needReload));
```
- 효과(코드 상 모델): LL 대역폭 = busBw*0.5, LL128 = busBw*0.92 (src/tuning/ring.cc).
- 함정: LL128 은 128B 원자성이 보장되는 경로에서만 켜진다. 깃발 값이 순환하므로 끝에 슬라이스 전체를 깃발로 덮어쓰는 cleanup 이 있다.

### 2. 비용 모델로 알고리즘·프로토콜 선택 (alpha-beta-cost-model-select)
`ring.cc`: `busBw = bw * nChannels`, 프로토콜 계수 적용 후 `generalBandwidths = busBw * nRanks / nSteps`, 지연은 `(nSteps - nInterSteps)*intraLat + nInterSteps*interLat`. 트리 all-reduce 지연은 `2((nRanks/nNodes-1) intraLat + log2(nNodes) interLat)`. 작은 메시지는 트리·LL, 큰 메시지는 링·Simple 이 이긴다.
- 학습에 쓰는 법: 직접 짠 통신(예: 다중 GPU 시뮬 헤일로)에도 alpha(지연)·beta(대역폭)를 재서 크기별 경로를 고른다.

### 3. 슬라이스 FIFO 파이프라인 (sliced-step-fifo-pipeline)
버퍼를 `NCCL_STEPS` 칸으로 나누고, 송신 측은 원격 head 를 **캐시**(`sendConnHeadCache`)해 칸이 빌 때만 다시 읽는다. 데이터 공개는 `__threadfence_system()` (sm90+) 후 tail 증가. Simple 프로토콜은 `SlicePerChunk x StepPerSlice` 를 템플릿 상수로 받아 루프를 언롤.

### 4. 128비트 팩 감산·복사 (vectorized-reduce-copy-unroll)
`common_kernel.h::reduceCopyPacks`: hunk = Unroll x 32 x BytePerPack. 소스 0 을 Unroll 개 적재 → 소스 1..MinSrcs 를 적재·감산 → 목적지들에 저장. MinSrcs/MaxSrcs/MultimemSrcs 가 모두 템플릿 인자라 분기가 컴파일 시 사라짐. 크레딧을 volatile 로 폴링하므로 데이터도 volatile 적재(순서 보장).

### 5. 레지스터 재배치 지연 (deferred-register-shuffle)
LL128 의 flagThread 는 데이터 절반만 적재하므로 레지스터를 옮겨야 하는데, 이 shuffle 이 의존 스톨을 일으키므로 `loadRegsBegin`(적재 발행)과 `loadRegsFinish`(재배치)로 나누고, 그 사이에 원격 피어 데이터 폴링을 끼워 넣는다.

### 6. 토폴로지 탐색·NVLS
`src/graph/search.cc` 가 경로를 찾고, NVSwitch 가 있으면 `multimem.ld_reduce` 로 스위치에서 감산(NVLS). 소비자 GPU 에서는 해당 없음.

## 검증·측정
- 정확성·성능은 nccl-tests 저장소(busbw 지표). 문서는 nvbandwidth/nvloom/ib_write_bw 로 하드웨어 상한을 먼저 재라고 함.

## 반면교사
- 벤치 하나로 고른 NCCL_ALGO/PROTO 를 운영 고정: 문서가 비권장.

## 출처
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll.h
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll128.h
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/common_kernel.h
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/contrib/architecture/learning/en/math-and-performance.md
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/troubleshooting/performance_and_tuning.rst
