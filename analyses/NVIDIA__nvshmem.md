# NVIDIA/nvshmem 분석

커밋 213046a97553aec744ec41caa7b1eb77dfba806b

## 개요
OpenSHMEM 기반 GPU 분할 전역 주소 공간(PGAS). 대칭 힙에 잡은 버퍼를 호스트·스트림·**커널 안**에서 put/get/원자/신호/집합으로 접근. IBGDA 전송은 GPU 가 NIC 를 직접 운전한다.

## 속도 주장
README 에 수치 없음.

## 기법
### GPU 주도 RDMA (gpu-initiated-rdma)
`ibgda_device.cuh::ibgda_post_send`: WQE 를 쓴 뒤 `atomicMax` 로 prod_idx 를 올리고, 실제로 커진 경우에만 장벽 → 도어벨 레코드 갱신 → 장벽 → BlueFlame 레지스터에 release 저장.

### 원자 슬롯 예약 (atomic-ring-slot-reservation)
`ibgda_reserve_wqe_slots`: `atomicAdd(resv_head, num_wqes)` 한 번으로 연속 구간 예약, "마지막 슬롯이 비면 앞 슬롯도 비었다" 는 단조성으로 한 번만 대기. CTA 간 공유가 아니면 `atomicAdd_block`.

### 워프 합치기 (warp-coalesced-requests)
`__match_all_sync` 로 워프 전원이 같은 PE 인지 확인 → 레인 0 만 QP 조회 → `__shfl_sync` 로 배포. WQE 도 워프 단위 inline 합치기(`ibgda_write_rdma_write_inl_wqe_combine_warp`).

### 대칭 힙 (symmetric-heap-pgas)
모든 PE 의 같은 오프셋 → 원격 주소 = 기준 + 오프셋.

## 검증·측정
perftest/device, perftest/host 의 지연·대역폭 프로그램.

## 학습에 쓰는 법
GPU 경험 버퍼 append(원자 예약), 워프 집계 원자 연산, 다중 GPU 헤일로 put 에 원리 적용.

## 출처
- https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh
- https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/README.md
