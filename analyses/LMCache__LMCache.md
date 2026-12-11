# LMCache/LMCache — KV 캐시 계층

## 개요
서빙 엔진 옆에 붙어 KV 를 계층 저장·재사용. TTFT 감소가 목표(README).

## 기법
1. **계층 오프로드** — `lmcache/v1/memory_management.py`: 고정 메모리 할당 함수를 shm·hugepage·NUMA 조합으로 고름. GDS(cuFile) 백엔드.
2. **융합 청크 전송** — `csrc/cuda/mem_kernels.cu` FusedTransferPack: 청크 포인터·길이 묶음을 by-value 커널 인자(4KB)로, blockIdx.z 로 청크 선택.
3. **이중 슬롯 겹치기** — `blend_kernels.cu` execute_cb_retrieve_plan: 스테이징은 풀 스트림, 계산은 호출자 스트림, copy_done[2]/compute_done[2] 짝홀 이벤트.
4. **CacheGen 압축** — `ac_enc.cu` encode_kernel: (층, 채널)당 스레드 하나 산술 부호화.
5. **CacheBlend** — 비접두사 재사용 + 선택 재계산.

## 출처
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/lmcache/v1/memory_management.py
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/mem_kernels.cu
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/blend_kernels.cu
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/ac_enc.cu
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/README.md
