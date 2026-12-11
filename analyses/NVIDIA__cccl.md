# NVIDIA/cccl 분석

## 개요
CUB·Thrust·libcu++ 통합 저장소. CUB 는 GPU 병렬 프리미티브(scan·reduce·radix sort·histogram·select)의 표준. 읽은 커밋 `4733e10`.

## 속도 주장
본문 수치 없음(nvbench 결과는 저장소 밖).

## 기법
1. **Decoupled look-back 단일 패스 스캔** (`agent/single_pass_scan_operators.cuh`) — 타일 상태 INVALID(99)/PARTIAL(100)/INCLUSIVE(101). 워프의 32레인이 선행 타일 32개를 동시에 보고(`ProcessWindow`), INCLUSIVE 가 나올 때까지 창을 32씩 뒤로.
   ```cpp
   while (__all_sync(0xffffffff, predecessor_status != SCAN_TILE_INCLUSIVE)) {
     predecessor_idx -= warp_threads; ProcessWindow(...);
     exclusive_prefix = scan_op(window_aggregate, exclusive_prefix);
   }
   ```
2. **백오프 지연** — `fixed_delay_constructor_t<628,520>` 등 아키텍처별 튜닝 상수, 지수·지터 변형, `__nanosleep`.
3. **워프 리덕션** — `redux.sync` 지원 시 하드웨어 명령, 아니면 셔플.
4. **BlockLoad/BlockExchange** — 스트라이프 ↔ blocked 전치, 벡터화 로드 변형.
5. **튜닝 정책 표 + nvbench**.

## 검증·측정
`cub/test`(Catch2), `cub/benchmarks`(nvbench).

## 반면교사
- 룩백은 블록 실행 순서 가정 → 타일 번호를 동적 atomic 으로 받아야 함(정적 blockIdx 쓰면 교착 위험).

## 학습에 쓰는 법
GAE·할인 리턴(역방향 스캔), 종료 개체 압축, 보상 합계는 CUB 블록/장치 프리미티브로. GPU 안 플래그 대기는 nanosleep 백오프.

## 출처
- https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/agent/single_pass_scan_operators.cuh
- https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/device/dispatch/tuning/tuning_scan.cuh
- https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/warp/specializations/warp_reduce_shfl.cuh
- https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/block/block_load.cuh
