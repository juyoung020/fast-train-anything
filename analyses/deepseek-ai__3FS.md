# deepseek-ai/3FS — Fire-Flyer File System

## 개요
SSD+RDMA 분산 파일시스템. 학습 데이터 임의 접근(셔플·프리페치 계층 불필요), 대규모 병렬 체크포인트, 추론 KV 캐시(DRAM 대체) 담당. 메타는 FoundationDB 위 무상태 서비스, 데이터는 CRAQ 체인 복제.

## 속도 주장
| 주장 | 조건 |
|---|---|
| 읽기 약 6.6 TiB/s | 180 스토리지 노드(2x200G IB, NVMe 16개), 클라이언트 500+ |
| GraySort 110.5 TiB 30분14초 = 3.66 TiB/min | 25 스토리지 + 50 계산 |
| KV 캐시 읽기 피크 40 GiB/s | 클라이언트 1x400G |
| (Fire-Flyer 논문) 체크포인트 노드당 >10 GiB/s, 5분 주기 | A100 클러스터 |

## 기법
1. **USRBIO (usrbio-shared-ring-zero-copy-io)**: FUSE 는 open/stat 만. 데이터는 공유 메모리 Iov(IB 등록은 데몬이)와 io_uring 형 링 Ior 로 일괄 제출(io_depth). 설계노트: FUSE 4KiB 읽기는 커널 스핀락 경합으로 약 400K/s 에서 정체. 스레드마다 링 하나 권장.
2. **CRAQ 읽기 분산 (craq-read-any-replication)**: 쓰기는 머리→꼬리 직렬, RDMA Read 로 데이터를 끌어옴, 청크 락, committed/pending 2버전. 읽기는 체인 아무 복제본. pending 이면 꼬리 질의 대신 특수 상태 반환→재시도/relaxed read.
3. **복구 중 트래픽 분산 (recovery-traffic-spread-chain-placement)**: 체인 테이블을 BIBD 로 짜(정수계획) 장애 SSD 의 읽기를 다른 모든 SSD 가 1/5씩 나눔.
4. 파일 청크는 라운드로빈 연속 체인 + 무작위 셔플로 배치, 클라이언트가 청크 ID·체인을 스스로 계산해 메타 서비스를 경로에서 뺌.
5. (DeepInfer QA) KV 캐시는 10+2 이레이저 코딩, 11 노드 동시 요청 후 아무 10개로 복원 — 꼬리 지연 헤징.

## 학습에 쓰는 법
작은 임의 샘플을 많이 읽는 로더: 링 일괄 제출. 체크포인트를 분 단위로 자주.

## 검증
specs/ 의 P 언어 명세, fio USRBIO 엔진 벤치.

## 반면교사
FUSE read 경로로 작은 임의 읽기(락 경합).

## 출처
- https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md
- https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/lib/api/UsrbIo.md
- https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/README.md
