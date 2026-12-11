# deepseek-ai/3FS 분석

커밋 e23f2af4a0c39a4270888737a35a7327a5e59a5d · relevance partial

## 개요
AI 학습·추론용 분산 파일 시스템. 데이터로더·체크포인트·KV 캐시를 같은 저장 계층으로.

## 속도 주장
| 항목 | 값 | 조건 |
|---|---|---|
| 총 읽기 | 약 6.6 TiB/s | 180 저장 노드, 500+ 클라이언트 |
| GraySort | 110.5 TiB, 30분 14초 (3.66 TiB/분) | 25+50 노드 |
| KVCache 읽기 최고 | 40 GiB/s | 400Gbps 클라이언트 |

## 기법
- **무작위 접근으로 셔플·프리페치 제거 (random-access-storage-no-shuffle)**.
- **USRBIO 사용자 공간 링 (user-space-io-ring)**: io_uring 같은 공유메모리 링 + IB 등록 공유 버퍼, io_depth 일괄 발행.
- **NUMA 배치 (numa-irq-pinning)**.
- 검증: P 언어 형식 명세.

## 출처
- https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/README.md
- https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/lib/api/UsrbIo.md
