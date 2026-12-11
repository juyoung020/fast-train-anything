# facebookincubator/AITemplate — 템플릿 기반 추론 컴파일러

커밋 `42a765e0b530230bd9e2cd37c03200ac4aace2e8`. memory_planning.py·융합 패스를 읽음. relevance partial(추론 전용, 활동 감소).

## 기법
1. **크기 우선 탐욕 메모리 배정** (`liveness-buffer-reuse`, 기존) — 사용 구간 기록을 크기 내림차순으로 겹치지 않는 최저 오프셋에, 뷰는 원본 오프셋 공유.
2. **permute+GEMM 패턴 융합** (`pattern-match-subgraph-fusion`, 기존).

## 출처
- https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/memory_planning.py
- https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/fuse_permute_bmm_and_gemm.py
