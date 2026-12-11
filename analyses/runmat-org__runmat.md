# runmat-org/runmat 분석 (relevance: partial)
MATLAB 문법 런타임(Rust, 경로 3.6만). 커밋 `6bd84db`. accelerate·benchmarks 위주로 읽음. 저장소 안 정량 속도 주장은 확인 못 함(벤치 결과는 외부 생성).

## 기법
1. **연산 사슬 융합** `crates/runmat-accelerate/src/fusion*` — WGSL 셰이더 생성, matmul·리덕션 경계 분리. admission 관측을 커널 시간과 분리.
2. **보정 비용 모델 자동 오프로드** `native_auto.rs::ThresholdConfig` — CPU 원소당 1e-7 s, matmul FLOP당 2.5e-11 s 기본값, 작은 배치(≤8차원·≥1M 원소 규칙) 판단, 보정 디스크 저장·버전.
3. **GPU 상주 추적** `fusion_residency.rs`.
4. **다언어 동일성 벤치** `benchmarks/.harness/run_suite.py` — 정규식 parity, 크기 스윕.

## 학습에 쓰는 법
작은 개체 수는 CPU·큰 개체 수는 GPU로 가는 자동 배치, 보상 후처리 융합, 포팅 벤치에 parity 묶기.

## 출처
- https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/native_auto.rs
- https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion_residency.rs
- https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/benchmarks/README.md
