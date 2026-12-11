# facebookresearch/nevergrad

## 개요
Meta 의 기울기 없는 최적화 라이브러리. 성능 관점 핵심은 (1) 문제 성질·예산·병렬도로 알고리즘을 고르는 NGOpt, (2) ask/tell 비동기 병렬 실행과 적응형 폴링. relevance partial: 학습 자체 가속보다 HPO·블랙박스 탐색 효율.

## 기법
1. **NGOpt 자동 선택 (problem-class-algorithm-dispatch)**: 잡음+이산→DiscreteOnePlusOne/CMA, 실잡음 연속→TBPSA, 워커>예산/5 →MetaRecentering/NaiveTBPSA, 순차 큰 예산 고차원→ChainCMAPowell, 작은 예산→Cobyla/OnePlusOne, 그 외 MetaCMA/DE.
2. **정상상태 병렬 (async-parallel-trial-workers)**: batch_mode=False 면 빈 슬롯마다 즉시 ask.
3. **적응형 폴링 (adaptive-poll-interval)** — 동기화 줄이기: Sleeper 가 최근 작업 시간 평균/10 만큼 잠.

## 학습에 쓰는 법
보상 가중치·커리큘럼 파라미터처럼 미분 불가 탐색에 NGOpt + 워커 수 지정. 병렬도가 크면 알고리즘이 바뀐다는 점에 유의.

## 출처
- https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/optimization/optimizerlib.py
- https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/optimization/base.py
- https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/common/tools.py
