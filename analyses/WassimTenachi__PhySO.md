# WassimTenachi/PhySO

## 개요
물리 단위를 지키는 기호 회귀(Φ-SO). RNN 이 식 토큰을 생성 → 데이터에 실행 → 보상 → 위험추구 정책경사. 단위·문법 사전이 행동 마스크로 들어가 무효 후보를 원천 차단. 탐색형 RL 의 샘플 효율 기법이 재료. relevance: partial.

## 속도 주장
없음(config0 "Light and fast" 같은 정성 표기뿐).

## 기법
1. **위험추구 엘리트 PG** (risk-seeking-elite-policy-gradient, 신규) — `learn/learn.py`: `n_keep = risk_factor*batch_size`, 상위만 학습.
2. **사전 행동 마스크** (grammar-prior-action-masking, 신규) — `physym/prior.py` `PhysicalUnitsPrior` 등 `PriorCollection`.
3. **배치 L-BFGS 상수 맞춤** (batched-lbfgs-free-constants, 신규) — `free_const.py`: n_steps=30, tol=1e-10 (틀린 식에 시간 상한).
4. **스택 실행** (stack-postfix-program-execution, 신규) — `execute.py`: 토큰 역순 스택, 데이터 축 torch 벡터화.
5. **병렬 모드 자동 판정** (parallel-mode-availability-check, 신규) — `batch_execute.py`: "병렬이 보통 더 느리다"고 명시, 기본 False.

## 반면교사
- 프로세스 병렬의 통신비가 작업보다 큼(스스로 인정).

## 출처
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/learn/learn.py
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/prior.py
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/free_const.py
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/execute.py
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/batch_execute.py
