# google-research/tuning_playbook

## 개요
Google Brain·Harvard 저자들의 "Deep Learning Tuning Playbook". README.md 한 파일(약 2,150줄), 코드 없음. 학습 속도와 직결되는 부분은 배치 크기 선택, 스텝 수 결정, 짧은→긴 라운드 튜닝, 입력 파이프라인, 주기 평가, 체크포인트, 불안정성 처방.

## 속도 주장
수치 없음. 핵심 주장은 "가속기가 포화되기 전엔 배치를 2배로 하면 처리량도 2배여야 하고, 아니면 IO·동기화 병목" 이라는 진단 규칙.

## 기법
### 1. 처리량 비례 배치 선택 (throughput-scaling-batch-size-selection)
```
time per step = (batch size) / (training throughput)
training time = (time per step) x (total number of steps)
```
- 2의 거듭제곱 배치로 몇 스텝씩 돌려 메모리 한계·처리량 측정.
- 스텝 시간이 배치와 무관하게 일정한 구간까지만 배치를 키움 → 그 뒤는 병목(gpu-idle 신호).
- 임계 배치까지는 배치 2배 = 스텝 절반(perfect scaling). 학습 시간을 최소화하는 배치 = 스텝 수가 아직 줄어드는 가장 큰 배치.
- Gradient accumulation 은 처리량 이득이 없으니 피하라(반면교사).

### 2. 준무작위 탐색 (quasi-random-exploration-search)
탐색 단계는 목적이 통찰이라 비적응 저불일치 탐색: 병렬 투척·실패 시도 견딤·사후 재분석·탐색 공간 재정의가 쉬움. 활용 단계에서만 BO.

### 3. lr 스윕으로 max_train_steps (lr-sweep-max-steps-estimate)
상수 lr 그리드 → 가장 빨리 훈련셋을 완벽히 맞춘 시도의 스텝 수 = 초기 N.

### 4. 라운드별 스텝 증가 (multi-round-increasing-step-tuning)
계산 제약 시 라운드1 = 실제 길이 ~10% 짧은 시도로 모델·옵티마이저 하이퍼파라미터, 라운드2 = 소수 좋은 점만 실제 길이. lr decay 류는 짧은 지평 편향으로 전이가 약함.

### 5. 주기 평가 축소 (sampled-periodic-eval-set) — 후처리 축소
- 스텝 간격으로 평가(시간 간격 X).
- 평가 배치 ≥ 학습 배치(활성값 저장이 없어 예제당 메모리 적음).
- 전체 오프라인 평가셋 대신 편향 없는 표본; 전체와 skew 없는지 검사, 반복 사용 과적합 주의.

### 6. 사후 최고 체크포인트 (retrospective-best-checkpoint)
고정 스텝 끝까지 돌리며 최고 N개 보관 → 끝나고 선택. 능동적 조기 종료 불필요.

### 7. 입력 파이프라인 점검표 (input-pipeline-profile-checklist) — 전처리 축소·동기화 제거
비동거 데이터 IO, 비싼 온라인 전처리(오프라인 1회로), **메트릭 장치→호스트 동기화가 prefetch 를 막는 숨은 장벽**, 미사용 특성 조기 제거, prefetch, 생성 작업 복제(tf.data service).

### 8. 불안정 처방 사다리 (instability-fix-ladder)
최적 lr 이 실행 가능 경계에 붙으면 불안정 의심 → 5~10배 lr 로 손실 급등 확인 → warmup(초기 불안정) → gradient clipping → 옵티마이저 변경 → pre-norm(x + f(Norm(x)))·잔차 0 초기화 → 마지막에 lr 하향. 더 큰 lr 을 버티게 해 학습을 빠르게 유지하는 쪽이 우선.

## 학습에 쓰는 법
- env 수·롤아웃 길이를 배치로 보고 SPS 가 비례하지 않는 지점에서 동기화 병목부터 찾기.
- 몇 시간짜리 RL 시도는 짧은 라운드로 거르고 최종 후보만 길게.
- 검증 대전은 고정 표본·스텝 간격으로, 최고 N 체크포인트 사후 선택.
- 루프 안 loss.item()·print 같은 호스트 동기화가 prefetch·비동기 실행을 깨는지 점검.

## 출처
- https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md
