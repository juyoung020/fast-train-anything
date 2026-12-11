# nasa/SROMPy

## 개요
확률적 축소모델(SROM): 입력 확률벡터를 m 개 가중 표본으로 근사, 그 표본에서만 모델을 돌려 출력 통계·대리모델(`SROMSurrogate`)을 얻음.

## 속도 주장
없음.

## 기법
1. **SROM 근사** — `srom/SROM.py`, 목적함수 `optimize/ObjectiveFunction.py`(모멘트·CDF·상관 가중 오차).
2. **해석 기울기** — `optimize/Gradient.py`, SSE 한정.
3. **MPI 다중 시작** — `Optimizer.__run_optimization_loop`: 랭크 시드, CPU당 시험 수, 최선 gather.
4. **순차/공동 최적화** — `joint_opt` 플래그.

학습 활용: 도메인 랜덤화 분포를 소수 가중 표본으로 대표.

## 출처
- https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Optimizer.py
- https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Gradient.py
- https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/srom/SROM.py
