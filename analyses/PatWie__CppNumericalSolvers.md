# PatWie/CppNumericalSolvers (cppoptlib)

## 개요
Eigen 헤더 전용 C++17 최적화 라이브러리. CRTP 함수 정의, 표현식 템플릿으로 목적 합성, L-BFGS(More-Thuente/Hager-Zhang 라인서치), L-BFGS-B, 신뢰영역 Newton, 증강 라그랑지안. relevance: partial(시스템식별·궤적최적화의 내부 솔버).

## 속도 주장
| 주장 | 출처 |
|---|---|
| 376 문제 중 1위 230(다음 라이브러리의 2배), 수렴률 95%, 평균 nfev 최저 | README.md (벤치는 별도 저장소) |

## 기법 (`include/cppoptlib/solver/lbfgs.h` 주석에 근거)
1. **상대 곡률 검사** s·y > eps·|s||y|: 이전 cautious 기준은 MGH 10 Meyer 에서 유효 쌍 76% 거부.
2. **rho 삽입 시 캐시**: 반복마다 내적 2회/쌍 제거 + 절대 검사로 쌍을 버리던 버그 제거.
3. **스크래치 버퍼 사전 할당**: 2~50차원에서 반복당 할당이 실행시간 ~10%.
4. **전처리 버퍼는 2차 분기 안에서만**: 1차 문제 ~5% 절약.
5. **라인서치 마지막 평가 재사용**: 중복 평가 0.
6. **전처리는 two-loop 중심에만**(Morales-Nocedal), 없으면 gamma 스케일.
7. **첫 스텝 1/|d|, 이후 alpha=1**.
8. **NaN 가드**: 마지막 유한 상태 반환.
9. **이중 종료**(기울기 노름 + plateau) 기본/보수 프리셋 (`progress.h`).
10. **CRTP + 컴파일 차원**, 11. **유한차분 기울기 검사 유틸**.

## 반면교사
이전 구현의 과격한 cautious update, 절대 eps 검사.

## 학습에 쓰는 법
작은 파라미터 피팅(시스템 식별, 보정)에서 L-BFGS 구현 시 할당 제거·상대 곡률 기준·평가 캐시를 그대로 적용.

## 출처
- https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h
- https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/README.md
- https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/progress.h
