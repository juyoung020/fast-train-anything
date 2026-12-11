# nasa/UQPCE

## 개요
비침투 PCE 대리모델 UQ 도구. OpenMDAO 컴포넌트(평균·분산·CDF·CVaR·Sobol)로 최적화 루프 안에서 사용.

## 속도 주장
없음.

## 기법
1. **PCE 대리모델** (`pce/_helpers.py::solve_coeffs`): 계수에서 평균(0차)·분산·Sobol 직접 계산 → 몬테카를로 대체.
2. **상수 선형 야코비안** (`mdao/coeffcomp.py`): `declare_partials(val=(XᵀX)⁻¹Xᵀ)`.
3. **단계적 항 선택** (`pce/stats/model.py`).

학습: 도메인 무작위화 강건성 평가를 소수 샘플 + PCE로.

## 검증·측정
단위 테스트, GMM 표본 검증 예제.

## 반면교사
- 샘플별 파이썬 루프 평가(첫 샘플 3번 평가).
- 정규방정식 + 명시적 역행렬.

## 출처
- https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/pce/_helpers.py
- https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/mdao/coeffcomp.py
- https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/pce/stats/model.py
