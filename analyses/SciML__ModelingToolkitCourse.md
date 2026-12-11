# SciML/ModelingToolkitCourse 분석

- 커밋 caf41b7ca6ed2c5a3ee2c97be511d690709adc9e / 별 52 / MIT / relevance: partial

## 개요
강의 8개(lecture1~8): 비인과 모델링, 유압(강성), 비강성 RK 이론, 강성/DAE 해법, 디버깅, 희소행렬·구조 특이성, 지표 축소·tearing. 코드는 강의 예제.

## 기법(원리)
1. **차수·스텝 균형** (lecture3): 작업량=f 평가 수, LTE≈TOL 이 되도록 h 최대화, 최적 차수 실무 3~9.
2. **제자리 RHS + remake** (lecture1).
3. **컴플라이언스 정규화** (lecture6): 질량 없는 강체 줄 → 강성 줄로 바꿔 해 유일성 확보.
4. 구조적 비특이성·Pantelides·TearingState(lecture7·8) — MTK 본체 분석 참조.

## 학습에 쓰는 법
학습 시뮬 적분기 선택 시 "같은 오차에서 f 평가 수"로 비교(matched-accuracy), 구속 특이성은 컴플라이언스로.

## 출처
- https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture3.md
- https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture6.md
- https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture1.md
