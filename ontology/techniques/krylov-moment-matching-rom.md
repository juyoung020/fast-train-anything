# Arnoldi(일방·쌍대·유리·MIMO)로 보간점 모멘트 매칭 ROM, 불안정 시 r-1 재시작 (`krylov-moment-matching-rom`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- 근거: [sharpy/rom/krylov.py · Krylov (algorithm, frequency, r, restart_arnoldi)](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/krylov.py), [sharpy/rom/utils/krylovutils.py · construct_krylov, mgs_ortho, lu_factor](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/krylovutils.py)
- 학습에 쓰는 법: 관심 주파수 대역(보간점)만 맞추는 저차 모델로 대리 동역학을 만든다.
- 함정: Krylov ROM 은 안정성 보장이 없어 restart_arnoldi 옵션으로 차수를 줄여 재시도

