# 고정점 결합 반복을 IQN-ILS 준뉴턴 + 과거 시간창 열 재사용 + QR 필터로 가속 (`quasi-newton-coupling-reuse`)

- 분류: `warm-start-continuation`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [precice/precice](../../analyses/precice__precice.md)

- 근거: [src/acceleration/BaseQNAcceleration.cpp · timeWindowsReused / applyFilter / _qrV.reset](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/acceleration/BaseQNAcceleration.cpp), [src/acceleration/IQNILSAcceleration.cpp · R.triangularView<Upper>().solve(Q.transpose() * residuals)](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/acceleration/IQNILSAcceleration.cpp)
- 학습에 쓰는 법: 암시적 결합(물리-제어, 다중 해석기) 반복 횟수를 이전 스텝의 차분 정보를 재활용해 줄임
- 함정: 열이 거의 선형종속이면 ill-conditioning 경고, 필터(QR1/QR2/QR3)가 열 삭제
- 함정: 전처리기 갱신 시 QR 재계산 필요(requireNewQR)

