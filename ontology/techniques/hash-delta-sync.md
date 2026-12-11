# 경로+해시 목록 비교로 추가·삭제·이동만 담은 델타 계산 (`hash-delta-sync`)

- 분류: `data-pipeline`
- 병목: `communication`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DroneDB/DroneDB](../../analyses/DroneDB__DroneDB.md)

- 근거: [src/library/delta.cpp · getDelta (sameHash, AddAction, RemoveAction)](https://github.com/DroneDB/DroneDB/blob/9bfa876a0c234cd95eb6dbffebabfb027f6e21d3/src/library/delta.cpp)
- 학습에 쓰는 법: 체크포인트·리플레이 데이터 원격 동기화 때 해시가 같은 항목은 전송하지 않는다

