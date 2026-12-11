# 데이터 병렬 기울기 all-reduce 대신 저랭크 행렬만 동기화(PowerSGD 계열, 결과 동일) (`low-rank-compressed-dp-sync`)

- 분류: `communication-overlap`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/dion.py · Dion](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion.py)
- 학습에 쓰는 법: 노드 간 대역폭이 좁은 다중 노드 학습에서 DP 통신량을 rank_fraction 비율로 줄인다.
- 함정: 모멘텀이 랭크마다 달라짐(decoupled momentum) — 체크포인트 전 synchronize_for_checkpoint() 필수
- 함정: DDP 에선 항상 no_sync() 로 backward

