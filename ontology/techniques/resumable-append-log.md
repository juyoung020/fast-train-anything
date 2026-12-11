# 몬테카를로 입출력을 행 단위 로그로 쓰고 완료 인덱스를 읽어 중단 지점부터 이어 실행 (`resumable-append-log`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- 근거: [rocketpy/simulation/monte_carlo.py · _checkpoint_rows, _append_simulation_record, _refuse_logs_missing_a_simulation](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/monte_carlo.py)
- 학습에 쓰는 법: 긴 평가·데이터 생성 작업을 인덱스 로그로 체크포인트해 중단 후 남은 것만 돈다.
- 함정: 죽은 워커가 인덱스를 잡고 기록 못 한 경우를 로그 대조로 검출

