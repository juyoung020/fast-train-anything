# PyCOMPSs @task 로 축소·보간 오프라인 단계를 작업 병렬 (`task-parallel-offline-stage`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mathLab/EZyRB](../../analyses/mathLab__EZyRB.md)

- 근거: [ezyrb/parallel/pod.py · @task(target_direction=INOUT) fit](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/parallel/pod.py), [ezyrb/parallel/reducedordermodel.py · compss_wait_on](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/parallel/reducedordermodel.py)
- 학습에 쓰는 법: 대리모델 교차검증(k-fold)처럼 독립 작업이 많은 오프라인 단계를 클러스터 작업 그래프로 나눈다.
- 함정: pycompss 없으면 task 데코레이터를 무동작으로 대체

