# 이력 파일로 핫스타트 — 이전 실행의 평가를 순서대로 재생 (`history-hotstart-replay`)

- 분류: `warm-start-continuation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pyOpt_optimizer.py · _setHistory / _masterFunc (hotStart.pointExists(callCounter), np.isclose 로 x 일치 확인)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimizer.py), [pyoptsparse/pyOpt_history.py · History](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_history.py)
- 학습에 쓰는 법: 중단된 비싼 시뮬 기반 최적화를 처음부터 다시 돌릴 때 이전 평가를 공짜로 재생해 이어 간다.
- 함정: x 가 이력과 어긋나는 순간 재생 중단, 이후는 실제 평가 — 최적화기가 결정적이어야 효과
- 함정: storeHistory==hotStart 면 파일을 임시 복사해 덮어쓰기 방지

