# 평가마다 폴더·CSV 기록, 재시작 파일에서 최적 개체로 재개 (`restart-from-population-folder`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- 근거: [glennopt/base/optimizer.py · Optimizer.append_restart_file](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/optimizer.py), [glennopt/base/optimizer.py · Optimizer.read_population](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/optimizer.py)
- 학습에 쓰는 법: 장시간 탐색은 개체·세대 단위로 디스크 기록해 중단 후 그대로 재개.
- 함정: 평가 파라미터 수를 바꾸면 재시작 파일 열 수가 안 맞아 예외

