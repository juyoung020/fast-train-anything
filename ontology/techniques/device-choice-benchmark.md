# CPU 8코어 대 GPU(A40/A5000) 스텝 시간을 재 전체 런 시간을 환산해 장치 선택 (`device-choice-benchmark`)

- 분류: `diagnose`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- 근거: [archive/ultrastick/cluster/bench_device.sbatch · === 3. full runs](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_device.sbatch)
- 학습에 쓰는 법: 11k 파라미터급 모델은 GPU 가 꼭 빠르지 않다 — 스텝 시간을 재서 전체 런 시간으로 환산해 고른다.
- 함정: 커리큘럼이 1 s 에서 시작하므로 5 s 지평선 기준 환산은 상한

