# 소수 가중 표본(SROM)으로 확률분포 근사, 모멘트·CDF·상관 오차 최소화 (`stochastic-reduced-order-model`)

- 분류: `model-reduction`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SROMPy](../../analyses/nasa__SROMPy.md)

- 근거: [SROMPy/srom/SROM.py · SROM](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/srom/SROM.py), [SROMPy/optimize/ObjectiveFunction.py · ObjectiveFunction](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/ObjectiveFunction.py), [SROMPy/srom/SROMSurrogate.py · SROMSurrogate](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/srom/SROMSurrogate.py)
- 학습에 쓰는 법: 도메인 랜덤화 파라미터 분포를 수천 표본 대신 수십 개 가중 표본으로 대표해 평가·학습 비용을 줄인다.
- 함정: SROM 크기가 작으면 꼬리 분포를 놓침

