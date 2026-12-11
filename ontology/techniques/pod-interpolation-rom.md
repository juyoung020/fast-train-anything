# 스냅숏 POD + 계수 보간(RBF/GPR/ANN)으로 비침투 대리모델 (`pod-interpolation-rom`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mathLab/EZyRB](../../analyses/mathLab__EZyRB.md)

- 근거: [ezyrb/reducedordermodel.py · ReducedOrderModel.fit, predict](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reducedordermodel.py), [ezyrb/reduction/pod.py · POD](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reduction/pod.py)
- 학습에 쓰는 법: 시뮬 기반 환경이 비싸면 대표 파라미터에서 스냅숏을 모아 POD+보간 대리 환경을 만들고 사전학습·HPO 에 쓴다.
- 함정: 파라미터 공간 밖 외삽은 보장 없음(test_error·kfold_cv_error 로 확인)

