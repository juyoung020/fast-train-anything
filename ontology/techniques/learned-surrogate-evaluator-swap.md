# 고비용 해석기(xfoil)를 학습된 신경망 대리모델(neuralfoil)로 교체해 최적화 평가 (`learned-surrogate-evaluator-swap`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/oso-airfoils](../../analyses/sandialabs__oso-airfoils.md)

- 근거: [runfiles/neuralfoil_wrapper_noprint.py · run (import neuralfoil as nf)](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/neuralfoil_wrapper_noprint.py), [runfiles/README.md · run_nf_*.json vs run_*.json](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/README.md)
- 효과: claim: neuralfoil 은 노트북에서 24–48 시간, xfoil 은 128+ 코어 필요; source: runfiles/README.md; conditions: N_k=8, N_pop=200
- 학습에 쓰는 법: RL·설계 최적화에서 느린 시뮬을 학습된 대리모델로 바꿔 탐색하고, 최종 후보만 원 시뮬로 확인한다.
- 함정: 대리모델 최적해는 고충실도로 재검증 필요(추정)

