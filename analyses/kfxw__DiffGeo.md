# kfxw/DiffGeo — 잠재 확산 익형 생성 (relevance: partial)

## 개요
AIAA J. 2026 논문을 공개한 코드다. 오토디코더로 UIUC 익형을 저차원 잠재공간에 넣고, 그 공간에서 x0 예측 확산 모델(β 선형 1e-4~2e-2, 1000 스텝)을 학습한다. 면적과 최대두께 목표는 샘플링할 때 기울기 가이던스로 맞춘다. 에이전트 스킬(`skills/diffgeo-airfoil-generation`)이 함께 들어 있다. 속도 수치는 없다.

## 기법
1. **잠재공간 설계 탐색**: 오토디코더 손실은 재구성 오차, 잠재 L2, 형상 평활 세 항이다. 설계 변수의 차원이 줄고 비실현 형상이 덜 나온다.
2. **기울기 가이던스** (`diffusion.py::sample_loop`): 역과정의 매 스텝에서 x0를 예측하고, 에너지를 계산해 `autograd.grad`로 x에 β_t·scale만큼 보정한다. 조건별로 다시 학습할 필요가 없다. 비용은 스텝마다 순전파·역전파가 한 번 더 드는 것이다(추정).
3. **장치 상주 데이터**: 잠재 데이터셋을 통째로 GPU 텐서로 두고 `torch.randint`로 인덱싱한다. DataLoader를 쓰지 않는다.

## 반면교사
- 학습 루프가 매 스텝 `float(loss.detach().cpu())`로 동기화한다(진행 표시용).

## 학습에 쓰는 법
- 형상이나 파라미터 설계 RL의 행동공간을 학습된 잠재공간으로 바꾼다.
- 조건부 생성은 재학습 대신 미분 가능한 제약 가이던스로 한다.

## 출처
- https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/diffusion.py
- https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_diffusion.py
- https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_autodecoder.py
