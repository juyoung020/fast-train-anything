# microsoft/mup

## 개요
μP(Maximal Update Parametrization)·μTransfer 공식 구현. 아이디어: 폭이 커져도 각 층 활성값 갱신 크기가 일정하도록 초기화·승수·lr 을 폭 배수로 보정하면, 작은 모델에서 찾은 최적 하이퍼파라미터가 큰 모델에서도 최적. 2024-07 archived.

## 속도 주장
코드 차원 수치 없음. 이득은 "큰 모델 HPO 를 작은 모델 HPO 로 대체" 라는 HPO 비용 절감.

## 기법
### 1. 폭 보정 규칙 (mup-width-hparam-transfer)
```python
# MuAdam: 두 차원이 '무한'(폭)인 행렬
group['lr'] /= width_mult;  group['weight_decay'] *= width_mult   # decoupled 아니면
# MuReadout.forward
return super().forward(self.output_mult * x / self.width_mult())
# 어텐션: query @ key.T * 8 / d   (1/sqrt(d) 대신)
```
- infshape: base·delta 모델 형상 비교로 어느 차원이 폭인지 자동 판정.
- SGD 계열은 다른 규칙(벡터 lr ×width, 행렬 lr ÷ fan_in/fan_out 비).

### 2. coord check (coord-check-verification)
forward hook 으로 층별 출력 l1/std 를 폭·스텝별 기록 → 폭이 늘면서 곡선이 폭발/소멸하면 버그. 큰 lr 로 검사.

### 3. 0 초기화 readout (zero-init-readout)

## 학습에 쓰는 법
- 정책망을 키울 계획이면 처음부터 μP(또는 Muon 류 형상 보정)로 매개변수화하고 작은 폭에서 HPO.
- 확장 전 coord check 를 5분짜리 사전검사로.

## 출처
- https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/optim.py
- https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/layer.py
- https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/coord_check.py
- https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/README.md
