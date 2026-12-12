# 2D 가중치의 모멘텀을 Newton-Schulz/Polar Express 다항식 반복으로 직교화해 갱신(Muon→ANVIL) (`newton-schulz-orthogonalized-update`)

- 분류: `optimizer-design`
- 병목: `compute-bound`, `iteration-count`, `launch-overhead`, `sample-efficiency`
- 사용 저장소: 6개

다른 이름: 2D 가중치의 모멘텀을 Newton-Schulz/Polar Express 다항식 반복으로 직교화해 갱신(Muon→ANVIL), 같은 모양 행렬은 뱅크로 묶어 배치 처리 / Muon — NS quintic, rows>cols 면 전치해 작은 Gram(XXᵀ) 계산, 첫 반복만 AOL/Schatten 전처리를 lax.cond 로 / Newton-Schulz 5차 직교화를 torch.compile 로 융합 / conv 필터에 Muon(NS 3회) + 가중치 노름 재정규화, 나머지는 fused SGD / optax 기반 Muon/MuonH/Scion/SOAP/Kron/Sophia 등 옵티마이저 모음 / 모멘텀 업데이트를 Newton-Schulz 5차 반복으로 직교화(bf16, SVD 없음)

## 사례

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- 근거: [muon.py · zeropower_via_newtonschulz5](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- 효과: claim: GPT-2 small 스피드런 1.35배, CIFAR-10 94% 3.3→2.6 A100초; source: README.md; conditions: modded-nanogpt·airbench 레시피 안
- 학습에 쓰는 법: 트랜스포머·CNN 은닉 가중치 업데이트에 적용해 같은 손실을 더 적은 스텝으로 도달. 행렬곱 3개×5회라 GEMM 비용만 추가되고 bf16 텐서코어로 돈다.
- 함정: 계수는 0 근처 기울기를 최대로 키워 반복 5회로 끝내도록 고른 것 — 특이값이 1로 수렴하지 않고 약 0.5~1.5 범위(US'V^T). 정확한 극분해가 필요한 용도엔 부적합
- 함정: 넓은 쪽으로 전치해 X@X^T 를 작은 정사각으로 만든다(행>열이면 .mT). 전치를 빠뜨리면 matmul 비용이 커짐
- 함정: Frobenius 노름으로 나눠 스펙트럴 노름 ≤1 보장 — 이 정규화 없으면 bf16 반복이 발산

```
a, b, c = (3.4445, -4.7750,  2.0315)
X = G.bfloat16()
if G.size(-2) > G.size(-1): X = X.mT
X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
for _ in range(steps):
    A = X @ X.mT
    B = b * A + c * A @ A
    X = a * X + B @ X
```

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · Muon.step](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 효과: claim: 94% 3.09s(컴파일판) → 2.59s; source: README.md; conditions: A100
- 학습에 쓰는 법: 작은 CNN 정책망에도 conv 필터만 Muon.
- 함정: 여기선 NS steps=3 — 작은 모델·짧은 학습에선 반복 수를 더 줄여도 됨

```
p.data.mul_(len(p.data)**0.5 / p.data.norm()) # normalize the weight
update = zeropower_via_newtonschulz5(g.reshape(len(g), -1)).view(g.shape)
```

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/optim/anvil.py · ANVIL_MAPS / anvil_cascade / AnvilAndAdam](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/optim/anvil.py)
- 효과: claim: Muon 도입 등으로 45분 → 40초 경로의 핵심(토큰 10B → 330M); source: README.md; conditions: 다른 기법과 합산 효과
- 학습에 쓰는 법: RL 정책·가치망의 은닉 행렬에도 적용 가능한 표본 효율형 옵티마이저. 같은 shape끼리 bmm 배치.
- 함정: 임베딩·lm_head·스칼라는 Adam으로 따로(행렬 파라미터만 직교화).
- 함정: 계수는 실행마다 재도출한 값 — 다른 모델 크기엔 그대로 옮기기 어렵다.

```
# Six quintic spectral maps applied to the velocity Gram, re-derived for this run
ANVIL_MAPS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973), ... ]
```

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- 근거: [examples/toy_train.py · zeropower_via_newtonschulz5](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- 학습에 쓰는 법: 원소 연산(스케일·덧셈)을 matmul 사이에 융합해 커널 수를 줄인다.
- 함정: @torch.compile 을 붙인 함수는 형상마다 재컴파일 — 행렬 형상 종류가 많으면 컴파일 시간 증가

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/contrib/_muon.py · _base_newton_schulz_iteration](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py), [optax/contrib/_muon.py · _aol_ns_iterator](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py), [optax/contrib/_muon.py · orthogonalize_via_newton_schulz](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py)
- 학습에 쓰는 법: JAX 학습에서 Muon 을 체인 하나로 붙이기.
- 함정: f(X)=f(Xᵀ)ᵀ 성질로 긴 쪽을 전치 — 짧은 변 크기 Gram 만 계산
- 함정: MuonDimensionNumbers 로 conv·어텐션 텐서를 (batch, reduction, output) 축으로 재배열 후 직교화

```
a = x @ x.T.conj()
b = coeffs[1] * a + coeffs[2] * a @ a
return coeffs[0] * x + b @ x
```

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- 근거: [src/levanter/optim/muon.py · muon transform](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/optim/muon.py)
- 학습에 쓰는 법: JAX 학습에서 옵티마이저 비교 실험.

