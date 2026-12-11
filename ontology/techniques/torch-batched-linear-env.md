# 이산화 선형 상태공간을 torch 배치 행렬곱으로 N 개 동시 스텝 (`torch-batched-linear-env`)

- 분류: `env-vectorization`
- 병목: `pcie-transfer`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- 근거: [tensoraerospace/envs/b747_vec_torch.py · ImprovedB747VecEnvTorch.step](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/envs/b747_vec_torch.py)
- 학습에 쓰는 법: 선형화된 기체 모델은 cont2discrete 로 한 번 이산화 후 GPU 상주 배치 행렬곱으로 환경 스텝을 PPO 루프 안에 붙인다.
- 함정: 선형 모델에만 적용. 비선형 F-16 환경은 여전히 scipy RegularGridInterpolator 스칼라 호출
- 함정: 관측을 [-1,1] 로 미리 정규화해 PPO 의 obs 정규화를 끌 수 있게 함(docstring)

```
Ad, Bd, _, _, _ = cont2discrete((A, B, C, D), self.dt)
self.Ad = torch.as_tensor(Ad.astype(np.float32), device=self.device)
...
x_next = x @ self.Ad.T + u_rad @ self.Bd.T  # (N, 4)
```

