# 형상을 저차원 잠재(오토디코더)로 압축한 뒤 그 공간에서 확산 샘플링 — 설계공간 탐색 비용 축소 (`latent-space-generative-design`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [kfxw/DiffGeo](../../analyses/kfxw__DiffGeo.md)

- 근거: [src/diffgeo/train_autodecoder.py · train (recon + latent_l2 + smoothness)](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_autodecoder.py), [src/diffgeo/train_diffusion.py · train loop (latent_tensor[choice])](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_diffusion.py)
- 학습에 쓰는 법: 설계 최적화·RL 의 행동공간(형상 파라미터)을 학습된 잠재공간으로 바꿔 차원과 비실현 형상을 줄인다.
- 함정: 잠재 L2·형상 평활 정규화 없으면 잠재공간이 고르지 않아 확산 학습이 어렵다(손실에 두 항 포함).

