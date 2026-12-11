# 첫 conv 를 훈련 이미지 패치 공분산의 고유분해로 초기화(±고유벡터/√λ)하고 가중치 고정 (`patch-whitening-init`)

- 분류: `problem-structure`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · CifarNet.init_whiten](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 학습에 쓰는 법: 입력 통계를 데이터에서 바로 계산해 첫 층 학습을 생략 — 관측 정규화/화이트닝을 학습 대신 분석으로.
- 함정: 바이어스만 처음 3 에폭 학습 후 고정 — requires_grad 토글 대신 detach 인자로(재컴파일 회피)

```
patches = train_images.unfold(2,h,1).unfold(3,w,1).transpose(1,3).reshape(-1,c,h,w).float()
est_patch_covariance = (patches_flat.T @ patches_flat) / len(patches_flat)
eigenvalues, eigenvectors = torch.linalg.eigh(est_patch_covariance, UPLO="U")
self.whiten.weight.data[:] = torch.cat((eigenvectors_scaled, -eigenvectors_scaled))
```

