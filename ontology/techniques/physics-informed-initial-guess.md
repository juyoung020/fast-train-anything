# 반복 해법 초기값을 하중 방향 선형 온도 분포 i/(len_x-1) 로(주기 섭동 문제는 0) (`physics-informed-initial-guess`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [nasa/puma](../../analyses/nasa__puma.md)

- 근거: [python/pumapy/physics_models/finite_volume/isotropic_conductivity.py · IsotropicConductivity.initialize](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py)
- 학습에 쓰는 법: 반복 풀이는 경계조건을 만족하는 해석적 근사에서 시작해 반복 수를 줄인다.

```
self.initial_guess[i, :, :] = i / (self.len_x - 1.)
```

