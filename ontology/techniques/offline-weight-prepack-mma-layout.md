# 양자화 가중치·스케일을 텐서코어 조각(fragment) 순서로 오프라인 재배열 (`offline-weight-prepack-mma-layout`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/__init__.py · _get_perms / Layer.pack](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/__init__.py)
- 학습에 쓰는 법: 고정 가중치(배포 정책·고정 교사 모델)는 한 번 재배열해 두고 매 스텝 역양자화가 곧바로 mma 입력 레지스터가 되게 한다
- 함정: in 128의 배수, out 256의 배수, groupsize -1 또는 128만 허용(Layer.__init__)
- 함정: 형식이 커널 전용이라 다른 커널로 옮길 때 재패킹 필요

```
w = w.reshape((self.k // tile, tile, self.n // tile, tile))
w = w.permute((0, 2, 1, 3))
res = res.reshape((-1, _perm.numel()))[:, _perm].reshape(res.shape)
interleave = np.array([0, 2, 4, 6, 1, 3, 5, 7])
```

