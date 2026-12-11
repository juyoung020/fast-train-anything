# 활성 플래그의 프리픽스 합으로 활성 입자만 연속 목록에 압축해 이후 커널은 활성 수만큼만 launch (`active-list-compaction`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`, `branch-divergence`
- 사용 저장소: 1개

## 사례

### [projectchrono/chrono](../../analyses/projectchrono__chrono.md)

- 근거: [src/chrono_fsi/sph/physics/SphCollisionSystem.cu · fillActiveListD](https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu)
- 학습에 쓰는 법: 살아있는 개체만 계산(빈 레인 대신 압축)

```
if (extendedActivityIdD[tid] == 1) { uint writePos = prefixSum[tid]; activeListD[writePos] = tid; }
```

