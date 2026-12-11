# 해 전체에서 0으로 남는 죽은 16-노드 블록을 모든 노드 커널(평활·전달·CG 벡터 연산)에서 건너뜀 (`live-block-skip`)

- 분류: `sparsity`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/mg.rs · Level::build_live / cheb_step_fused (if !live[nb / BLK] continue) / BLK=16](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs), [CHANGELOG.md · Live-set skipping ... Worth ~35 % on shell-like parts](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/CHANGELOG.md)
- 효과: 셸 형상에서 약 35 % (CHANGELOG), 3DBenchy 는 18 % 만 살아 있음
- 학습에 쓰는 법: 패딩된 격자나 비활성 환경 슬롯은 블록 단위 활성 플래그로 건너뛴다.
- 함정: 값이 보존된다는 근거는 "건너뛴 쓰기는 이미 0인 곳에 0을 쓰는 것"이므로 마스킹 불변식(제약 DOF 는 항상 0)을 깨면 안 된다

