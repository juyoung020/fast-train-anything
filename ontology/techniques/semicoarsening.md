# 축마다 따로 반감하는 다중격자 조대화. 얇은 판도 면내 계층을 유지하고 벽돌 셀의 KE 를 다시 적분 (`semicoarsening`)

- 분류: `algo-selection`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/mg.rs · Level::splittable / Level::coarsen](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs), [CHANGELOG.md · Semicoarsening ... 1 level / 2.74 s to 5 levels / 1.93 s](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/CHANGELOG.md)
- 효과: 1 M 셀 판 2.74 s → 1.93 s, 빔 묶음 2.5–6×
- 학습에 쓰는 법: 비등방 격자에서 다중격자 단계가 무너지지 않게 한다.
- 함정: 벽돌형 셀의 KE 는 정육면체 KE 의 배수가 아니므로 다시 적분해야 한다

