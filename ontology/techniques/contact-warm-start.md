# 이전 프레임 접촉 임펄스로 웜스타트 + 바이어스 없는 완화 패스 (`contact-warm-start`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- 근거: [src/dynamics/solver/plugin.rs · warm_start / solve_contacts::<true> / solve_contacts::<false> (Relax) / StoreContactImpulses](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs)
- 학습에 쓰는 법: 접촉 풀이 반복을 이전 해에서 시작해 적은 반복으로 수렴

