# Viterna 방법으로 실속 이후 큰 받음각 계수 외삽 (`viterna-post-stall-extrapolation`)

- 분류: `model-reduction`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [viccuad/avian_fdm](../../analyses/viccuad__avian_fdm.md)

- 근거: [src/components/aero_coeff/viterna.rs · viterna](https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/src/components/aero_coeff/viterna.rs)
- 학습에 쓰는 법: 테이블 범위 밖 비행(공중전 고받음각)에서 클램프 대신 물리적 외삽으로 학습 환경의 비현실 영역을 줄인다.

