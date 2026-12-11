# 격자 세분 반복마다 이전 해를 새 격자로 보간해 초기값(재풀이) (`coarse-to-fine-warm-start`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- 근거: [dymos/grid_refinement/refinement.py · prev_soln → phs.load_case(prev_soln) (Interpolate the previous solution onto the new grid)](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/grid_refinement/refinement.py)
- 학습에 쓰는 법: 거친 해상도 해를 세밀한 해상도의 초기값으로 쓰는 다단계 연속법.

