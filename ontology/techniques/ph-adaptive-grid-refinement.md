# 구간별 오차 추정 후 차수 증가량 P = log(오차/허용)/log(차수) 로 p 세분, 넘치면 구간 분할(h) (`ph-adaptive-grid-refinement`)

- 분류: `convergence-control`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- 근거: [dymos/grid_refinement/ph_adaptive/ph_adaptive.py · PHAdaptive.refine (P[refine_seg_idxs] = np.log(max_rel_error / tol) / np.log(order)), split_segments](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/grid_refinement/ph_adaptive/ph_adaptive.py), [dymos/grid_refinement/error_estimation.py · error estimation](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/grid_refinement/error_estimation.py)
- 학습에 쓰는 법: 시뮬·궤적의 해상도를 전역으로 올리지 말고 오차 큰 구간만 세분(적응 해상도).

