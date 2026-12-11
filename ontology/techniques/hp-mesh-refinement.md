# 구간 중점 잔차 기반 hp 적응 격자 세분 (직교 배치) (`hp-mesh-refinement`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/experimental/coco/mesh_refinement.py · refine_mesh_bisection](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/experimental/coco/mesh_refinement.py)
- 학습에 쓰는 법: 궤적 최적화 기준해(전문가 시연 생성)를 거친 격자로 먼저 풀고 오차 큰 구간만 쪼갠다
- 함정: experimental 모듈

```
"""hp-adaptive mesh refinement based on Darby et al (2011)"""
def midpoint_residuals(ocp, domain, sol): ...
```

