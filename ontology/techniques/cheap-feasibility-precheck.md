# 외부 공력 해석(XFOIL/MSES) 전에 자기교차·최소 곡률반경·최대 두께·특정 지점 두께·최소 면적·포함 점 검사로 무효 형상을 걸러 비싼 평가 생략 (`cheap-feasibility-precheck`)

- 분류: `preprocessing-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 비싼 해석 전에 기하 제약 검사로 무효 설계 배제, 속도 줄여 재시도 / 외부 공력 해석(XFOIL/MSES) 전에 자기교차·최소 곡률반경·최대 두께·특정 지점 두께·최소 면적·포함 점 검사로 무효 형상을 걸러 비싼 평가 생략

## 사례

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/particle_swarm.f90 · eval_design_is_valid, max_retries=3, speed_reduction *= 0.8](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90)
- 학습에 쓰는 법: 탐색 후보가 물리적으로 불가능한지 싼 검사로 먼저 거르고, 실패하면 섭동 크기를 줄여 다시 뽑는다.
- 함정: 재시도 상한 후에도 무효면 그대로 진행(벌점 목적값)

### [mlau154/pymead](../../analyses/mlau154__pymead.md)

- 근거: [pymead/optimization/pop_chrom.py · Chromosome.chk_self_intersection / chk_min_radius / chk_max_thickness / check_thickness_at_points / check_min_area / check_contains_points](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/pop_chrom.py), [pymead/optimization/pop_chrom.py · Population.eval_chromosome_fitness (valid_geometry 가 False 면 바로 반환)](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/pop_chrom.py)
- 학습에 쓰는 법: 비싼 시뮬 평가(롤아웃·CFD) 전에 싼 유효성 검사(제약·NaN·충돌 즉시 판정)로 후보를 걸러 평가 예산 절약
- 함정: 무효 개체는 fitness None 으로 남아 인구 수를 채우려면 자손을 더 많이 생성해야 함

```
if chromosome.evaluate_geometric_constraints:
    if not chromosome.valid_geometry:
        ...
        return chromosome
```

