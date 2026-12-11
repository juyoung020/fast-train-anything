# 탐색 변수와 무관한 중간량(성분별 차이)을 한 번만 계산해 재사용 (`hoist-invariant-precompute`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-roundtrip`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: 문맥 임베딩을 역확산 루프 밖에서 한 번만 계산 / 삼각형별 형상함수 계수·CV 모서리 법선·길이를 기하 생성 시 미리 계산 / 탐색 변수와 무관한 중간량(성분별 차이)을 한 번만 계산해 재사용

## 사례

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- 근거: [src/geometry.jl · TriangleProperties / FVMGeometry](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/geometry.jl)
- 학습에 쓰는 법: 기하·상수량은 리셋 시 한 번 계산해 고정 크기 튜플로 저장, 스텝 커널은 읽기만.

```
struct TriangleProperties
    shape_function_coefficients::NTuple{9, Float64}
```

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/models/diffusion/model.py · sample._sample (embedded_context = self.context_network(context))](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- 학습에 쓰는 법: 롤아웃 중 바뀌지 않는 입력(맵, 장애물, 고정 상대 정보)의 인코딩은 스텝 루프 밖으로 빼 한 번만 계산한다.

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/dace/fit.py · batch_obj_grad(D)](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- 학습에 쓰는 법: 에피소드 내내 바뀌지 않는 양(지형·기하·상수 행렬)은 리셋 때 한 번만 만들고 스텝에서 재사용한다.

```
D: Optional precomputed componentwise differences ``(n*n, d)`` of ``X`` in the kernel
    layout. The differences are theta-independent, so a theta search builds them once
```

