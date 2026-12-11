# 탐색 변수와 무관한 중간량(성분별 차이)을 한 번만 계산해 재사용 (`hoist-invariant-precompute`)

- 분류: `kernel-structure`
- 병목: `algorithmic-complexity`, `instruction-throughput`, `memory-roundtrip`, `pcie-transfer`, `preprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 6개

다른 이름: 고정된 광학 상태에만 의존하는 값(파장별 굴절률 등)을 평가 epoch 동안 메모, 상수 파장 배열은 한 원소만 평가 후 브로드캐스트 / 문맥 임베딩을 역확산 루프 밖에서 한 번만 계산 / 삼각형별 형상함수 계수·CV 모서리 법선·길이를 기하 생성 시 미리 계산 / 와류 선분별 불변량(c1=Γ/4π, c2=r0²·rc², 유효성)을 직렬 사전 패스로 빼서 병렬 점 루프 밖으로 / 정적 장애물 공분산에 로봇 공분산을 미리 합성곱하고 det·inv 를 생성 시 한 번 계산해 GPU 에 올림 / 탐색 변수와 무관한 중간량(성분별 차이)을 한 번만 계산해 재사용

## 사례

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- 근거: [src/geometry.jl · TriangleProperties / FVMGeometry](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/geometry.jl)
- 학습에 쓰는 법: 기하·상수량은 리셋 시 한 번 계산해 고정 크기 튜플로 저장, 스텝 커널은 읽기만.

```
struct TriangleProperties
    shape_function_coefficients::NTuple{9, Float64}
```

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- 근거: [pterasoftware/_aerodynamics_functions.py · collapsed_velocities_from_line_vortices_kernel (vortex_c1 / vortex_c2 / vortex_valid)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py), [pterasoftware/_unsteady_ring_vortex_lattice_method.py · _calculate_wake_grid_induced_velocities (sub-iteration 간 재사용)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_unsteady_ring_vortex_lattice_method.py)
- 학습에 쓰는 법: N×M 상호작용 커널은 M 쪽 불변량을 먼저 한 번 계산해 내부 루프를 가볍게.

```
# Pre compute per line vortex quantities in a serial pass. This hoists invariant
# work out of the parallel point loop and correctly counts degenerate filaments,
```

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- 근거: [src/environment/convolution.py · kernel_forward_static (covs_det, covs_inv)](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py)
- 학습에 쓰는 법: 에피소드 동안 변하지 않는 환경 상수(장애물·지형 표)는 리셋 때 한 번 계산·업로드하고 스텝 커널은 읽기만.
- 함정: 로봇 공분산이 바뀌는 경우는 online 커널(kernel_forward_online)로 따로

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/models/diffusion/model.py · sample._sample (embedded_context = self.context_network(context))](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- 학습에 쓰는 법: 롤아웃 중 바뀌지 않는 입력(맵, 장애물, 고정 상대 정보)의 인코딩은 스텝 루프 밖으로 빼 한 번만 계산한다.

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/_epoch.py · evaluation_epoch / current](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/_epoch.py), [optiland/surfaces/surface_group.py · SurfaceGroup.trace (_MAX_RAYS_WITHOUT_EPOCH=128)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/surface_group.py)
- 학습에 쓰는 법: 에피소드·업데이트 동안 불변인 파라미터 파생값(테이블, 질량행렬)을 epoch 단위로 캐시
- 함정: 128 임계는 특정 게이트 시나리오 측정값 — 추적 코드가 바뀌면 다시 측정
- 함정: OPTILAND_EPOCH_CHECK=1 로 epoch 시작·끝 상태 비교 가드

```
# For a bundle of up to 128 rays, the regular material cache costs less than the bookkeeping of an epoch.
```

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/dace/fit.py · batch_obj_grad(D)](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- 학습에 쓰는 법: 에피소드 내내 바뀌지 않는 양(지형·기하·상수 행렬)은 리셋 때 한 번만 만들고 스텝에서 재사용한다.

```
D: Optional precomputed componentwise differences ``(n*n, d)`` of ``X`` in the kernel
    layout. The differences are theta-independent, so a theta search builds them once
```

