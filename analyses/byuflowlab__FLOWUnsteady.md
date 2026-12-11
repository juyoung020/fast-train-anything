# byuflowlab/FLOWUnsteady 분석

## 개요
rVPM(재정식 와류입자법) 기반 비정상 공력·소음(FW-H, BPM) 프레임워크. 날개·로터는 VLM/액추에이터 선·면, 후류는 입자. 입자 커널·FMM 은 FLOWVPM(별도 저장소). commit 66d9866.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 메쉬 LES 대비 ~100배 | README | 정성, 측정 스크립트 없음 |

## 기법
1. **FMM 상호작용** — `src/FLOWUnsteady_simulation.jl` 기본값 `vpm.UJ_fmm`, `FMM(p=4, ncrit=50, theta=0.4)`; 직접합 선택 가능.
2. **와도 있는 곳만 계산** — 메쉬 없음.
3. **가변 충실도** — 준정상 타입(`*_quasisteady.jl`) ↔ 비정상 rVPM.
4. **출력 데시메이션** — `nsteps_save`, `nsteps_restart`.
5. **입자 상한** — `max_particles=1e5`, 정적 입자는 스텝마다 역순 제거.

## 반면교사
없음(단일 노드 OpenMP 제약만).

## 출처
- https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/README.md
- https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation.jl
- https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_vehicle_vlm_unsteady.jl
