# 격자 응집 계층을 내려가며 충분히 먼 루프는 거친 레벨 하나로 영향 계산(AGMP) (`agglomerated-multipole-interaction`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- 근거: [src/vsp_aero/Solver/VSP_Solver.C · VSP_SOLVER::CreateSurfaceVorticesInteractionList](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C), [src/vsp_aero/Solver/VSP_Agglom.C · VSP_AGGLOM](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Agglom.C)
- 학습에 쓰는 법: N체·입자·와류 상호작용을 가진 시뮬은 계층 응집 목록으로 O(N^2) 를 O(N log N) 근처로 줄인다.
- 함정: FarAway_=5 기본, 초음속(Mach>1)이면 4배·x 거리 스케일 — 원거리 기준이 정확도를 정함
- 함정: 후류가 움직이면 목록 재생성 필요 → FreezeMultiPoleAtIteration 으로 일정 반복 후 고정

```
Test = FarAway_ * ( Loop.Length() + Loop.CentroidOffSet() );
if ( Level == MGLevel_ || ( Test <= Distance && !inside_box(Loop.BoundBox(), xyz) ) ) {
   // 이 레벨의 루프 변을 상호작용 목록에 추가
} else { // 너무 가까우면 더 고운 레벨의 자식 루프를 스택에 push
```

