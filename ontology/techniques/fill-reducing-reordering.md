# 분해 전 AMD/ND/RCM 재번호로 fill-in·대역폭 축소 (`fill-reducing-reordering`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- 근거: [src/TACSAssembler.cpp · computeReordering (ND_ORDER, AMD)](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSAssembler.cpp), [src/bpmat/AMDInterface.cpp · (AMD 인터페이스)](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/AMDInterface.cpp)
- 학습에 쓰는 법: 희소 직접 풀이를 쓰는 시뮬(관절 체인, FEM)에서 분해 비용 감소
- 함정: 재번호 후에는 연결 정보 변경 불가(오류 메시지로 막음)

