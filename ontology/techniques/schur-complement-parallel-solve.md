# 프로세서 내부 자유도를 지우고 경계 Schur 보수만 전역으로 푸는 병렬 직접 풀이·다중격자 (`schur-complement-parallel-solve`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `communication`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- 근거: [src/bpmat/TACSSchurMat.cpp · TACSSchurMat](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/TACSSchurMat.cpp), [src/TACSMg.cpp · TACSMg](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSMg.cpp)
- 학습에 쓰는 법: 다중 GPU/프로세스 구조 시뮬의 통신을 경계 자유도로 한정

