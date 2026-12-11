# 블록 크기(1~6,8)마다 완전 언롤한 BCSR 분해·곱 커널을 따로 둠 (`block-size-specialized-kernels`)

- 분류: `registers-occupancy`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- 근거: [src/bpmat/BCSRMatFact3.cpp · BCSRMatFactor3](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/BCSRMatFact3.cpp), [src/bpmat/BCSRMatMult3.cpp · (블록 3 곱)](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/BCSRMatMult3.cpp)
- 학습에 쓰는 법: 개체당 작은 고정 크기 행렬(3x3 회전, 6x6 관성)은 크기별 언롤 커널로 레지스터 상주
- 함정: 블록 크기마다 파일 하나씩 → 코드 중복, 수정 시 모든 판에 반영 필요

```
TacsScalar *a = &A[9 * j];
TacsScalar *b = &A[9 * diag[cj]];
d00 = a[0] * b[0] + a[1] * b[3] + a[2] * b[6];
d10 = a[3] * b[0] + a[4] * b[3] + a[5] * b[6];
```

