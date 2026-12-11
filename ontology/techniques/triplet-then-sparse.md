# 요소 루프에서 COO 삼중항 배열을 최대 크기로 사전할당 후 sparse() 한 번 (`triplet-then-sparse`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-bandwidth`, `memory-roundtrip`, `python-overhead`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: (행, 열, 값) 삼중항으로 조립 후 sparse 한 번 / 요소 루프에서 COO 삼중항 배열을 최대 크기로 사전할당 후 sparse() 한 번

## 사례

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- 근거: [src/core/assembler.m · assembler](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/assembler.m)
- 학습에 쓰는 법: 학습 루프 안에서 FEM 대리모델 데이터 생성 시 희소 조립을 삼중항 일괄 생성으로 하고, 패턴이 고정이면 값만 갱신하는 방식으로 더 줄인다.
- 함정: 요소당 최대 24x24 로 잡아 메모리를 과할당, 끝에서 counterInds 까지 잘라 씀
- 함정: 같은 삼중항 인덱스로 K·M·C 를 모두 조립해 인덱스 계산을 공유
- 함정: 요소 루프 자체는 인터프리터 순차 루프(문자열 비교 분기 포함)라 큰 모델에서 병목

```
indsIK = zeros(nElems * 24 * 24, 1);
...
[JK, IK] = meshgrid(dofselemRed, dofselemRed);
indsIK(entriesSparseStorVecs) = IK(:);
valsK(entriesSparseStorVecs) = Ke(:);
...
K = sparse(indsIK, indsJK, valsK, size(KS, 1), size(KS, 1)) + KS;
```

### [precise-simulation/featool-multiphysics](../../analyses/precise-simulation__featool-multiphysics.md)

- 근거: [core/assemblea.m · A = sparse( vRowInds, vColInds, vAvals, n_rows, n_cols )](https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/core/assemblea.m)
- 학습에 쓰는 법: 희소 행렬은 원소별 삽입 대신 COO 배열을 모아 한 번에 변환

