# 작업량·스레드 수·최대 청크로 static 청크 크기를 계산, 병렬 복사·설정은 청크 2048 static (`chunked-static-schedule`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/include/parallelization/omp_structure.hpp · computeStaticChunkSize / parallelCopy / parallelSet](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/omp_structure.hpp)
- 학습에 쓰는 법: CPU 벡터 환경 루프에서 청크를 스레드당 균등하게 맞추면 스케줄 오버헤드와 꼬리 불균형이 준다

