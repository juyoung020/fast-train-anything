# 커널·블록·스레드 3단계 그래프(μGraph)를 열거해 수학적으로 동등한 융합 커널을 탐색, 확률적 등가 검사로 검증 (`fusion-superoptimizer-search`)

- 분류: `codegen`
- 병목: `developer-time`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [mirage-project/mirage](../../analyses/mirage-project__mirage.md)

- 근거: [src/search/search.cc · KernelGraphGenerator](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/src/search/search.cc)
- 학습에 쓰는 법: 사람이 생각 못한 융합(예 RMSNorm+Linear)을 자동으로 찾아 학습 핫스팟에 적용
- 함정: 탐색 공간이 커서 작은 부분 그래프(attention·norm+linear)에 적용

