# 환경이 is_vectorizable 이면 원격 프로세스 대신 한 객체에서 num_parallel 배치 reset/step (`env-native-vectorization`)

- 분류: `env-vectorization`
- 병목: `communication`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- 근거: [tensorforce/execution/runner.py · environment.is_vectorizable(), reset(num_parallel=self.num_vectorized)](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/execution/runner.py)
- 학습에 쓰는 법: 환경이 배치를 지원하면 프로세스 간 통신 없이 한 객체로 여러 인스턴스를 스텝한다.

