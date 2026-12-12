# 상수 행렬 박은 커널 후보 자동 튜닝 (`constant-matrix-autotune`)

- 분류: `codegen`
- 병목: `memory-bandwidth`, `register-pressure`
- 사용 저장소: 1개

다른 이름: 상수 연산자 행렬을 코드에 박은 matmul 후보 실측 자동 튜닝(피드백형)

## 사례

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/backends/cuda/gimmik.py · CUDAGiMMiKKernels._mul](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/gimmik.py)
- 학습에 쓰는 법: 정책 MLP 첫 층·관측 정규화처럼 고정 행렬은 값 박은 커널 후보를 실측해 고른다
- 함정: 'const' 태그 없는 행렬은 NotSuitableError → cuBLASLt로 폴백
- 함정: 튜닝 중 출력 버퍼는 save, 입력은 rand로 채워 결과를 오염시키지 않게 _bench_data로 감쌈
- 함정: 새 후보는 기존 최고보다 ifac배 이상 빨라야 교체(측정 잡음 방지)

```
dt = self._benchmark(lambda stream: kern.exec_async(stream, params), nbench=self.nbench)
if best_kern is None or dt < ifac*best_kern[-1]:
    best_kern = (kern, mm, meta, bufs, dt)
kdata = {'runtime': dt, 'registers': kern.nreg,
         'local_mem': kern.local_mem, 'shared_mem': kern.shared_mem}
```

