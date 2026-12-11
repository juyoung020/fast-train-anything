# 자동 튜닝 후보 생성기에 직전 후보의 실측 시간·레지스터·스필을 되먹임 (`autotune-runtime-feedback`)

- 분류: `codegen`
- 병목: `low-occupancy`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/backends/cuda/gimmik.py · CUDAGiMMiKKernels._mul (kgen.send(kdata))](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/gimmik.py)
- 학습에 쓰는 법: 커널 자동 튜닝을 무작위 격자 대신 측정 결과를 받아 다음 후보를 고르는 생성기로 만든다
- 함정: 후보 수 상한(gimmik-nkerns 기본 10)과 반복(gimmik-nbench 기본 5)으로 튜닝 시간 제한

```
src, meta = kgen.send(kdata)
...
if kern.local_mem and not kern.shared_mem:
    kern.set_shared_size(carveout=0)
```

