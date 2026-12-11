# uint8 픽셀 정규화·dtype 변환을 256x채널 조회표 한 번 접근으로(CPU njit / GPU ElementwiseKernel) (`lookup-table-normalize`)

- 분류: `preprocessing-reduction`
- 병목: `instruction-throughput`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- 근거: [ffcv/transforms/normalize.py · NormalizeImage (lookup_table, generate_code_gpu)](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/transforms/normalize.py)
- 학습에 쓰는 법: 픽셀 관측(uint8)은 GPU 로 uint8 그대로 보내고 GPU 에서 조회표로 정규화 — PCIe 4배 절약

```
table = (np.arange(256)[:, None] - mean[None, :]) / std[None, :]
kernel = cp.ElementwiseKernel(f'uint8 input, raw {tn} table', f'{tn} output',
                              'output = table[input * 3 + i % 3];')
```

