# FP32 갱신값을 BF16 파라미터로 내릴 때 하위 16비트를 해시 난수와 비교하는 확률적 반올림 (`stochastic-rounding`)

- 분류: `low-precision-training`
- 병목: `numerical-drift`, `optimizer-state-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/cuda_utils.cuh · stochastic_rounding / SquirrelNoise5](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh), [llmc/adamw.cuh · adamw_update](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/adamw.cuh)
- 학습에 쓰는 법: FP32 마스터 없이 BF16 파라미터만 둘 때 작은 갱신이 반올림으로 사라지는 것을 막는다(메모리 절약형 저정밀 학습).
- 함정: init_from_master 는 adamw 와 블록 크기(512)를 같게 해야 RNG가 일치(주석).
- 함정: FP16 경로는 미구현(todo) — 단순 캐스트.

```
unsigned int random = Get2dNoiseUint(threadIdx.x, blockIdx.x * blockDim.x + blockIdx.y, seed);
unsigned int threshold = random & 0xFFFF;
unsigned int float_bits = __float_as_uint(in);
unsigned int rounded_bits = float_bits & 0x0000FFFF;
float_bits = (rounded_bits > threshold) ? (float_bits | 0xFFFF) : (float_bits & ~0xFFFF);
```

