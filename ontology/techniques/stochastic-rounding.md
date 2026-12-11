# 기울기 FP4 양자화에 Philox 난수 비트로 확률적 반올림 — 반올림 편향 제거 (`stochastic-rounding`)

- 분류: `low-precision-training`
- 병목: `memory-capacity`, `numerical-drift`, `optimizer-state-memory`
- 사용 저장소: 3개

다른 이름: FP32 갱신값을 BF16 파라미터로 내릴 때 하위 16비트를 해시 난수와 비교하는 확률적 반올림 / FP32 로 계산한 갱신 결과를 BF16 가중치에 쓸 때 하위 16비트를 균등 난수와 비교해 확률적 반올림(FP32 마스터 가중치 생략) / 기울기 FP4 양자화에 Philox 난수 비트로 확률적 반올림 — 반올림 편향 제거

## 사례

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- 근거: [transformer_engine/common/cast/nvfp4/core_nvfp4.cuh · get_rbits](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/core_nvfp4.cuh)
- 학습에 쓰는 법: 저정밀 기울기·옵티마이저 상태 갱신에서 작은 갱신이 반올림으로 사라지는 문제를 막는다
- 함정: Philox 라운드 수를 빌드 상수(NVTE_BUILD_NUM_PHILOX_ROUNDS)로 줄여 비용 조절 — 난수 품질과 교환
- 함정: uint4 하나로 난수 4개를 뽑아 돌려씀(rnd_idx)

```
__device__ __forceinline__ uint32_t get_rbits(
    transformer_engine::curanddx::detail::philox4x32_native_state<NVTE_BUILD_NUM_PHILOX_ROUNDS> ...
const uint32_t *const rbits_arr = reinterpret_cast<uint32_t *>(&random_uint4);
const uint32_t rbits = rbits_arr[rnd_idx++];
```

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

### [pytorch/ao](../../analyses/pytorch__ao.md)

- 근거: [torchao/optim/quant_utils.py · _fp32_to_bf16_sr](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/quant_utils.py)
- 학습에 쓰는 법: 순수 BF16 학습에서 작은 갱신이 사라지지 않게 해 FP32 마스터 사본 메모리를 없앤다
- 함정: uint16 연산이 없어 int32 로 계산

```
# For stochastic rounding, we round away from zero with the probability of
# [a15, ..., a0] / 2^16, where the bit pattern [a15, ..., a0] is interpreted as uint16
rand_16bit = torch.randint(0, 1 << 16, x_f32.shape, device=x_f32.device, dtype=torch.int32)
```

