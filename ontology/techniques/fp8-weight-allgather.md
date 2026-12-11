# FSDP2 에서 가중치를 FP8 로 캐스팅한 뒤 all-gather(통신량 절반), 모든 가중치 amax 는 _foreach_norm(inf)+stack 으로 all-reduce 1회에 미리 계산 (`fp8-weight-allgather`)

- 분류: `multi-device`
- 병목: `communication`, `compute-bound`, `launch-overhead`, `network-bandwidth`
- 사용 저장소: 3개

다른 이름: FSDP 에서 같은 모양 가중치를 하나로 쌓아 블록별 FP8 스케일을 한 번에 계산(amax 는 reduce_mesh 로 MAX all-reduce)하고 각 파라미터에 미리 붙여 all-gather 전에 FP8 로 캐스팅 / FSDP2 가중치 all-gather 자체를 float8 로 + 모든 층 amax 를 한 번에 stack 해 스케일 사전계산(precompute_float8_dynamic_scale_for_fsdp) / FSDP2 에서 가중치를 FP8 로 캐스팅한 뒤 all-gather(통신량 절반), 모든 가중치 amax 는 _foreach_norm(inf)+stack 으로 all-reduce 1회에 미리 계산

## 사례

### [InternLM/xtuner](../../analyses/InternLM__xtuner.md)

- 근거: [xtuner/v1/float8/fsdp_utils.py · _stack_and_precompute_tilewise_scales / tensor_to_per_block_fp8_devided_64_scales](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/fsdp_utils.py)
- 학습에 쓰는 법: FP8 all-gather 로 FSDP 통신량을 절반으로 줄이면서 층마다 스케일 커널을 따로 띄우지 않는다
- 함정: 쌓기 때문에 피크 메모리가 늘어 청크 단위 경로를 따로 둠
- 함정: 샤드가 128 블록 경계를 가르면(64 로 나뉜 경우) 블록 amax 를 랭크 간 all-reduce 해야 함

```
w_scales = tensor_to_per_block_fp8_scales(weights_stack, reduce_mesh)
...
w._precomputed_scale = w_scales[i].clone()
```

### [pytorch/ao](../../analyses/pytorch__ao.md)

- 근거: [torchao/float8/fsdp_utils.py · precompute_float8_dynamic_scale_for_fsdp / WeightWithDynamicFloat8CastTensor.fsdp_pre_all_gather](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/float8/fsdp_utils.py)
- 학습에 쓰는 법: 데이터 병렬 학습에서 가중치 통신을 저정밀로, 층별 amax 계산은 foreach 로 묶어 동기화 1회
- 함정: 텐서별 스케일만 지원(행별은 all-gather 불가)
- 함정: 1/x 를 float64 로 올려야 torch.compile 과 eager 수치가 같음

```
# inf-norm is equivalent to max(abs(w))
max_weights = torch._foreach_norm(weights, ord=math.inf)  # Partial
amax_tensor = torch.stack(max_weights)  # Partial
# clamp is dispatched through DTensor; it will issue a single all-reduce
amax_tensor = torch.clamp(amax_tensor, EPS)  # Replicate
amax_tensor = amax_tensor.to(torch.float64)   # compile/eager 수치 일치용
```

### [ref/meta](../../analyses/ref__meta.md)

- 근거: [https://pytorch.org/blog/training-using-float8-fsdp2/ · Float8 + FSDP2](https://github.com/ref/meta/blob/0000000000000000000000000000000000000000/https://pytorch.org/blog/training-using-float8-fsdp2/)
- 효과: claim: float8 all-gather 로 연산 FP8 이득 위에 ~5% 추가; source: https://pytorch.org/blog/training-using-float8-fsdp2/; conditions: H100 128-512 GPU
- 학습에 쓰는 법: FSDP 통신량 절반.
- 함정: tensorwise 스케일, 어텐션은 bf16 유지

