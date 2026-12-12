# FP8 양자화 reduce-scatter — 행 단위 스케일로 FP8 (`low-precision-communication`)

- 분류: `communication-overlap`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 4개

다른 이름: EP dispatch 커널 안에서 BF16→MXFP8(32원소 블록, UE8M0 스케일) 양자화해 전송 / FP8 양자화 reduce-scatter — 행 단위 스케일로 FP8(또는 int8) 양자화 → all-to-all → 받은 쪽에서 FP32로 풀어 합산 → 원래 정밀도로 / 업데이트 all_gather 를 fp16 등 저정밀 dtype 으로(communication_dtype) / 통신 페이로드를 FP8(+스케일)로 보내 전송 바이트 절반

## 사례

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- 근거: [docs/flashcomm/index.rst · dispatch_mxfp8_intranode](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/flashcomm/index.rst)
- 효과: claim: 행당 14,336→7,424 바이트, 원격 NVLink 트래픽 절반, 양자화는 NVLink 전송 뒤에 숨김; source: docs/flashcomm/index.rst; conditions: H=7168, 8 SM
- 학습에 쓰는 법: MoE 학습의 dispatch 페이로드를 FP8 로 줄이되 별도 양자화 커널 없이 통신 커널에 융합.
- 함정: 융합 판과 사전 양자화 판을 비트 단위로 대조 검사

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [README.md · use_fp8_dispatch / x as tuple [data, scale_factors]](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)
- 학습에 쓰는 법: 대역폭이 병목인 통신은 블록 스케일 FP8/BF16 로 보내고 감산은 고정밀로 한다
- 함정: combine 은 BF16(옵션 FP32 출력) — 감산 쪽은 정밀도 유지

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor._construct_distributed_buffers](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py)
- 학습에 쓰는 법: DP 업데이트 동기화 바이트를 절반으로.
- 함정: README: fp16 은 communicate_params=False(업데이트를 보냄)와 함께 — 파라미터 자체를 저정밀로 보내면 정밀도 손실 누적

### [meta-pytorch/torchft](../../analyses/meta-pytorch__torchft.md)

- 근거: [torchft/collectives.py · reduce_scatter_quantized](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/collectives.py), [torchft/quantization.py · _fused_kernel_quantize_into_fp8 / _fused_kernel_reduce_fp8 (Triton, BLOCK_SIZE_T=2048, FP8 max 448)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/quantization.py)
- 학습에 쓰는 법: DiLoCo 바깥 동기화처럼 드문 대용량 평균의 전송량을 1/4로.
- 함정: SM90 미만은 FP8 대신 int8(최대 127)로 대체
- 함정: AVG·SUM 만 지원

```
1. Quantize ... 2. Distribute chunks of quantized tensors to all ranks using all-to-all
3. Reduce chunks locally in higher precision after dequantization
```

