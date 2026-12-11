# 통신 페이로드를 FP8(+스케일)로 보내 전송 바이트 절반 (`low-precision-communication`)

- 분류: `low-precision-training`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 업데이트 all_gather 를 fp16 등 저정밀 dtype 으로(communication_dtype) / 통신 페이로드를 FP8(+스케일)로 보내 전송 바이트 절반

## 사례

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [README.md · use_fp8_dispatch / x as tuple [data, scale_factors]](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)
- 학습에 쓰는 법: 대역폭이 병목인 통신은 블록 스케일 FP8/BF16 로 보내고 감산은 고정밀로 한다
- 함정: combine 은 BF16(옵션 FP32 출력) — 감산 쪽은 정밀도 유지

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor._construct_distributed_buffers](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py)
- 학습에 쓰는 법: DP 업데이트 동기화 바이트를 절반으로.
- 함정: README: fp16 은 communicate_params=False(업데이트를 보냄)와 함께 — 파라미터 자체를 저정밀로 보내면 정밀도 손실 누적

