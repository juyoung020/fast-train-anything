# 누적 가중치 크기로 그래프를 반 나눠 두 모델로 분할, 경계에 fp32 캐스트·출력 대조 (`weight-size-bisect-chunking`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개

## 사례

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- 근거: [python_coreml_stable_diffusion/chunk_mlprogram.py · _get_op_idx_split_location / _verify_output_correctness_of_chunks](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/chunk_mlprogram.py)
- 학습에 쓰는 법: 장치 메모리 한도를 넘는 모델은 가중치 크기 기준으로 나눠 순차 로드
- 함정: 분할 후 두 청크를 이은 출력이 원 모델과 같은지 PSNR로 검사

```
half_size = total_size_in_mb / 2
if (cumulative_size_in_mb > half_size and not op.op_type.startswith("const") ...
```

