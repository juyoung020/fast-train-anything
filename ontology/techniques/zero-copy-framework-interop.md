# 위임 실행 시 프레임워크 텐서 포인터를 백엔드 external 값으로 그대로 넘기고 형상만 재전파 (`zero-copy-framework-interop`)

- 분류: `data-pipeline`
- 병목: `memory-roundtrip`, `pcie-transfer`, `preprocessing-cost`, `python-overhead`, `serialization`
- 사용 저장소: 5개

다른 이름: DLPack 으로 Warp↔JAX↔Torch 를 호스트 경유 없이 연결 / JAX↔Torch↔NumPy 배열 변환 래퍼(DLPack 경유) / Triton 커널을 XLA FFI 사용자 정의 호출로 내려 JAX 배열을 복사 없이 커널에 전달(입출력 별칭 지원) / 원시 버퍼를 Arrow 배열로 복사 없이 감싸기(Array.from_buffers), 정렬 엔진은 polars/arrow/duckdb 교체 / 위임 실행 시 프레임워크 텐서 포인터를 백엔드 external 값으로 그대로 넘기고 형상만 재전파

## 사례

### [Farama-Foundation/Gymnasium](../../analyses/Farama-Foundation__Gymnasium.md)

- 근거: [gymnasium/wrappers/vector/jax_to_torch.py · JaxToTorch](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/wrappers/vector/jax_to_torch.py), [gymnasium/wrappers/vector/array_conversion.py · ArrayConversion](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/wrappers/vector/array_conversion.py)
- 학습에 쓰는 법: JAX 시뮬 + PyTorch 학습 조합에서 관측을 같은 GPU 에 둔 채 넘긴다.
- 함정: 추정: 장치가 다르면 복사 발생 - 같은 장치 유지 필요

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/jax_amg_solver.py · module docstring (via DLPack ... never stage through host memory)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- 학습에 쓰는 법: 시뮬(Warp)·학습(Torch/JAX) 프레임워크를 섞을 때 텐서를 DLPack 으로 넘겨 GPU 상주를 유지한다.
- 함정: JAX 가 GPU 메모리를 선점하지 않도록 XLA_PYTHON_CLIENT_PREALLOCATE 류 설정 필요(README)

### [deepseek-ai/smallpond](../../analyses/deepseek-ai__smallpond.md)

- 근거: [benchmarks/gray_sort_benchmark.py · arrow.Array.from_buffers](https://github.com/deepseek-ai/smallpond/blob/52ecc5e45535c7448f848bcb45b0da00d9484f81/benchmarks/gray_sort_benchmark.py)
- 학습에 쓰는 법: 전처리 단계 사이 직렬화를 없애 컬럼 버퍼를 그대로 넘긴다.

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- 근거: [jax_triton/triton_lib.py · triton_call / jax.ffi.ffi_lowering(CUSTOM_CALL_TARGET_NAME)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/jax_triton/triton_lib.py)
- 학습에 쓰는 법: JAX jit 안에 커스텀 커널을 넣어도 전체 스텝이 한 실행 단위로 남게 함
- 함정: cost_estimate 를 주지 않으면 XLA 스케줄러가 커널 비용을 모름 — 통신 겹치기 배치가 나빠질 수 있음

```
rule = jax.ffi.ffi_lowering(CUSTOM_CALL_TARGET_NAME, api_version=4,
    operand_output_aliases=input_output_aliases, has_side_effect=has_side_effect)
kwargs: dict[str, Any] = {"opaque": zlib.compress(call_proto)}
if cost_estimate is not None:
  kwargs["cost_estimate_json"] = json.dumps(dict(cost_estimate))
```

### [pytorch/executorch](../../analyses/pytorch__executorch.md)

- 근거: [backends/xnnpack/runtime/XNNExecutor.cpp · XNNExecutor::prepare_args](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/backends/xnnpack/runtime/XNNExecutor.cpp)
- 학습에 쓰는 법: 시뮬 버퍼를 추론 백엔드에 복사 없이 포인터로 넘긴다
- 함정: 매 호출 reshape_runtime — 형상이 고정이면 생략 가능한 비용(추정)

```
externals_[i].data = tensor->mutable_data_ptr<float>();
status = xnn_reshape_external_value(runtime_.get(), ext_id, num_dims, dims);
...
status = xnn_reshape_runtime(runtime_.get());   // 형상 전파 + 메모리 계획 갱신
```

