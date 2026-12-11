# 자동 튜닝 설정별 컴파일 커널을 모두 한 사용자 정의 호출에 넣고 첫 실행 때 장치에서 측정해 선택, 입력-출력 별칭 버퍼는 크기를 넘겨 측정 중 덮어쓰기 복원 (`runtime-autotune-in-custom-call`)

- 분류: `autotuning`
- 병목: `correctness-risk`, `recompilation`
- 사용 저장소: 1개

## 사례

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- 근거: [jax_triton/triton_lib.py · triton_kernel_call_lowering (TritonAutotunedKernelCall, input_output_aliases_with_sizes)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/jax_triton/triton_lib.py), [jax_triton/triton_lib.py · TritonFunction.make_configs (prune_configs)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/jax_triton/triton_lib.py)
- 학습에 쓰는 법: JAX 학습 스텝에 직접 짠 Triton 커널을 넣을 때 jit 재컴파일 없이 런타임 튜닝, 제자리 옵티마이저 커널은 별칭 복원 필수
- 함정: 사용자 metaparams 와 충돌하는 설정은 내리기 시점에 제거(Triton 은 오류) — pre_hook 은 미지원
- 함정: 제자리 갱신 커널을 측정할 때 별칭 버퍼를 복원하지 않으면 여러 번 갱신되어 결과가 틀림

```
input_output_aliases_with_sizes = tuple(
    (input_idx, output_idx, aval_size_bytes(ctx.avals_in[input_idx]))
    for input_idx, output_idx in input_output_aliases.items())
kernel_call = triton_kernel_call_lib.TritonAutotunedKernelCall(
    f"{kernel_call_name} ({triton_fn.name}) {named_static_args}",
    [(call, str(config)) for call, config in strict_zip(kernel_calls, configs)],
    input_output_aliases_with_sizes)
```

