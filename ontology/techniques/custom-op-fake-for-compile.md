# 외부 CUDA 커널을 torch.library.custom_op + register_fake 로 감싸 torch.compile 그래프 끊김 없이 사용 (`custom-op-fake-for-compile`)

- 분류: `jit-compilation`
- 병목: `python-overhead`, `recompilation`
- 사용 저장소: 1개

## 사례

### [facebookresearch/lingua](../../analyses/facebookresearch__lingua.md)

- 근거: [apps/fastRNN/component/compilable_scan.py · scan_fwd / _scan_fwd_fake](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/apps/fastRNN/component/compilable_scan.py)
- 학습에 쓰는 법: 직접 짠 커널(스캔·충돌 등)을 compile 된 학습 스텝에 넣을 때.
- 함정: fake 함수의 출력 모양·dtype이 실제와 다르면 컴파일 결과가 틀린다

```
@torch.library.custom_op("scan::scan_fwd", mutates_args=(), device_types="cuda")
@scan_fwd.register_fake
```

