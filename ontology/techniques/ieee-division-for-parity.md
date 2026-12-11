# CUDA 에서 __fdiv_rn(정확 반올림 나눗셈)로 CPU 와 같은 결과 (`ieee-division-for-parity`)

- 분류: `precision`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · _div_rn](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: GPU 포팅을 CPU 참조와 비트/근접 대조할 때 민감한 연산만 정확 반올림 인트린식으로 고정.
- 함정: fast-math 근사 나눗셈은 CPU 참조·결정성 대조를 깨뜨릴 수 있음(추정: 그래서 민감한 곳만 rn)

```
@wp.func_native(snippet="""
#if defined(__CUDA_ARCH__)
  return __fdiv_rn(x, y);
#else
  return x / y;
#endif""")
```

