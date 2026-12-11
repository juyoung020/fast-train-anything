# 혼합 dense/sparse 블록 행렬 유틸(libsparse), 선형 UVLM 은 use_sparse 기본 (`auto-dense-sparse`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: jacobian=AUTO 면 nv>32 일 때 희소 제약 Jacobian/Hessian / 혼합 dense/sparse 블록 행렬 유틸(libsparse), 선형 UVLM 은 use_sparse 기본

## 사례

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- 근거: [sharpy/linear/src/libsparse.py · csc_matrix, block_dot, solve](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/linear/src/libsparse.py), [sharpy/linear/src/linuvlm.py · settings_default_dynamic['use_sparse'] = True](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/linear/src/linuvlm.py)
- 학습에 쓰는 법: 상태공간 조립에서 희소 블록은 CSC 로 유지해 메모리·곱셈 비용을 줄인다.
- 함정: C·D 는 어차피 dense(docstring) — 희소화 이득은 A·B 에 한정

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/io.py · is_sparse](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/io.py)
- 학습에 쓰는 법: 자유도에 따라 dense/희소를 자동 전환해 메모리와 대역폭을 맞춘다.
- 함정: 기존 메모(nv>60)는 이 커밋에서 nv>32 로 바뀜
- 함정: dense 는 nv 상한 넘으면 ValueError

```
if mjm.opt.jacobian == mujoco.mjtJacobian.mjJAC_AUTO:
  if mjm.nv > 32:
    return True
```

