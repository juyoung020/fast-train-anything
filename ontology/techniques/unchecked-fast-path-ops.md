# 검사 있는 공개 API와 검사 없는 fast_* 핫패스 함수를 분리 (`unchecked-fast-path-ops`)

- 분류: `training-loop`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- 근거: [pina/_src/core/operator.py · fast_grad, fast_div, fast_laplacian vs grad, div, laplacian](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/core/operator.py)
- 학습에 쓰는 법: 학습 루프 안 손실 계산은 검증 끝난 fast 경로만 호출
- 함정: 벡터 출력은 성분마다 autograd.grad를 반복(create_graph=True) — 성분 수에 비례하는 역전파

```
Unlike ``grad``, this function performs no internal checks on input and
output tensors. ... It is designed to enhance computation speed.
```

