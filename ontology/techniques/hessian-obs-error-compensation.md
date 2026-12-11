# 층별 Hessian(2XX^T) 역행렬의 상삼각 Cholesky 인자로 열 단위 양자화·가지치기 후 남은 열에 오차 보정(OBS), 128열 블록 지연 갱신 (`hessian-obs-error-compensation`)

- 분류: `quantization`
- 병목: `algorithmic-complexity`, `correctness-risk`, `ill-conditioning`, `memory-capacity`
- 사용 저장소: 3개

다른 이름: BlockLDLQ — Hessian 의 블록 LDL 분해로 벡터 단위 양자화 오차를 남은 열에 보정(GPTQ 와 동등) / GPTQ Hessian 누적을 바이트 예산으로 청크 분할(FP32 스테이징 버퍼 재사용), Cholesky 실패 시 감쇠 후보로 복구 / 층별 Hessian(2XX^T) 역행렬의 상삼각 Cholesky 인자로 열 단위 양자화·가지치기 후 남은 열에 오차 보정(OBS), 128열 블록 지연 갱신

## 사례

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- 근거: [lib/algo/quip.py · incoherence_preprocess (Lhr) / low_rank_preprocess](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py)
- 학습에 쓰는 법: 벡터 양자화에서도 2차 오차 보정 틀은 같다

### [IST-DASLab/sparsegpt](../../analyses/IST-DASLab__sparsegpt.md)

- 근거: [sparsegpt.py · SparseGPT.fasterprune](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py), [sparsegpt.py · SparseGPT.add_batch](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py)
- 학습에 쓰는 법: 학습 끝난 정책·가치망을 재학습 없이 희소화·저비트화해 롤아웃 추론 비용을 낮출 때, 보정 데이터 몇 백 개로 오차를 최소화하는 기본 해법
- 함정: Hessian 대각이 0인 죽은 입력은 H=1·W=0 으로 처리, 평균 대각의 1%(percdamp) 감쇠를 더해야 Cholesky 가 안 깨짐
- 함정: TF32 를 꺼서(allow_tf32=False) Hessian·갱신 정밀도 확보
- 함정: Hessian 은 실행 평균(H *= n/(n+tmp))으로 누적해 표본 수에 무관한 크기 유지

```
H = torch.linalg.cholesky(H); H = torch.cholesky_inverse(H)
H = torch.linalg.cholesky(H, upper=True); Hinv = H
err1 = (w - q) / d
W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
...
W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])   # 블록 끝에 한 번에 GEMM 으로 지연 갱신
```

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- 근거: [gptqmodel/quantization/gptq.py · GPTQ.resolve_hessian_chunk_size / recover_damped_hessian_factor](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py)
- 학습에 쓰는 법: 큰 층의 2차 통계는 메모리 예산 청크로 누적하고 분해 실패는 감쇠 증가로 복구
- 함정: 같은 누적기에 두 addmm_ 가 동시에 쓰지 않도록 _can_accumulate_into 검사

