# 추론 시 모든 역확산 스텝(난수·문맥 임베딩 포함)을 그래프 하나로 캡처 (`whole-sampling-loop-graph`)

- 분류: `launch-sync`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/models/diffusion/model.py · ContextTrajectoryDiffusionModel.sample (use_cuda_graph)](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- 학습에 쓰는 법: 확산·반복 정제형 정책(diffusion policy)이나 여러 스텝 롤아웃 추론을 롤아웃 루프에서 부를 때 전체 루프를 그래프 하나로 재생한다.
- 함정: 샘플링 설정(배치·스텝 수·return_chain)을 바꾸면 _reset_cuda_graph 로 다시 캡처해야 함
- 함정: 결과는 정적 trajectory_buffer 로 나오므로 다음 replay 전에 복사해 둬야 함

```
if self.graph is None:
    for _ in range(5):                 # 워밍업
        x, chain = _sample(self.context_buffer)
    self.graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(self.graph):
        x, chain = _sample(self.context_buffer)
        self.trajectory_buffer.copy_(x)
else:
    self.graph.replay()
```

