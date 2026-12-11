# 가장 시끄러운 첫 스텝은 망 평가 없이 스케줄러 공식으로(eps≈x_T) (`analytical-first-denoise-step`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/models/diffusion/model.py · ContextTrajectoryDiffusionModel._analytical_first_step](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- 학습에 쓰는 법: 반복 정제 추론에서 첫 반복처럼 망 출력이 사실상 정해진 단계는 해석식으로 대체해 망 평가 한 번을 줄인다.
- 함정: 결과를 바꾸는 근사이므로 검증기(충돌·실현성) 성공률로 판정해야 함

```
At the first (noisiest) timestep, the noisy input is a good
approximation of epsilon, so we skip the network prediction and
directly compute x_{t-1} using the scheduler formula.
```

