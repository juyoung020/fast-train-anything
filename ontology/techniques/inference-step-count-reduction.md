# 학습 100 스텝, 추론은 num_inference_steps/timesteps 로 줄이거나 다른 스케줄러(DPM-Solver 등)로 교체 (`inference-step-count-reduction`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/models/diffusion/model.py · SamplingCfg.num_inference_steps / timesteps / inference_scheduler_cls](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py), [examples/franka/configs/spheres/inference.yaml · sampling_cfg](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/examples/franka/configs/spheres/inference.yaml)
- 학습에 쓰는 법: 확산 정책을 RL 롤아웃 행동 생성에 쓸 때 추론 스텝을 줄인 스케줄러로 바꾸고 성공률로 판정한다.
- 함정: 예시 설정은 DDPMScheduler 그대로라 추론 스텝 절감은 사용자가 켜야 함

