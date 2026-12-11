# step·lr·inv_scale 을 장치 텐서로 두고 커널이 포인터로 읽어 옵티마이저를 CUDA Graph 에 캡처 가능하게(호스트 스칼라 제거) (`graph-capturable-optimizer`)

- 분류: `gpu-residency`
- 병목: `gpu-idle`, `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- 근거: [csrc/multi_tensor_adam.cu · AdamCapturableFunctor (const float* lr, const float* inv_scale, *step)](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_adam.cu), [apex/optimizers/fused_adam.py · FusedAdam(capturable=True)](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/optimizers/fused_adam.py)
- 학습에 쓰는 법: 학습 스텝 전체(순방향·역방향·옵티마이저)를 한 CUDA Graph 로 묶으려면 스칼라 하이퍼파라미터를 장치 텐서로
- 함정: capturable 이면 lr 을 GPU 텐서로 바꿔야 함(fused_adam.py), 스케줄러가 호스트 float 를 쓰면 그래프와 충돌

```
beta1_correction = 1 - pow(beta1, *step);      // step 을 장치에서 읽음
r_g[ii] = static_cast<MATH_T>(g[i]) * (*inv_scale);
if (*noop_gmem == 1) return;                    // 오버플로 시 장치 플래그로 건너뜀(호스트 확인 없음)
```

