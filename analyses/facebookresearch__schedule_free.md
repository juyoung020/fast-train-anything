# facebookresearch/schedule_free

## 개요
"The Road Less Scheduled" 구현. 모멘텀을 세 수열로 바꾼다: 기울기 지점 y=(1−β)z+βx, 기본 스텝 z←z−γ∇f(y), 평가 지점 x=가중 평균(z). 학습률 스케줄·종료 스텝 지정 없이 코사인/선형 감쇠와 같거나 낫다고 주장. x 는 저장하지 않고 y·z 로 복원해 메모리는 기본 옵티마이저와 같다.

## 속도 주장
README 에 정량 수치 없음(AlgoPerf 제출물 포함).

## 기법
### 1. Schedule-Free 갱신 (schedule-free-averaging, lr-warmup-weighted-averaging)
```python
weight = ((k+1)**r) * (lr_max**weight_lr_power); weight_sum += weight; ckp1 = weight/weight_sum
torch._foreach_lerp_(y, z, weight=ckp1)
torch._foreach_add_(y, grad_normalized, alpha=lr*(beta1*(1-ckp1)-1))
torch._foreach_sub_(z, grad_normalized, alpha=lr)
```
- 파라미터 버퍼 p 는 학습 중 y. 업데이트 두 줄로 x 의 평균 갱신과 y 재보간을 합쳐 한 번에.
- 평균 가중치에 lr_max^power 를 곱해 워밍업 초기 기여를 줄임.

### 2. x 를 저장하지 않는 모드 전환 (interpolate-instead-of-store)
eval(): p.lerp_(z, 1−1/β1) 로 y→x, train(): p.lerp_(z, 1−β1) 로 x→y.

### 3. foreach 경로 (multi-tensor-fused-optimizer-step)
_foreach_mul_/addcmul_/div/sqrt_/lerp_ 로 리스트 전체 처리.

## 학습에 쓰는 법
- 학습 길이를 모르는 RL 에 적합: 아무 때나 eval() 하면 평균 가중치.
- HPO 에서 스케줄 관련 차원(감쇠 종류·길이) 제거.
- 함정: BatchNorm 재계산, beta 민감, optimizer.train()/eval() 누락.

## 검증·측정
test_schedulefree.py: 메모리 절약판 대 Reference 판 대조.

## 출처
- https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py
- https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/README.md
- https://arxiv.org/abs/2405.15682
