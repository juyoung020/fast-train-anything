# lucidrains/lion-pytorch

## 개요
Lion(EvoLved Sign Momentum, Google Brain 2023)의 PyTorch 구현. 업데이트 = sign(β1·m + (1−β1)·g), 모멘텀 m ← β2·m + (1−β2)·g. 상태는 m 하나(Adam 의 절반). 기본(lion_pytorch.py), foreach, Triton 융합 커널, Cautious 변종.

## 속도 주장
없음(README 는 경험담 위주).

## 기법
### 1. 부호 업데이트 (sign-momentum-update)
모든 성분이 ±lr 로 같은 크기 → 업데이트 RMS 가 커서 lr 을 AdamW 의 1/3~1/10 로. 상태 메모리 절반.

### 2. Triton 단일 패스 융합 커널 (single-pass-fused-optimizer-kernel)
```python
p = p * (1 - lr * wd)
diff = exp_avg - grad
update = diff * beta1 + grad            # = lerp(exp_avg, grad, 1-β1)
update_sign = tl.where(update > 0, -lr, lr)
p = p + update_sign * (update != 0)     # sign(0)=0 보존
exp_avg = diff * beta2 + grad           # diff 재사용
```
- 읽기 3(p,g,m), 쓰기 2(p,m) — 원소당 바이트 최소. BLOCK_SIZE 128(4 warps)/1024(8 warps) autotune.
- **함정**: 제자리 갱신 커널을 autotune 하면 후보마다 실행되어 파라미터가 여러 번 갱신 → restore_value 로 복원.

### 3. Cautious 마스크 (cautious-update-mask)
(update·grad)>0 인 성분만 전부 적용, 나머지는 cautious_factor 배.

## 학습에 쓰는 법
큰 배치 사전학습에서 Adam 대체로 메모리·대역폭 절감. README 기록상 RL·작은 배치에서는 부정적 결과가 있으니 A/B 로 확인.

## 출처
- https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/triton.py
- https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/foreach.py
- https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/cautious_lion.py
- https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/README.md
