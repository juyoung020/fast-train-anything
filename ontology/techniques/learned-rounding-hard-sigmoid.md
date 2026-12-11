# 반올림 방향(floor+p)을 학습 가능한 p=clamp(sigmoid(v)(ζ-γ)+γ,0,1) 로 두고 평가 때 p>0.5 로 굳힘(AdaRound) (`learned-rounding-hard-sigmoid`)

- 분류: `quantization`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [Xilinx/brevitas](../../analyses/Xilinx__brevitas.md)

- 근거: [src/brevitas/core/function_wrapper/learned_round.py · LearnedRoundHardSigmoid](https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/function_wrapper/learned_round.py)
- 학습에 쓰는 법: 학습 끝난 정책망을 저비트로 내릴 때 층별 출력 재구성 손실로 반올림 방향만 짧게 학습
- 함정: ζ=1.1, γ=-0.1 로 늘린 뒤 클램프해야 p 가 0/1 에 실제로 도달(기울기 0 지점 생김)
- 함정: 정규화 항으로 p 를 0/1 쪽으로 밀어야 평가 때 굳힘 오차가 작음

```
p = torch.sigmoid(p)
p = p * (self.learned_round_zeta - self.learned_round_gamma) + self.learned_round_gamma
p = torch.clamp(p, 0.0, 1.0)
if not self.training:
    return p > 0.5
...
def round_forward(self, x, p): return floor_ste(x) + p
```

