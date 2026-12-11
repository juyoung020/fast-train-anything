# minGRU 게이트·하이웨이·리셋을 융합한 순방향/역방향 스캔 커널(타일 공유메모리 변형 포함) (`mingru-fused-scan`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/algo.cu · mingru_gate, mingru_scan_forward, mingru_scan_forward_row (MINGRU_TILE __shared__)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu)
- 학습에 쓰는 법: 순환 정책에서 LSTM 대신 게이트가 입력에만 의존하는 minGRU 를 써 스캔 1커널로 학습
- 함정: 학습 스캔이 롤아웃과 같은 저장 정밀도로 상태를 반올림해야 old logprob 과 일치

```
float h_tilde = (hv >= 0.0f) ? hv + 0.5f : sigmoid(hv);
ht = lerp(ht, h_tilde, sigmoid(gv));
out[cur] = from_float(lerp(xv, ht, sigmoid(pv)));
ht = to_float(from_float(ht));   // 롤아웃 정밀도와 일치
```

