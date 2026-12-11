# 행이 너무 커 레지스터에 다 못 들면 스필 대신 smem/GMEM 에서 다시 읽기(재로드) 설계, NCU 로 스필 진단 (`register-spill-avoid-reload`)

- 분류: `registers-occupancy`
- 병목: `memory-bandwidth`, `register-pressure`
- 사용 저장소: 1개

## 사례

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- 근거: [media/2025-07-10-membound-sol.md · Hardware-aware load & store strategy / Memory throughput](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md)
- 학습에 쓰는 법: 커널 입력 크기를 키울 때 처리량이 급락하면 먼저 스필(ncu local memory)을 의심
- 함정: 스필은 로컬메모리(HBM)로 써지므로 메모리형 커널을 치명적으로 느리게 함 — SASS 의 STL/LDL 확인

```
Sometimes, we can reload inputs from GMEM/SMEM to registers to relieve the register usage, and prevent unnecessary register spilling.
(Liger softmax: 32k → 65k 에서 ~3.0 → ~2.0 TB/s, NCU 상 대량 레지스터 스필로 추정)
```

