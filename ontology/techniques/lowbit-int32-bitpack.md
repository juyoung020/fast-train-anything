# n비트 정수 가중치를 int8/16/32/64 컨테이너에 마스크·시프트·OR 로 묶고 (`lowbit-int32-bitpack`)

- 분류: `memory-saving`
- 병목: `host-sync`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: n비트 정수 가중치를 int8/16/32/64 컨테이너에 마스크·시프트·OR 로 묶고(n_pack=컨테이너 비트/n) 역방향은 왼쪽 시프트 후 산술 오른쪽 시프트로 풀기

## 사례

### [intel/neural-compressor](../../analyses/intel__neural-compressor.md)

- 근거: [neural_compressor/torch/algorithms/weight_only/modules.py · INCWeightOnlyLinear.pack_tensor_with_torch](https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/weight_only/modules.py)
- 학습에 쓰는 법: 저비트 체크포인트·정책 가중치 저장 포맷. 단 패킹은 (W.view(-1,n_pack) << shifts).sum(-1) 처럼 한 번에
- 함정: 이중 파이썬 루프 안 accelerator.synchronize() 가 열마다 장치를 멈춤 — 패킹은 한 번의 벡터화된 shift/sum 으로 바꿔야 함
- 함정: 부호 있는 값 풀기는 왼쪽 시프트 후 산술 오른쪽 시프트로 부호 확장

```
for j in range(packed_tensor.shape[1]):
    tmp = raw_tensor[:, start:end].type(self.compression_dtype)
    tmp &= mask
    for e in range(tmp.shape[1]):
        tmp[:, e] = tmp[:, e] << (self.bits * e)
        packed_tensor[:, j] |= tmp[:, e]
        accelerator.synchronize()     # 원소 열마다 장치 동기화
```

