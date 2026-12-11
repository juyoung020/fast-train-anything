# KellerJordan/cifar10-airbench

## 개요
CIFAR-10 학습 스피드런. 94% 2.59초, 96% 27.3초(A100). 의존성 없는 단일 파일 PyTorch 스크립트로, 데이터 파이프라인·초기화·옵티마이저·컴파일·측정 요령이 모두 담긴 "학습 시간 단축 교본". hlb-CIFAR10 계보, 논문 arXiv 2404.00498.

## 속도 주장
| 스크립트 | 정확도 | 시간 | PFLOPs |
|---|---|---|---|
| airbench94_muon.py | 94.01% | 2.59s | 0.29 |
| airbench96_faster.py | 96.00% | 27.3s | 3.1 |
| (legacy) airbench94_compiled | 94.01% | 3.09s | 0.36 |
| 기준 ResNet-18 | 96.0% | 7분 | 32.3 |

## 기법
### 1. GPU 상주 데이터 + 배치 증강 (gpu-resident-dataset-augmentation) — 전처리 줄이기
```python
data = torch.load(data_path, map_location=torch.device("cuda"))
self.images = (self.images.half() / 255).permute(0, 3, 1, 2).to(memory_format=torch.channels_last)
# 무작위 이동: 이미지별 슬라이스 대신 이동량별 마스크 (2r+1)회 × 2
for s in range(-r, r+1):
    mask = (shifts[:, 0] == s); images_tmp[mask] = images[mask, :, r+s:r+s+crop_size, :]
```
DataLoader·워커 스레드·핀 메모리·H2D 전송이 전부 없다. uint8 를 GPU 로 옮긴 뒤 변환이 사전처리된 fp16 을 읽는 것보다 빠름(주석).

### 2. 결정적 전처리 1회 캐시 (precompute-once-augment-cache) + 교대 뒤집기 (alternating-flip-augmentation)
정규화·무작위 뒤집기·반사 패딩은 epoch 0 에만. 이후 에폭은 crop + 홀수 에폭 전체 flip.

### 3. 패치 화이트닝 초기화 (patch-whitening-init)
2×2 패치 공분산 eigh → ±고유벡터/√(λ+ε) 를 첫 conv 에, 가중치 고정. 바이어스는 3에폭만 학습(detach 인자로 재컴파일 없이).

### 4. Muon + fused SGD (newton-schulz-orthogonalized-update)
conv 필터는 Muon(NS 3회, 매 스텝 가중치 노름 √fan_out 으로 재정규화), 바이어스·헤드는 `SGD(fused=True)`.

### 5. 컴파일 (precompile-workload, static-args-recompile-guard, channels-last-cudnn-benchmark)
max-autotune 컴파일 모델을 200회 실행에 재사용, 첫 실행은 가짜 라벨 워밍업. 96판은 bias 학습/고정 두 컴파일 모델을 state_dict 로 전환.

### 6. 대리모델 어려운 샘플 선별 (proxy-model-hard-example-selection) — 96판
폭 32/64/64 대리모델이 배치 1024 중 손실 상위 512 를 마스크로 기록(역전파는 4스텝에 1번), 큰 모델은 그 마스크로 절반만 학습.

## 검증·측정
- CUDA 이벤트로 학습 구간만 합산(평가·로그·TTA 제외), torch.cuda.synchronize 후 elapsed_time.
- n=200 평균·표준편차, 코드 원문을 log.pt 에 저장.

## 반면교사
- (없음) — 오히려 평가·로그를 타이머 밖에 두는 정석 예.

## 출처
- https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py
- https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench96_faster.py
- https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/README.md
