# NVIDIA/Model-Optimizer

## 개요
NVIDIA 모델 최적화 툴킷. 양자화(PTQ/QAT, INT8·FP8·NVFP4·MX), 가중치 2:4 희소화, 학습 없는 어텐션 희소화, 증류·가지치기, 배포 체크포인트 내보내기.

## 속도 주장
저장소 수치는 문서·예제 중심이라 기록하지 않음.

## 기법
### 1. skip-softmax 타일 생략 (BLASST)
플래시 어텐션 Triton 커널 안에서 타일 최대 점수가 누적 행 최대 + log2 임계값보다 작은 행만 있으면 그 타일의 softmax·V 로드·BMM2 를 모두 건너뜀. 판단은 tl.min 하나로 타일 단위.

### 2. N:M softmax 희소 — 불리언 top-N
4개 원소 상위 N 개를 비교 6번과 AND/OR 다수결로 결정. 정수 변환·정렬 없이 레지스터에서 끝남.

### 3. FP8 max 보정·가짜양자화
amax 를 축별 누적 최대로 모으고 448/amax 로 E4M3 가짜양자화. CUDA 확장이 단일 스케일·축별 스케일 커널을 따로 제공. 단 collect 의 assert 가 매번 호스트 동기화.

## 학습에 쓰는 법
- 긴 문맥 추론 비용 절감: 재학습 없이 skip-softmax 임계값만 보정.
- 소그룹 top-k 마스크는 분기 없는 비교망으로.
- 보정 코드를 학습 루프에 넣을 때 assert 동기화 제거.

## 반면교사
- 매 배치 torch.any assert = GPU 유휴.

## 출처
- https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py
- https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/quantization/calib/max.py
- https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/quantization/tensor_quant.py
