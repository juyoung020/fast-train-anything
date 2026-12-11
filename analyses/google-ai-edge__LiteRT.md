# google-ai-edge/LiteRT 분석

## 개요
TFLite 후속. CompiledModel API(가속기 자동 선택, 비동기, NPU 디스패치), CPU=XNNPACK, GPU=ML Drift. 커밋 `58a2096`.

## 속도 주장
README에 정량 수치 없음.

## 기법
1. **버퍼 요구조건 무복사** (`litert/runtime/compiled_model.cc`). 크기·정렬 검사 통과 시 `RegisterTensorBuffer`, 텐서를 `kTfLiteNonCpu`로 표시해 TFLite가 할당 안 함. 실패하면 custom allocation(복사).
2. **이벤트 비동기** — 출력 버퍼에 이벤트가 있으면 async 유지, 동기 모드면 `event->Wait(-1)`.
3. **가속기 자동 선택·디스패치** — NPU 벤더 디스패치 라이브러리를 런타임에 로드.
4. **읽기 전용 모델 뷰** — GPU/NPU 모델은 COW 커밋 낭비 제거.
5. 버퍼 종류: AHWB·DmaBuf·FastRpc·GL·OpenCL(fp16/packed/image)·WebGPU·Metal.

## 학습에 쓰는 법
전처리 출력 버퍼를 추론 백엔드 형식으로 할당하고 이벤트로 연결해 CPU 대기·복사 제거.

## 출처
- https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc
- https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/cc/litert_compiled_model.h
- https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/cc/litert_tensor_buffer_types.h
- https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/README.md
