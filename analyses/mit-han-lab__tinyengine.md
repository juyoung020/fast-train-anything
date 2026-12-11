# mit-han-lab/tinyengine 분석

## 개요
MCUNet(NeurIPS 2020/2021/2022)의 MCU 추론·학습 엔진. 파이썬 코드 생성기(code_generator) + C 커널(TinyEngine). 2024-11 이후 정체된 연구 코드. 커밋 `47bb283`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 속도 1.1–18.6배, 피크 메모리 1.3–3.6배 감소 | README.md | STM32H743, TFLM·CMSIS-NN·X-CUBE-AI 대비 |
| MobileNetV2 피크 메모리 8배 감소(patch-based) | README.md | |

## 기법
1. **In-place depthwise** (`patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c`). 채널 하나를 패딩 포함 임시 버퍼(HWC→CHW)로 옮기고 그 채널의 출력을 입력 자리에 씀. 피크 = 활성 1개 + 채널 1개.
2. **Patch-based inference** (`code_generator/PatchBasedUtil.py`). 분할 지점까지 공간 패치로 실행, 수용 영역으로 패딩 계산. 겹침만큼 재계산.
3. **전체 위상 메모리 스케줄** (`GeneralMemoryScheduler.py`). in-place 연산은 같은 버퍼 인덱스, 피크 = arena 피크 + im2col + kernel 버퍼.
4. **층별 특화 코드 생성** + 연산자 융합·HWC→CHW 가중치 변환·언롤(README 목록).

## 반면교사
- 테스트 없음, 연구 코드 정체.

## 출처
- https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/README.md
- https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/TinyEngine/src/kernels/int_forward_op/patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c
- https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/PatchBasedUtil.py
- https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/GeneralMemoryScheduler.py
