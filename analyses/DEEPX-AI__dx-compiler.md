# DEEPX-AI/dx-compiler 분석

## 개요
DX-COM 설치·문서·에이전트 스킬. 컴파일러 본체는 바이너리. 커밋 `3213281`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| GPU 양자화로 컴파일 시간 2–5배 단축 | .deepx/toolsets/config-schema.md | 컴파일 시간 |

## 기법
1. **PPU 후처리** — 신뢰도 필터·argmax를 NPU에서, NMS만 CPU. conf_thres 컴파일 시 고정.
2. **전처리 체인 선언** — 보정·추론 동일 체인.
3. **보정 방법 선택** — ema/minmax/iqr, 개수 1~1000 시도.
4. **배치 1·정적 형상 검사**.
5. Q-PRO(DXQ-P0~P5), QAT(Q-Master).

## 출처
- https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/toolsets/config-schema.md
- https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/memory/common_pitfalls.md
