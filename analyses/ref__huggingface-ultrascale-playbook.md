# ref/huggingface

- URL: https://huggingface.co/spaces/nanotron/ultrascale-playbook
- commit: `0`
- relevance: core

## 개요

Ultra-Scale Playbook — 512 GPU까지 4,100회 이상 실험으로 정리한 메모리 공식·병렬화 선택 규칙.

## 기법

### memory-budget-formula-first — 파라미터당 16바이트(bf16 2+기울기 2+fp32 마스터 4+Adam 8, fp32 누적 시 20), 활성 = L·s·b·h·(34+5·a·s/h)로 먼저 계산하고 병렬화 결정

- 분류 `diagnose`, 병목 memory-capacity, activation-memory
- 근거: [https://nanotron-ultrascale-playbook.static.hf.space/index.html · Memory usage in Transformers](https://nanotron-ultrascale-playbook.static.hf.space/index.html)
- 효과: 선택 재계산으로 GPT-3 175B 활성 70%↓, 계산 2.7%↑; 전체 재계산은 30-40%↑ ()
- 함정: TP 를 노드 밖(8→16)으로 내면 ~43% 저하, PP 는 ~14%
- 함정: DP 512 넘으면 통신을 다 못 숨김
- 학습에 쓰는 법: mbs 최대→DP→기울기 누적 순으로 전역 배치 맞추기.

## 메모

- ZeRO-3 통신 3Ψ vs ZeRO-2 2Ψ; 1F1B 는 버블 (p-1)/m 을 줄이지 않고 활성 메모리만 줄임.
