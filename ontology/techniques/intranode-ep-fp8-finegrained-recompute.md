# 노드 내 전문가 병렬 + 메모리 효율 PP 스케줄 + FP8 혼합정밀 + 세밀한 재계산 조합 (`intranode-ep-fp8-finegrained-recompute`)

- 분류: `low-precision-training`
- 병목: `activation-memory`, `communication`
- 사용 저장소: 1개

## 사례

### [ref/baidu](../../analyses/ref__baidu.md)

- 근거: [https://github.com/PaddlePaddle/ERNIE · Scaling-Efficient Infrastructure](https://github.com/ref/baidu/blob/0000000000000000000000000000000000000000/https://github.com/PaddlePaddle/ERNIE)
- 효과: claim: 최대 ERNIE 4.5 사전학습 MFU 47%; source: https://github.com/PaddlePaddle/ERNIE; conditions: 424B 계열
- 학습에 쓰는 법: EP 를 NVLink 안에 가둬 all-to-all 비용 제한.
- 함정: README 수준 근거 — 세부 수치는 기술 보고서

