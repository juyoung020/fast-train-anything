# kyegomez/OpenMythos 분석

- 커밋 155430a88d2a98322fc4c79b2a067792c3c9579a / 별 14.9k / MIT / relevance: partial

## 개요
공개 문헌을 바탕으로 추측한 재귀 깊이 트랜스포머(RDT). Prelude 층 → 루프 반복 블록(최대 16회, 루프 인덱스 RoPE·깊이별 LoRA) → Coda. 주의는 MLA/GQA(flash-attn 선택), FFN 은 공유+라우팅 MoE, ACT 정지. FineWeb-Edu FSDP 사전학습 스크립트 포함. 성능 수치 없음.

## 기법
1. **ACT 조기 정지**: 위치별 누적 확률, 남은 확률(remainder) 처리, 전부 멈추면 break(`halted.all()`).
2. **보조 손실 없는 MoE 균형**: 편향은 top-k 선택에만.
3. **시퀀스 패킹 고정 형상**: 롤링 버퍼로 문서를 이어 고정 길이 → FSDP 재계산·패딩 마스크 제거.
4. **bf16/fp16 MixedPrecision**, 선형 warmup→코사인 LR.
5. **원자적 체크포인트**: tmp + os.replace, keep_last.
6. **벤치 함수**: warmup + median + synchronize.

## 반면교사 (핵심)
```python
for i in range(self.topk):
    for eid in range(self.n_experts):
        mask = expert_ids == eid
        if not mask.any():      # 전문가마다 호스트 동기화
            continue
        out[mask] += token_scores[mask] * self.routed_experts[eid](flat[mask])
```
- 전문가 수×top-k 만큼 동기화·작은 GEMM. 토큰을 전문가별로 정렬해 한 번에 그룹 GEMM 하는 것이 정석.
- KV 캐시 `torch.cat` 누적, ACT 의 매 반복 `halted.all()` 동기화.

## 학습에 쓰는 법
적응 반복 계산은 마스크 + 드문 탈출 검사, 가변 길이는 패킹, 체크포인트는 원자적 쓰기. MoE 류 희소 디스패치는 루프 대신 정렬·그룹 연산.

## 출처
- https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/open_mythos/main.py
- https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/training/3b_fine_web_edu.py
- https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/tests/bench_vs_transformer.py
