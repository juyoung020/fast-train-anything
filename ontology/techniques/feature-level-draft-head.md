# 초안 모델을 따로 두지 않고 목표 모델 은닉 특징(+직전 토큰 임베딩)에서 다음 특징을 외삽하는 1층 헤드로 초안 생성 (`feature-level-draft-head`)

- 분류: `speculative-decoding`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: 초안 모델을 따로 두지 않고 목표 모델 은닉 특징(+직전 토큰 임베딩)에서 다음 특징을 외삽하는 1층 헤드로 초안 생성, lm_head·임베딩은 목표 모델 것 공유

## 사례

### [SafeAILab/EAGLE](../../analyses/SafeAILab__EAGLE.md)

- 근거: [eagle/model/cnets.py · Model.forward, Model.topK_genrate](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/cnets.py)
- 효과: claim: EAGLE-1 13B 일반 디코딩 대비 3배, Medusa 대비 1.6배; source: README.md; conditions: 2x RTX 3090, fp16, Vicuna 13B
- 학습에 쓰는 법: 롤아웃 생성 지연이 큰 RL 에서 정책의 은닉 특징으로 학습한 가벼운 헤드를 초안으로 쓴다(정책 업데이트 때 헤드도 갱신 필요)
- 함정: 초안 어휘를 줄이면(draft_vocab_size) d2t 매핑으로 목표 어휘 id 로 되돌려야 한다

