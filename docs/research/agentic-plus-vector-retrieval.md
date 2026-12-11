# 에이전트 검색 + 벡터 RAG 병합 구조 — 레퍼런스 조사 (2026-12-12)

목적: 온톨로지(기법 1,904개, 저장소 609개의 근거 코드)를 에이전트에게 토큰으로 통째로 주지 않고, 필요한 조각만 찾아 주는 검색 구조를 정하기 위해 큰 회사들의 운영 구조를 조사했다.

표기: **[1차]** 회사 공식 문서·블로그, **[논문]** arXiv, **[2차]** 개인·업체 블로그(단서로만 사용).

## 1. 회사별 구조

### Microsoft — Azure AI Search "agentic retrieval" (Foundry IQ)
- 지식 베이스가 조정층. LLM이 대화 맥락으로 질의를 여러 하위 질의로 쪼갬 → 여러 검색원에 병렬 검색 → 의미 재순위 → 결과 병합.
- "노력 단계"를 둠. 최소 단계는 LLM 계획을 건너뛰어 비용·지연을 줄임.
- LLM 계획·답변 합성은 아직 프리뷰. 이름이 Azure AI Search / Foundry IQ 로 혼재.
- 출처 [1차]:
  - https://learn.microsoft.com/en-us/azure/search/agentic-retrieval-overview
  - https://learn.microsoft.com/en-us/azure/search/agentic-retrieval-how-to-create-pipeline
  - https://learn.microsoft.com/en-us/azure/search/get-started-portal-agentic-retrieval
  - https://github.com/MicrosoftDocs/azure-ai-docs/blob/main/articles/search/agentic-retrieval-overview.md
  - 예제: https://deepwiki.com/Azure-Samples/azure-search-openai-demo/4.3-agentic-retrieval-with-knowledge-base

### Glean — 기업 검색
- 바닥은 하이브리드: 키워드(lexical) 검색 + 스스로 학습하는 언어 모델 + 지식 그래프.
- 질의 종류로 라우팅: 빠른 검색으로 충분한지, 여러 단계 계획이 필요한지 먼저 판단.
- 검색 계획 전용 모델 Waldo(강화학습)가 내부 검색·사람 검색·웹 검색 도구 사용을 계획하고, 큰 모델은 계획하지 않음. 지연 약 50%↓, 토큰 약 25%↓ (회사 발표).
- 권한 검사를 검색 단계 안에 넣음(사후 필터가 아님).
- 출처 [1차, 회사 주장]:
  - https://www.glean.com/blog/agentic-reasoning-future-ai
  - https://www.glean.com/blog/waldo-launch
  - https://www.glean.com/blog/knowledge-graph-agentic-engine
  - https://www.glean.com/perspectives/exploring-gleans-approach-search-planning-vs-deep-reasoning-in-ai
  - https://www.glean.com/blog/live-fall-25-agentic-engine2-performance
  - https://docs.glean.com/security/how-code-search-works

### Anthropic — Contextual Retrieval
- 조각을 임베딩·BM25 색인하기 전에, 그 조각이 문서에서 무엇인지 설명하는 짧은 맥락을 앞에 붙임.
- 맥락 임베딩 + 맥락 BM25 + 재순위로 상위 20개 검색 실패율 5.7% → 1.9% (67%↓, 내부 측정).
- 반론: 2026 독립 평가에서는 효과가 작음(아래 논문).
- 출처:
  - [1차] https://www.anthropic.com/engineering/contextual-retrieval
  - [1차] https://platform.claude.com/cookbook/capabilities-contextual-embeddings-guide
  - [논문, 반론] https://arxiv.org/pdf/2610.10170

### 코딩 에이전트 — Cursor 등
- 2025 Cursor 연구: grep 에 의미 검색을 더하면 정확도 평균 +12.5%(모델별 6.5~23.5%), 1,000개 이상 파일 저장소에서 코드 유지율 +2.6%.
- 2026: 모델이 grep 을 충분히 잘 써서 임베딩 색인을 끈다는 보도(단일 출처, 미확인). 여전히 하이브리드라는 글도 있음.
- 별도 측정: 의미 검색 + 짧게 읽기로 버려지는 파일 읽기 1/3 → 1/8.
- 출처 [2차]:
  - https://www.zenml.io/llmops-database/enhancing-ai-coding-agent-performance-with-custom-semantic-search
  - https://dbggr.dev/articles/embeddings-vs-grep-agentic-search/
  - https://www.pathrule.io/writing/why-not-just-let-your-coding-agent-grep
  - https://kupczynski.info/posts/cursor-semantic-search/
  - https://www.samuelfaj.com/en/blog/codebase-rag-only-works-when-the-agent-asks-well/
  - https://sumitbopche01.medium.com/beyond-vector-search-how-claude-and-openai-agents-actually-find-information-in-documents-ce41336ab5b3

## 2. 논문
- EnterpriseRAG-Bench: 기업 질문에서 벡터만 쓰는 검색이 약함. 에이전트식 bash 탐색은 정확하지만 질문당 최대 10분, BM25·벡터는 수 초. https://arxiv.org/pdf/2605.05253
- 하이브리드 RAG + 지식 그래프 확장 + RRF 병합 + 조각 단위 근거 평가(통신사 사례). https://arxiv.org/pdf/2609.01617
- AgenticRAG: 기업 지식 베이스용 에이전트 검색. https://arxiv.org/pdf/2605.05538
- VDGR-RAG: 벡터·디렉터리·그래프·반성 결합. https://arxiv.org/pdf/2608.07994
- 텍스트+표 문서에서 BM25 부터 Corrective RAG 까지 비교. https://arxiv.org/pdf/2604.01733
- 조각 나누기 전략 평가(Reconstructing Context). https://arxiv.org/pdf/2504.19754

## 3. 업계 정리 글 [2차]
- https://www.atolio.com/blog/enterprise-rag-guide — BM25 + 벡터 + 재순위를 기본으로, 다단계 질문엔 그래프.
- https://www.babybots.ai/blog/enterprise-rag-architecture-2026 — 하이브리드가 운영 기본, 에이전트 RAG 는 복잡한 다단계 작업용.
- https://beam.ai/agentic-insights/semantic-vs-hybrid-search-for-ai-agents
- https://indexical.dev/knowledge/hybrid_retrieval_vs_vector_search_which_one_should_your_rag_or_enterprise_search_system_actually_use.php
- https://buzzgrewal.medium.com/ai-agents-dont-need-vector-search-anymore-inside-the-agentic-search-stack-replacing-rag-in-2026-58efcabe4f6f

## 4. 임베딩 모델 (구글 최신)
- Gemini Embedding 2 — 2026-03 프리뷰, 2026-04 정식. API 전용, 멀티모달, 출력 128~3072차원.
  - https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-embedding-2/
  - https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/embedding-2
  - https://developers.googleblog.com/en/building-with-gemini-embedding-2/
- EmbeddingGemma 2 — 2026-10, 공개 가중치(Apache 2.0), 약 7.4억 파라미터, 768차원, 텍스트·코드·이미지·영상·음성. **우리가 채택.**
  - https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2/
  - https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2-technical-report/

## 5. 공통 구조

```
에이전트
  └─ 라우터: 쉬운 질의 → 바로 검색 / 어려운 질의 → 계획(쪼개기·반복)
        └─ 검색 도구
              ├─ 정확 조회: id, 경로, grep
              ├─ 하이브리드: BM25 + 벡터 (+ 그래프) → RRF 병합 → 재순위
              └─ 결과: 짧은 조각 + 출처 (본문 통째로 주지 않음)
```

## 6. 우리 결정
1. 정확 조회(기법 id, 배치, 수리 메뉴)를 첫 경로로 유지.
2. `tfa onto search`: EmbeddingGemma 2(로컬, 우리 Rust/CUDA 추론) + BM25, RRF 병합. 결과는 짧은 조각 + 출처.
3. 맥락 붙이기: 근거 조각마다 "기법 <id> 의 근거, <repo>@<commit>, <path>" 한 줄을 붙여 색인(메타데이터가 있으므로 LLM 불필요).
4. 질의 쪼개기·반복은 에이전트(Claude)가 도구를 여러 번 부르는 것으로 충분. 별도 계획 모델은 두지 않음.
5. 정확 조회만 / BM25 만 / 벡터만 / 하이브리드를 라벨 질의 약 20개로 비교하고, 효과 없는 부분은 뺀다.
6. (측정 후) 라벨 질의 22개(`evals/onto_search/queries.yaml`)에서 BM25 단독과 BM25+벡터 RRF 하이브리드가 모두 벡터 단독보다 낮게 나와 BM25 를 뺐다. 지금 검색은 정확 조회 → 벡터(EmbeddingGemma 2)이고, 모델·색인이 없으면 정확 조회만 하고 `tfa onto index` 를 안내한다(어휘 검색 대체 경로 없음). 위 문헌 정리는 그대로 둔다. 2번의 "+ BM25, RRF 병합"은 이 측정으로 폐기.
