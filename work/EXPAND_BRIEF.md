# 확장 조사 지시서 — 업계 최상급 최적화 도구·레퍼런스

목표: training-fast-anything 플러그인의 근거 자료. "어떤 사람이 써도 로컬·레지스터 수준까지" 내려가는 최적화를 낼 수 있도록,
ML·HPC 박사급 엔지니어와 대기업(NVIDIA, Google, Meta, DeepMind, OpenAI, Microsoft, ARM, Apple 등)이 실제로 쓰는 **성숙한 도구·코드·문서**에서 기법을 뽑는다.
범위: 시뮬 포팅(CPU→GPU), 시뮬 고속화, 학습 고속화(RL·딥러닝·LLM 사전학습·파인튜닝), 추론, 커널 작성(CUDA·Triton·CUTLASS), CPU SIMD(NEON·SVE·AVX), 컴파일러, 분산, 양자화, 프로파일링.

## 할 일
1. 맡은 영역 파일(`work/expand/area_XX.md`)의 후보 목록에서 시작하되, 더 좋은 저장소가 있으면 추가하고(목표 15~25개), **질 낮은·방치된 것은 빼고 이유를 적는다**. 고른 목록을 `work/expand/area_XX.txt`에 `owner/repo` 한 줄씩 저장.
2. 저장소마다 `work/AGENT_BRIEF.md`의 규칙·출력 형식 그대로(ontology/repos/*.yaml + analyses/*.md, 검사기 E 0, API 한도 규칙 준수). 이미 `ontology/repos/`에 같은 저장소 기록이 있으면 건너뛴다.
3. 깊이: 핫패스 소스를 직접 읽는다(커널 .cu/.cuh, Triton 커널, intrinsics 코드, 스케줄러). 코드 발췌는 **레지스터·메모리 계층 수준의 요령**이 드러나는 부분(타일 크기, 파이프라인 단계, 스위즐, ldmatrix/wgmma, vld1q/vfmaq, prefetch, 언롤)을 우선.
4. 저장소가 아닌 최상급 문서(공식 성능 가이드, 유명 블로그·강의)는 `analyses/ref__<짧은이름>.md`로 요약하고, 기법은 그 영역의 가장 관련 있는 저장소 기록에 evidence path로 URL을 넣어 연결한다(예: `path: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/`). 웹 문서는 WebFetch/WebSearch 가능하면 사용, 아니면 raw GitHub의 docs 폴더.
5. 기법 id: TECHNIQUES.md 재사용, 없으면 새 id(`new: true`). 같은 기법을 다른 이름으로 만들지 않도록 먼저 `ontology/TECHNIQUES.md`와 `docs/COVERAGE.md`(있으면)를 확인.

## 끝나면 보고 (한국어)
고른 저장소 수·뺀 것과 이유, 새 기법 id 목록(한 줄 설명), "이 영역에서 레지스터·메모리 수준까지 내려가는 핵심 요령" 10개.
