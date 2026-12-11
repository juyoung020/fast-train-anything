# deepseek-ai/DeepJIT — 커널 JIT 런타임
헤더 전용 C++20(CUDA NVCC→CUBIN+Driver API, Ascend Bisheng). 
- 캐시 키: 길이 접두 2-state FNV-1a(extra_signature, `nvcc --version` 전체, 실효 플래그, post_hook 경로·내용, 소스+`#include <prefix/...>` 추적 트리). 비암호 체크섬.
- **atomic-publish-cache**: `<root>/tmp/<uuid>` 빌드 → fsync → 디렉터리 rename 게시, `.committed` 표식. rename 충돌이면 남이 게시한 것 사용. SGID 공유 디렉터리 권한 처리, `DJ_JIT_CACHE_DIR="$HOME/.dj:/shared"` 개인+공유 조회.
- 지연 초기화, PTX/SASS 덤프.
- 함정: 암묵 입력(NVCC_PREPEND_FLAGS, CPATH)은 키에 없음.
출처: https://github.com/deepseek-ai/DeepJIT/blob/c1d103f455beace5b3d79f94581acbd88877f1e7/README.md
