# deepseek-ai/DeepJIT — kernel JIT runtime
Header-only C++20 (CUDA NVCC→CUBIN + Driver API, Ascend Bisheng).
- Cache key: length-prefixed 2-state FNV-1a (extra_signature, all of `nvcc --version`, effective flags, post_hook path and contents, source + `#include <prefix/...>` tracked tree). A non-cryptographic checksum.
- **atomic-publish-cache**: `<root>/tmp/<uuid>` build → fsync → publish by directory rename, `.committed` marker. If the rename collides, use what someone else published. SGID shared directory permission handling, `DJ_JIT_CACHE_DIR="$HOME/.dj:/shared"` private + shared lookup.
- Lazy initialization, PTX/SASS dumps.
- Pitfall: implicit inputs (NVCC_PREPEND_FLAGS, CPATH) are not in the key.
Source: https://github.com/deepseek-ai/DeepJIT/blob/c1d103f455beace5b3d79f94581acbd88877f1e7/README.md
