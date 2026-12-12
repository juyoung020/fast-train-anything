#!/usr/bin/env bash
# Install fast-train-anything binaries into <plugin>/dist:
#   tfa (harness + MCP server), fta-prof (profiler), injection libraries (fta_gpu_trace,
#   fta_gpu_metrics_inject, fta_sanitizer). fta-embed is linked into tfa.
# 1) prebuilt release asset v<version> from the private GitHub repo (needs `gh auth login`)
# 2) otherwise build from source with cargo (CUDA toolkit optional; without it GPU kernels build CPU-only)
# Usage: install.sh [--release-only | --build-only] [--force]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
REPO="juyoung020/fast-train-anything"
VERSION="$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$ROOT/.claude-plugin/plugin.json" | head -1)"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*|Windows_NT) PLAT=windows-x86_64; EXE=.exe; LIBP=; LIBS=.dll ;;
  Linux) PLAT=linux-$(uname -m); EXE=; LIBP=lib; LIBS=.so ;;
  *) echo "unsupported OS $(uname -s)" >&2; exit 1 ;; esac
ASSET="fast-train-anything-$PLAT.tar.gz"
MODE=any; FORCE=0
for a in "$@"; do case "$a" in --release-only) MODE=release ;; --build-only) MODE=build ;; --force) FORCE=1 ;; *) echo "unknown arg $a" >&2; exit 2 ;; esac; done

if [ "$FORCE" = 0 ] && [ -f "$DIST/tfa$EXE" ] && [ -f "$DIST/fta-prof$EXE" ] && [ "$(cat "$DIST/VERSION" 2>/dev/null)" = "$VERSION" ]; then
  echo "fast-train-anything $VERSION already installed in $DIST"; exit 0
fi
mkdir -p "$DIST"

try_release() {
  command -v gh >/dev/null 2>&1 || { echo "gh not found: skipping prebuilt release" >&2; return 1; }
  local tmp; tmp="$(mktemp -d)"
  if gh release download "v$VERSION" -R "$REPO" -p "$ASSET" -D "$tmp" --clobber >/dev/null 2>&1; then
    tar -xzf "$tmp/$ASSET" -C "$DIST" && rm -rf "$tmp" && echo "$VERSION" > "$DIST/VERSION" && echo "installed prebuilt v$VERSION ($PLAT) into $DIST" && return 0
  fi
  rm -rf "$tmp"; echo "no release asset $ASSET for v$VERSION (or no access to $REPO)" >&2; return 1
}

build() {
  command -v cargo >/dev/null 2>&1 || { echo "cargo not found: install Rust from https://rustup.rs" >&2; return 1; }
  # build cache outside the versioned plugin dir when Claude Code gives us one
  export CARGO_TARGET_DIR="${CLAUDE_PLUGIN_DATA:-$ROOT}/target"
  echo "building from source (target dir $CARGO_TARGET_DIR) ..."
  cargo build --release --manifest-path "$ROOT/harness/Cargo.toml"
  cargo build --release --manifest-path "$ROOT/tools/Cargo.toml" -p fta-prof -p fta-gpu-trace -p fta-gpu-metrics-inject -p fta-sanitizer
  local r="$CARGO_TARGET_DIR/release"
  cp -f "$r/tfa$EXE" "$r/fta-prof$EXE" "$DIST/"
  for l in fta_gpu_trace fta_gpu_metrics_inject fta_sanitizer; do cp -f "$r/$LIBP$l$LIBS" "$DIST/" 2>/dev/null || echo "warning: $LIBP$l$LIBS not built" >&2; done
  echo "$VERSION" > "$DIST/VERSION"
  echo "built and installed into $DIST"
}

case "$MODE" in
  release) try_release ;;
  build) build ;;
  *) try_release || build ;;
esac
echo "next: \"$DIST/tfa$EXE\" doctor"
