#!/usr/bin/env bash
# Maintainer: build this platform's binaries and attach them to GitHub release v<version>
# (private repo juyoung020/fast-train-anything; creates the release if missing). Run once per OS.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$ROOT/scripts/install.sh" --build-only --force
VERSION="$(cat "$ROOT/dist/VERSION")"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) PLAT=windows-x86_64 ;; *) PLAT=linux-$(uname -m) ;; esac
ASSET="$(mktemp -d)/fast-train-anything-$PLAT.tar.gz"
tar -czf "$ASSET" -C "$ROOT/dist" --exclude VERSION .
gh release view "v$VERSION" -R juyoung020/fast-train-anything >/dev/null 2>&1 \
  || gh release create "v$VERSION" -R juyoung020/fast-train-anything --title "v$VERSION" --notes "fast-train-anything v$VERSION binaries"
gh release upload "v$VERSION" "$ASSET" -R juyoung020/fast-train-anything --clobber
