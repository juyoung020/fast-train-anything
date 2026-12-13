#!/usr/bin/env bash
ROOT="${CLAUDE_PLUGIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TFA=""
for c in "$ROOT/dist/tfa.exe" "$ROOT/dist/tfa"; do [ -f "$c" ] && TFA="$c" && break; done
if [ -n "$TFA" ]; then
  [ -d "$PWD/.tfa" ] && "$TFA" --root "$ROOT" --project "$PWD" bootstrap >/dev/null 2>&1
  exit 0
fi
if bash "$ROOT/scripts/install.sh" --release-only >/dev/null 2>&1; then
  echo "fast-train-anything: installed prebuilt binaries into $ROOT/dist. Restart the session (or /mcp reconnect) to load the tfa MCP tools."
else
  echo "fast-train-anything: binaries not installed (no prebuilt release reachable). Before using the tfa tools, run: bash \"$ROOT/scripts/install.sh\" (cargo build, several minutes), then tfa doctor, then reconnect the tfa MCP server with /mcp."
fi
exit 0
