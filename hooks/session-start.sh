#!/usr/bin/env bash
# SessionStart: if the binaries are missing, try the prebuilt release (fast); otherwise tell Claude how to build.
ROOT="${CLAUDE_PLUGIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ -f "$ROOT/dist/tfa.exe" ] || [ -f "$ROOT/dist/tfa" ]; then exit 0; fi
if bash "$ROOT/scripts/install.sh" --release-only >/dev/null 2>&1; then
  echo "fast-train-anything: installed prebuilt binaries into $ROOT/dist. Restart the session (or /mcp reconnect) to load the tfa MCP tools."
else
  echo "fast-train-anything: binaries not installed (no prebuilt release reachable). Before using the tfa tools, run: bash \"$ROOT/scripts/install.sh\" (cargo build, several minutes), then tfa doctor, then reconnect the tfa MCP server with /mcp."
fi
exit 0
