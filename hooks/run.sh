#!/usr/bin/env bash
# Hook entry: no-op (exit 0) until the binaries are installed, so a fresh plugin never blocks tool calls.
D="${CLAUDE_PLUGIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/dist"
for f in "$D/tfa.exe" "$D/tfa"; do [ -f "$f" ] && exec "$f" hook "$@"; done
exit 0
