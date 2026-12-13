#!/usr/bin/env bash
D="${CLAUDE_PLUGIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/dist"
for f in "$D/tfa.exe" "$D/tfa"; do [ -f "$f" ] && exec "$f" hook "$@"; done
exit 0
