#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
    echo 'Usage: render-config.sh RUNTIME_DIR ASSETS_DIR ENGRAM_FILE ENGINE_LOG' >&2
    exit 2
fi
bundle=$(cd -- "$(dirname -- "$0")" && pwd)
jq --arg runtime "$1" --arg assets "$2" --arg engram "$3" --arg log "$4" '
    walk(if type == "string" then
        sub("^@runtime@"; $runtime) | sub("^@assets@"; $assets) |
        sub("^@engram@$"; $engram) | sub("^@log@$"; $log)
    else . end)
' "$bundle/config-B.json"
