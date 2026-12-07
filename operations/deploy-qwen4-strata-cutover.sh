#!/usr/bin/env bash
# Default: stage only. --activate and --rollback are explicit supervised operations.
set -Eeuo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
exec /usr/bin/python3 "${ROOT}/operations/promote_qwen4_512k.py" "$@"
