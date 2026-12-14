#!/usr/bin/env bash
set -Eeuo pipefail

if [[ ${EUID} != 0 || $# != 4 ]]; then
    echo 'Usage: sudo bash cutover-B.sh SERVICE_USER RUNTIME_DIR ASSETS_DIR ENGRAM_FILE' >&2
    exit 2
fi
readonly SERVICE_USER=$1 RUNTIME=$2 ASSETS=$3 ENGRAM=$4
readonly BUNDLE=$(cd -- "$(dirname -- "$0")" && pwd)
readonly OLD=strata-qwen4-35b-iq4xs-512k-gpu2.service
readonly NEW=strata-qwen4-35b-iq4xs-512k-gpu01.service
readonly CANDIDATE=strata-qwen4-gpu01-candidate.service
readonly FLASH=strata-flash-512k.service
readonly GATEWAY=lan-inference-gateway.service EXPORTER=ai-metrics-exporter.service
readonly SYS=/etc/systemd/system ETC=/etc/ai-server PROFILE=qwen4-rtx3090-b
readonly DROPIN=40-qwen4-rtx3090-b.conf PREFLIGHT=/usr/local/sbin/ai-qwen-profile-preflight
readonly MARKER=$ETC/qwen-serving-profile CONFIG=$ETC/$PROFILE.json ROUTES=$ETC/$PROFILE.env
readonly AUTH_ENV=$ETC/lan-inference-gateway.env
readonly ENGINE_LOG=/var/log/ai-server/strata-qwen4-rtx3090-b.engine.log

fail() { echo "$*" >&2; exit 1; }
[[ $SERVICE_USER =~ ^[a-z_][a-z_0-9-]*$ && $(id -u "$SERVICE_USER") != 0 ]] || fail 'A non-root service account is required.'
readonly SERVICE_GROUP=$(id -gn "$SERVICE_USER")
for path in "$RUNTIME" "$ASSETS" "$ENGRAM"; do
    [[ $path =~ ^/[[:alnum:]_./-]+$ ]] || fail "Unsupported systemd path: $path"
done
[[ -x $RUNTIME/engine-0.1.79/strata && -d $RUNTIME/upstream/terminal/serve && -x $ASSETS/.venv/bin/python ]] || fail 'Strata 0.1.79 runtime or the existing Python environment is missing.'
for asset in "$ASSETS/pack/tokenizer" "$ASSETS/Qwen4-IQ4-trunk40.gguf" "$ASSETS/expert-profile-40x256.bin" "$ASSETS/qwen4-dflash2-q4-selector.pack" "$ASSETS/terminal/data/draft_vocab_en.bin" "$ENGRAM"; do
    runuser -u "$SERVICE_USER" -- test -r "$asset" || fail "Unreadable model asset: $asset"
done

exec 9>/run/ai-server-qwen-profile.lock
flock -n 9 || fail 'Another Qwen cutover is running.'
[[ $(<"$MARKER") == flash512-qwen-single ]] || fail 'Expected the legacy flash512-qwen-single profile.'
systemctl is-active --quiet "$OLD" || fail 'The legacy GPU 2 backend is not active.'
for unit in "$OLD" "$FLASH"; do
    [[ $(systemctl is-enabled "$unit") == enabled ]] || fail "Expected $unit to be enabled before cutover."
done
for file in "$SYS/$NEW" "$CONFIG" "$ROUTES" "$SYS/$GATEWAY.d/$DROPIN" "$SYS/$EXPORTER.d/$DROPIN"; do
    [[ ! -e $file && ! -L $file ]] || fail "Will not overwrite $file."
done
expected_gpus=$(nvidia-smi -i 0,1 --query-gpu=uuid --format=csv,noheader | sort)
[[ $(wc -l <<<"$expected_gpus") == 2 && $expected_gpus == GPU-* ]] || fail 'Could not identify GPUs 0 and 1.'
# Preserve PCI ordering: the tested split runs on physical GPU 0, then GPU 1.
visible_gpus=$(nvidia-smi -i 0,1 --query-gpu=uuid --format=csv,noheader | paste -sd,)
flash_running=0
if systemctl is-active --quiet "$FLASH"; then flash_running=1; fi

backup=$(mktemp -d /var/backups/ai-server-qwen4-b.XXXXXXXX)
install -m 0644 "$MARKER" "$backup/marker.previous"
install -m 0755 "$PREFLIGHT" "$backup/preflight.previous"
grep -q '^readonly PROFILE=' "$backup/preflight.previous" || fail 'Unrecognized installed profile preflight.'
sed '/^readonly PROFILE=/a\[[ ${PROFILE} != qwen4-rtx3090-b ]] || exit 0' "$backup/preflight.previous" > "$backup/preflight.new"
bash -n "$backup/preflight.new"
bash "$BUNDLE/render-config.sh" "$RUNTIME" "$ASSETS" "$ENGRAM" "$ENGINE_LOG" |
    jq --arg devices "$visible_gpus" '.env.CUDA_VISIBLE_DEVICES = $devices' > "$backup/config.json"

cat > "$backup/$NEW" <<EOF
[Unit]
Description=Strata Qwen4 configuration B, three 524K slots on physical GPUs 0 and 1
Wants=network-online.target nvidia-power-limit.service nvidia-fan-control.service
After=network-online.target nvidia-power-limit.service nvidia-fan-control.service $OLD $FLASH
Requires=nvidia-power-limit.service
RequiresMountsFor=$ENGRAM
Conflicts=$OLD $FLASH llama-muse-glimmer-30b-131k.service llamampere-qwen3.8-atx-iq4xs-m-gpu1.service llama-qwen3.8-q4-tensor-262k.service

[Service]
Type=simple
User=$SERVICE_USER
Group=$SERVICE_GROUP
WorkingDirectory=$RUNTIME/upstream/terminal
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONDONTWRITEBYTECODE=1
CPUAffinity=8-19
ExecStart=$ASSETS/.venv/bin/python -m serve.server --engine strata --config $CONFIG --host 127.0.0.1 --port 8081 --offline
LogsDirectory=ai-server
Restart=on-failure
RestartSec=10
KillMode=control-group
TimeoutStopSec=90
LimitNOFILE=1048576
MemorySwapMax=0
UMask=0077

[Install]
WantedBy=multi-user.target
EOF
systemd-analyze verify "$backup/$NEW"

verify() { PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 "$BUNDLE/verify.py" "$@"; }
user_systemctl() { runuser -u "$SERVICE_USER" -- env XDG_RUNTIME_DIR="/run/user/$(id -u "$SERVICE_USER")" systemctl --user "$@"; }

routing_changed=0
rollback() {
    local status=$1 line=$2
    # An inherited ERR in a command substitution must not roll back the
    # system from a subshell; the failing top-level assignment handles it.
    if (( BASH_SUBSHELL > 0 )); then return "$status"; fi
    trap - ERR INT TERM
    set +e
    printf 'Cutover error at line %s (status %s); restoring previous profile.\n' "$line" "$status" >&2
    systemctl disable --now "$NEW"
    if (( routing_changed )); then
        for unit in "$GATEWAY" "$EXPORTER"; do
            dropin="$SYS/$unit.d/$DROPIN"
            if [[ -f $dropin ]]; then mv "$dropin" "$backup/$unit.failed.conf"; fi
        done
        install -m 0755 "$backup/preflight.previous" "$PREFLIGHT"
        install -m 0644 "$backup/marker.previous" "$MARKER"
    fi
    for file in "$SYS/$NEW" "$CONFIG" "$ROUTES"; do
        if [[ -f $file ]]; then mv "$file" "$backup/failed-$(basename "$file")"; fi
    done
    systemctl daemon-reload
    systemctl enable "$OLD" "$FLASH"
    systemctl start "$OLD"
    if (( flash_running )); then systemctl start "$FLASH"; fi
    if (( routing_changed )); then systemctl restart "$GATEWAY" "$EXPORTER"; fi
    printf 'Cutover failed; restoration of the legacy profile was attempted. Backup: %s\n' "$backup" >&2
    exit 1
}
trap 'rollback "$?" "$LINENO"' ERR
trap 'rollback 130 "$LINENO"' INT
trap 'rollback 143 "$LINENO"' TERM

install -m 0644 "$backup/config.json" "$CONFIG"
install -m 0644 "$backup/$NEW" "$SYS/$NEW"
systemctl daemon-reload
if user_systemctl is-active --quiet "$CANDIDATE"; then
    user_systemctl stop "$CANDIDATE"
fi
systemctl stop "$OLD"
systemctl start "$NEW"
verify --wait 240
cg=$(systemctl show "$NEW" -p ControlGroup --value)
pids=$(tr '\n' ' ' < "/sys/fs/cgroup$cg/cgroup.procs")
actual_gpus=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits |
    awk -F ', *' -v pids=" $pids" 'index(pids, " " $1 " ") {print $2}' | sort -u)
[[ $actual_gpus == "$expected_gpus" ]] || { echo 'Qwen4 is not on exactly GPUs 0 and 1.' >&2; false; }
start=$(awk '/engine started:/{n=NR} END{if (n) print n; else exit 1}' "$ENGINE_LOG")
sed -n "${start},\$p" "$ENGINE_LOG" > "$backup/engine-acceptance.log"
grep -Fq '100% of the experts resident' "$backup/engine-acceptance.log"
grep -Fq '3 slot drafters ready' "$backup/engine-acceptance.log"
! grep -Fq 'KV streaming:' "$backup/engine-acceptance.log" || { echo 'Unexpected host KV streaming.' >&2; false; }

routing_changed=1
install -m 0755 "$backup/preflight.new" "$PREFLIGHT"
install -m 0644 "$BUNDLE/routes-B.env.example" "$ROUTES"
for unit in "$GATEWAY" "$EXPORTER"; do
    install -d "$SYS/$unit.d"
    printf '[Unit]\nAfter=%s\n\n[Service]\nEnvironmentFile=%s\n' "$NEW" "$ROUTES" > "$SYS/$unit.d/$DROPIN"
done
printf '%s\n' "$PROFILE" > "$MARKER"
systemctl daemon-reload
systemctl restart "$GATEWAY" "$EXPORTER"
verify --wait 0 --gateway-env "$AUTH_ENV"
systemctl disable "$OLD" "$FLASH"
systemctl enable "$NEW"
old_active=$(systemctl show "$OLD" -p ActiveState --value)
old_enabled=$(systemctl show "$OLD" -p UnitFileState --value)
flash_enabled=$(systemctl show "$FLASH" -p UnitFileState --value)
new_enabled=$(systemctl show "$NEW" -p UnitFileState --value)
[[ $old_active == inactive && $old_enabled == disabled && $flash_enabled == disabled && $new_enabled == enabled ]]
systemctl is-active --quiet "$NEW"
trap - ERR INT TERM
printf 'Configuration B is live; the GPU 2 backend and Flash-Next are disabled. Backup: %s\n' "$backup"
