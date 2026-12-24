#!/usr/bin/env bash
# Install a macOS launchd agent that runs `run_autopilot.py --profile <smoke|full> --tick` every 5 minutes.
# Survives Terminal close, WiFi drops, Mac sleep/wake, and full Mac reboots!
#
# Usage:
#   bash scripts/install_launchd_autopilot.sh smoke
#   bash scripts/install_launchd_autopilot.sh full

set -euo pipefail

PROFILE="${1:-smoke}"
if [[ "${PROFILE}" != "smoke" && "${PROFILE}" != "full" ]]; then
  echo "Usage: bash scripts/install_launchd_autopilot.sh [smoke|full]" >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${BOLT_PYTHON:-/Users/xiaoyayi/dev/bolt-cli/venv-new/bin/python3}"
LABEL="com.xiaoyayi.mm-rec-agent.autopilot"
PLIST_DIR="${HOME}/Library/LaunchAgents"
PLIST_PATH="${PLIST_DIR}/${LABEL}.plist"
# Keep launchd WorkingDirectory and stdout/stderr outside ~/Documents to avoid macOS xpcproxy TCC EX_CONFIG (78) after reboot
LOG_DIR="${HOME}/Library/Logs/mm-rec-agent"
LOG_PATH="${LOG_DIR}/autopilot_${PROFILE}.log"

mkdir -p "${PLIST_DIR}" "${LOG_DIR}"

# Build optional env dict entries (preserves BOLT_GPU_IMAGE, BOLT_HF_SECRET_NAME, ALERT_WEBHOOK_URL, HF_TOKEN)
EXTRA_ENV=""
for VAR in BOLT_GPU_IMAGE BOLT_SECRETS_NAMESPACE ALERT_WEBHOOK_URL HF_TOKEN ENV_WHEELHOUSE_TASK_ID AUTO_PROMOTE_FULL; do
  VAL="${!VAR:-}"
  if [[ -n "${VAL}" ]]; then
    if [[ "${VAR}" == "HF_TOKEN" ]] && [[ ! "${VAL}" =~ ^hf_[A-Za-z0-9]{16,}$ ]]; then
      echo "[launchd] WARNING: Ignoring invalid/placeholder HF_TOKEN (must be ASCII hf_... >=19 chars)." >&2
      continue
    fi
    EXTRA_ENV+="    <key>${VAR}</key>
    <string>${VAL}</string>
"
  fi
done

cat > "${PLIST_PATH}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LABEL}</string>
  <key>WorkingDirectory</key>
  <string>${HOME}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PYTHON_BIN}</string>
    <string>${REPO_DIR}/scripts/run_autopilot.py</string>
    <string>--profile</string>
    <string>${PROFILE}</string>
    <string>--tick</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/Users/xiaoyayi/dev/bolt-cli/venv-new/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
    <key>NO_PROXY</key>
    <string>.apple.com,apple.com</string>
$(printf "%b" "${EXTRA_ENV}")  </dict>
  <key>StartInterval</key>
  <integer>300</integer>
  <key>RunAtLoad</key>
  <true/>
  <key>StandardOutPath</key>
  <string>${LOG_PATH}</string>
  <key>StandardErrorPath</key>
  <string>${LOG_PATH}</string>
</dict>
</plist>
EOF

plutil -lint "${PLIST_PATH}"
UID_NUM="$(id -u)"
launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
launchctl bootstrap "gui/${UID_NUM}" "${PLIST_PATH}"
launchctl kickstart -k "gui/${UID_NUM}/${LABEL}"

echo "[launchd] Installed & kickstarted ${LABEL} (profile=${PROFILE}, interval=300s)"
echo "[launchd] Logs  : tail -f ${LOG_PATH}"
echo "[launchd] Status: ${PYTHON_BIN} ${REPO_DIR}/scripts/run_autopilot.py --profile ${PROFILE} --status"
echo "[launchd] Stop  : bash ${REPO_DIR}/scripts/uninstall_launchd_autopilot.sh"
