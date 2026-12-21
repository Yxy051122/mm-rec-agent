#!/usr/bin/env bash
# Optional: Host stateless `--tick` on a persistent Linux/klogin machine (every 5 minutes)
# so even completely shutting down your MacBook never pauses Bolt stage handoffs.
set -euo pipefail

PROFILE="${1:-smoke}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${BOLT_PYTHON:-$(command -v python3)}"
LOG_PATH="${REPO_DIR}/autopilot_${PROFILE}.log"
CRON_TAG="# mm-rec-agent-autopilot"
CRON_LINE="*/5 * * * * cd ${REPO_DIR} && NO_PROXY=.apple.com,apple.com ${PYTHON_BIN} scripts/run_autopilot.py --profile ${PROFILE} --tick >> ${LOG_PATH} 2>&1 ${CRON_TAG}"

(crontab -l 2>/dev/null | grep -v "${CRON_TAG}" || true; echo "${CRON_LINE}") | crontab -
echo "[cron] Installed 5-min unattended autopilot tick (profile=${PROFILE}):"
crontab -l | grep "${CRON_TAG}"
