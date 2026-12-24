"""Truly Unattended Stateless Idempotent Apple Bolt Pipeline Orchestrator (`mm-rec-agent`).

Key reliability upgrades:
  1. Stateless Idempotent `--tick` Mode (designed for macOS `launchd` every 5 min or remote `klogin` cron):
     - Acquires exclusive non-blocking `fcntl.flock` so overlapping ticks never race.
     - Reconciles ground-truth Bolt state seamlessly after Mac lid close, sleep, WiFi/VPN drop, or reboot.
  2. Strict Error Classification:
     - Local CLI / network / VPN / Notary errors NEVER mark a cloud stage FAILED; they log a transient warning
       and retry on the next 5-minute tick (emitting a soft offline reminder after 12 consecutive failures).
     - Only confirmed Bolt terminal failure (`returncode == 0` + JSON terminal state with retries exhausted)
       marks a stage FAILED, dumps the last 30 lines of container logs + Bolt URL, and fires Active Alerts.
  3. Active Alerts:
     - macOS Notification Center (`osascript`) + optional `ALERT_WEBHOOK_URL` (Slack/Feishu/WeCom/Discord)
       + structured `ALERTS.md` audit log on milestones and unrecoverable failures.
  4. Dual Profiles (`--profile smoke` vs `--profile full`) with isolated state files:
     - `smoke`: 15-30 min real-data + real-GPU 30B/235B 10-step CPT + DCP resume + short RL rollout verification.
     - `full` : 5-8 day flagship full pipeline with automatic GitHub milestone commits (`v0.1` -> `v1.0-release`).
  5. Compact Artifact Sync Only:
     - Never downloads GBs of product images or model checkpoints to the laptop; downstream Bolt stages pull
       over 100 Gbps datacenter Blobby directly into `/mnt`.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BOLT_BIN = "/Users/xiaoyayi/dev/bolt-cli/venv-new/bin/bolt"
ALERTS_FILE = ROOT / "ALERTS.md"

SUCCESS_STATES = {"COMPLETED", "SUCCEEDED", "DONE", "FINISHED"}
FAIL_STATES = {"FAILED", "ERROR", "CANCELLED", "CANCELED", "KILLED", "TIMED_OUT"}
ACTIVE_STATES = {"ADDED", "QUEUED", "PENDING", "INITIALIZING", "STARTING", "RUNNING", "RETRYING", "PREEMPTED"}
ID_RE = re.compile(r"\b([a-z0-9]{10,16})\b")


@dataclass
class StageSpec:
    stage_id: str
    primitive: str  # "task" or "batch"
    config_rel: str
    depends_on: List[str]
    is_gpu: bool = True
    git_tag: Optional[str] = None
    commit_msg: Optional[str] = None
    compact_artifacts: Tuple[str, ...] = ()  # Only tiny JSON/manifest paths pulled to laptop!


PIPELINE: List[StageSpec] = [
    StageSpec(
        stage_id="01_data_prep",
        primitive="task",
        config_rel="configs/bolt/01_data_prep_cpu.yaml",
        depends_on=[],
        is_gpu=False,
        compact_artifacts=("data_v1/dataset_validation_report.json", "data_v1/cpt_mix_60/cpt_manifest.json"),
    ),
    StageSpec(
        stage_id="02_baselines",
        primitive="task",
        config_rel="configs/bolt/02_baselines_8gpu.yaml",
        depends_on=["01_data_prep"],
        git_tag="v0.1-baselines",
        commit_msg="results(v0.1): publish zero-shot Qwen3-VL-30B-A3B & 235B-A22B baselines",
        compact_artifacts=("baselines",),
    ),
    StageSpec(
        stage_id="03a_cpt_30b",
        primitive="task",
        config_rel="configs/bolt/03a_cpt_30b_8gpu.yaml",
        depends_on=["01_data_prep"],
        git_tag="v0.2-cpt-30b",
        commit_msg="results(v0.2): publish Stage 1 Qwen3-VL-30B-A3B FSDP2 multimodal CPT metrics",
        compact_artifacts=("cpt_30b/cpt_metrics.json",),
    ),
    StageSpec(
        stage_id="03b_cpt_235b",
        primitive="batch",
        config_rel="configs/bolt/03b_cpt_235b_batch_h200.yaml",
        depends_on=["01_data_prep"],
        git_tag="v0.25-cpt-235b",
        commit_msg="results(v0.25): publish Stage 1 Qwen3-VL-235B-A22B 64-GPU FSDP2 multimodal CPT metrics",
        compact_artifacts=("cpt_235b/cpt_metrics.json",),
    ),
    StageSpec(
        stage_id="04_retrieval_sft",
        primitive="task",
        config_rel="configs/bolt/04_stage2_retrieval_sft_8gpu.yaml",
        depends_on=["01_data_prep", "03a_cpt_30b"],
        git_tag="v0.3-sft-retrieval",
        commit_msg="results(v0.3): publish Stage 2 SigLIP retrieval alignment & cold-start SFT metrics",
        compact_artifacts=("retrieval/retrieval_train_metrics.json", "sft_30b/sft_metrics.json"),
    ),
    StageSpec(
        stage_id="05a_rl_30b",
        primitive="task",
        config_rel="configs/bolt/05a_rl_30b_ablation_8gpu.yaml",
        depends_on=["01_data_prep", "04_retrieval_sft"],
        git_tag="v0.5-rl-30b",
        commit_msg="results(v0.5): publish Stage 3 GRPO vs DAPO 30B-A3B agentic RL ablation",
        compact_artifacts=("rl_30b",),
    ),
    StageSpec(
        stage_id="05b_rl_235b",
        primitive="batch",
        config_rel="configs/bolt/05b_rl_235b_dapo_batch.yaml",
        depends_on=["01_data_prep", "03b_cpt_235b"],
        git_tag="v0.8-rl-235b",
        commit_msg="results(v0.8): publish flagship 64-GPU Qwen3-VL-235B-A22B DAPO RL results",
        compact_artifacts=("rl_235b",),
    ),
    StageSpec(
        stage_id="06_distill_pareto",
        primitive="task",
        config_rel="configs/bolt/06_distill_and_pareto_8gpu.yaml",
        depends_on=["01_data_prep", "05b_rl_235b"],
        git_tag="v1.0-release",
        commit_msg="results(v1.0): publish 235B->30B/8B distillation & NDCG-Latency Pareto closure",
        compact_artifacts=("distill_30b/distill_metrics.json", "latency"),
    ),
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def harden_daemon_stdio() -> None:
    """Keep background autopilot & child `bolt` processes immune to Terminal close (SIGHUP / EBADF on fd 0)."""
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    except Exception:
        pass
    try:
        devnull_fd = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull_fd, 0)
        if devnull_fd > 2:
            os.close(devnull_fd)
    except Exception:
        pass


def bolt_env() -> Dict[str, str]:
    env = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    env["NO_PROXY"] = ".apple.com,apple.com"
    return env


def resolve_bolt_bin() -> str:
    if Path(DEFAULT_BOLT_BIN).exists():
        return DEFAULT_BOLT_BIN
    found = shutil.which("bolt")
    if found:
        return found
    raise RuntimeError("Could not find `bolt` CLI. Install via `uv tool install apple-bolt --index https://pypi.apple.com/simple`.")


def state_path_for(profile: str) -> Path:
    return ROOT / f".autopilot_state_{profile}.json"


def lock_path_for(profile: str) -> Path:
    return ROOT / f".autopilot_{profile}.lock"


def load_state(profile: str) -> Dict[str, Any]:
    sp = state_path_for(profile)
    if sp.exists():
        return json.loads(sp.read_text(encoding="utf-8"))
    return {"profile": profile, "stages": {}}


def save_state(profile: str, state: Dict[str, Any]) -> None:
    sp = state_path_for(profile)
    tmp = sp.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, sp)


def bolt_url_for(primitive: str, job_id: str) -> str:
    kind = "tasks" if primitive == "task" else "batch"
    return f"https://bolt.apple.com/{kind}/{job_id}/"


def send_alert(title: str, body: str, level: str = "INFO", log_tail: Optional[List[str]] = None) -> None:
    """Active alerting: macOS Notification Center + optional Webhook + ALERTS.md audit trail."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    entry_lines = [f"## [{ts}] [{level}] {title}", "", body]
    if log_tail:
        entry_lines.extend(["", "```text", *log_tail[-80:], "```"])
    entry_lines.append("")
    try:
        with ALERTS_FILE.open("a", encoding="utf-8") as f:
            f.write("\n".join(entry_lines) + "\n")
    except Exception:
        pass

    # 1. macOS Notification Center (best-effort, non-blocking)
    if sys.platform == "darwin":
        try:
            safe_title = title.replace('"', "'")[:120]
            safe_body = body.replace('"', "'").replace("\n", " ")[:220]
            subprocess.run(
                ["osascript", "-e", f'display notification "{safe_body}" with title "{safe_title}"'],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5,
                check=False,
            )
        except Exception:
            pass

    # 2. Optional Webhook (Slack / Feishu / WeCom / Discord)
    webhook = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
    if webhook:
        try:
            full_text = f"[{level}] {title}\n{body}"
            if log_tail:
                full_text += "\n```\n" + "\n".join(log_tail[-30:]) + "\n```"
            payload = json.dumps({"text": full_text, "msg_type": "text", "content": {"text": full_text}}).encode("utf-8")
            req = urllib.request.Request(webhook, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=10):
                pass
        except Exception as exc:
            log(f"[warn] Alert webhook delivery failed: {exc}")


def _is_valid_hf_token(tok: str) -> bool:
    tok = tok.strip()
    if not tok or not tok.isascii():
        return False
    return bool(re.fullmatch(r"hf_[A-Za-z0-9]{16,}", tok))


def _resolve_hf_token() -> Optional[str]:
    for cand in (os.environ.get("HF_TOKEN"), os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        if cand:
            if _is_valid_hf_token(cand):
                return cand.strip()
            log("[warn] Ignoring invalid/placeholder HF_TOKEN in environment (must match ^hf_[A-Za-z0-9]{16,}$).")
    cache_tok = Path.home() / ".cache/huggingface/token"
    if cache_tok.exists():
        val = cache_tok.read_text(encoding="utf-8").strip()
        if _is_valid_hf_token(val):
            return val
    return None


def render_config_with_env(
    spec: StageSpec,
    profile: str,
    env_inject: Dict[str, str],
) -> Path:
    """Inject profile, upstream task IDs, optional BOLT_GPU_IMAGE & HF_TOKEN cleanly into temp Bolt YAML."""
    config_path = ROOT / spec.config_rel
    raw = config_path.read_text(encoding="utf-8")

    # 1. Profile suffix in Bolt job name + shorter smoke timeout
    # Multi-node 64-GPU Spot `bolt batch` needs a longer provisioning window (12h) than single-node `bolt task` (3h).
    if profile == "smoke":
        smoke_timeout = '"12h"' if spec.primitive == "batch" else '"3h"'
        raw = re.sub(r'^(name:\s*)"?([^"\n]+?)"?$', r'\1"\2-smoke"', raw, count=1, flags=re.M)
        raw = re.sub(r'^(\s*timeout:\s*)"?(?:5d|48h|36h|24h|12h)"?', rf'\1{smoke_timeout}', raw, flags=re.M)

    # 2. Optional custom/official prebuilt GPU Docker image override via env var BOLT_GPU_IMAGE
    gpu_image_override = os.environ.get("BOLT_GPU_IMAGE", "").strip()
    if spec.is_gpu and gpu_image_override:
        raw = re.sub(r'^(\s*docker_image:\s*).*$', rf'\1{gpu_image_override}', raw, flags=re.M)

    # 3. Inject command-level env vars (PIPELINE_PROFILE + upstream task IDs + optional ENV_WHEELHOUSE_TASK_ID)
    full_env = {"PIPELINE_PROFILE": profile, **env_inject}
    if os.environ.get("ENV_WHEELHOUSE_TASK_ID"):
        full_env["ENV_WHEELHOUSE_TASK_ID"] = os.environ["ENV_WHEELHOUSE_TASK_ID"].strip()
    kv_prefix = " ".join(f"{k}={v}" for k, v in full_env.items() if v)
    if kv_prefix:
        raw, n_sub = re.subn(
            r'^(\s*command:\s*)"?(bash scripts/stages/[^"\n]+?)"?$',
            rf'\1"{kv_prefix} \2"',
            raw,
            count=1,
            flags=re.M,
        )
        if n_sub != 1:
            raise RuntimeError(f"Failed to inject env prefix into command in {spec.config_rel}")

    # 4. Persistent container environment_variables (/mnt NVMe HF cache + Xet + single-node NCCL shim guard + optional HF_TOKEN)
    env_block_items = [
        ("HF_HOME", "/mnt/hf-cache"),
        ("HUGGINGFACE_HUB_CACHE", "/mnt/hf-cache/hub"),
        ("HF_XET_HIGH_PERFORMANCE", "1"),
    ]
    if spec.primitive == "task" and spec.is_gpu:
        # Single-node 8-GPU tasks communicate over intra-node NVLink/SHM; bypass GCP's external
        # config_checker_shim (`guest_config_checker.cc -> 3`) which requires multi-node RDMA config files.
        env_block_items.append(("NCCL_NET_PLUGIN", "none"))
        env_block_items.append(("NCCL_TUNER_PLUGIN", "none"))
        env_block_items.append(("NCCL_PROFILER_PLUGIN", "none"))
        env_block_items.append(("NCCL_ENV_PLUGIN", "none"))
        env_block_items.append(("NCCL_IB_DISABLE", "1"))
    hf_token = _resolve_hf_token()
    if hf_token:
        env_block_items.append(("HF_TOKEN", hf_token))

    if "environment_variables:" not in raw:
        if spec.primitive == "task":
            lines = ["", "environment_variables:"] + [f'  {k}: "{v}"' for k, v in env_block_items]
            raw += "\n".join(lines) + "\n"
        else:
            lines = ["    environment_variables:"] + [f'      {k}: "{v}"' for k, v in env_block_items]
            raw = raw.replace("    ports:\n", "\n".join(lines) + "\n    ports:\n", 1)

    hf_secret_ns = os.environ.get("BOLT_SECRETS_NAMESPACE", "").strip()
    if hf_secret_ns and "secrets:" not in raw:
        raw += f"\nsecrets:\n  namespace: {hf_secret_ns}\n"

    tmp_dir = Path(tempfile.gettempdir()) / f"mm_rec_agent_bolt_cfgs_{profile}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rendered = tmp_dir / config_path.name
    rendered.write_text(raw, encoding="utf-8")
    try:
        os.chmod(rendered, 0o600)
    except Exception:
        pass
    return rendered


def submit_bolt_stage(bolt_bin: str, spec: StageSpec, profile: str, env_inject: Dict[str, str]) -> Optional[str]:
    """Submit a Bolt task/batch. Returns job_id on success, or None on transient local CLI/network failure."""
    cfg = render_config_with_env(spec, profile, env_inject)
    if spec.primitive == "task":
        cmd = [bolt_bin, "task", "submit", "--config", str(cfg), "--ignore-git", "--tar", ".", "--max-retries", "4", "--json"]
    else:
        cmd = [bolt_bin, "batch", "submit", "--config", str(cfg), "--ignore-git", "--tar", ".", "--json"]

    log(f"Submitting {spec.stage_id} ({spec.primitive}, profile={profile}): {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=bolt_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    except Exception as exc:
        log(f"[warn] Transient local error submitting {spec.stage_id}: {exc}")
        return None

    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    if proc.returncode != 0:
        tok = _resolve_hf_token()
        if tok:
            combined = combined.replace(tok, "***HF_TOKEN***")
        log(f"[warn] Bolt submit failed (rc={proc.returncode}) for {spec.stage_id} — will retry next tick:\n{combined[-1000:]}")
        return None

    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if obj.get("id"):
                    return str(obj["id"])
            except json.JSONDecodeError:
                pass
    try:
        obj = json.loads(proc.stdout)
        if isinstance(obj, dict) and obj.get("id"):
            return str(obj["id"])
    except Exception:
        pass

    m = re.search(r"(?:tasks|jobs|batch)/([a-z0-9]{10,16})", combined) or re.search(
        r"(?:Task|Job|Batch)\s+ID[:\s]+([a-z0-9]{10,16})", combined, re.I
    )
    if m:
        return m.group(1)
    candidates = [c for c in ID_RE.findall(combined) if any(ch.isdigit() for ch in c) and any(ch.isalpha() for ch in c)]
    return candidates[-1] if candidates else None


def query_bolt_state(bolt_bin: str, spec: StageSpec, job_id: str) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """Query ground-truth Bolt state via `--json`.

    Returns:
      (state_upper_or_None, parsed_json_dict, transient_error_msg_or_None)
    Never conflates local CLI/network errors with Bolt task failure!
    """
    cmd = [bolt_bin, spec.primitive, "show", job_id, "--json"]
    try:
        proc = subprocess.run(cmd, env=bolt_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    except Exception as exc:
        return None, {}, f"subprocess exception: {exc}"

    if proc.returncode != 0:
        err_snip = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
        return None, {}, f"bolt CLI rc={proc.returncode}: {err_snip}"

    try:
        obj = json.loads(proc.stdout)
        if not isinstance(obj, dict):
            return None, {}, "unexpected non-dict JSON from bolt show"
        state_str = str(obj.get("state") or obj.get("status") or "").upper().strip()
        if not state_str:
            return None, obj, "empty state field in bolt show JSON"
        return state_str, obj, None
    except Exception as exc:
        return None, {}, f"JSON parse error from bolt show: {exc}"


def _extract_smart_log_tail(lines: List[str], n_lines: int = 80) -> List[str]:
    """Keep both the root-cause lines right before torchrun/vLLM shutdown banners AND the final tail.

    Filters noisy repetitive `NCCL INFO misc/socket.cc` teardown spam so the real worker exception
    isn't pushed out of the pre-shutdown window.
    """
    filtered = [
        ln for ln in lines
        if "NCCL INFO misc/socket.cc:" not in ln
        and "A new release of apple-bolt is available" not in ln
        and "To update, run: pip install apple-bolt" not in ln
        and "To skip this check: bolt --skip-version-check" not in ln
    ]
    if not filtered:
        filtered = lines
    if len(filtered) <= n_lines:
        return filtered
    markers = (
        "waiting for worker exit",
        "all workers exited gracefully",
        "closing signal SIGTERM",
        "ChildFailedError",
        "EngineCore failed to start",
    )
    hit_idx = None
    for idx in range(len(filtered) - 1, -1, -1):
        if any(m in filtered[idx] for m in markers):
            hit_idx = idx
            break
    if hit_idx is not None and hit_idx < len(filtered) - 25:
        pre_start = max(0, hit_idx - 45)
        pre_slice = filtered[pre_start : min(len(filtered), hit_idx + 8)]
        post_slice = filtered[-27:]
        return pre_slice + ["--- [tail] ---"] + post_slice
    return filtered[-n_lines:]


def fetch_bolt_log_tail(bolt_bin: str, spec: StageSpec, job_id: str, n_lines: int = 80) -> List[str]:
    try:
        if spec.primitive == "batch":
            out_lines: List[str] = []
            tl = subprocess.run(
                [bolt_bin, "batch", "timeline", job_id],
                env=bolt_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            tl_lines = [ln for ln in (tl.stdout or "").splitlines() if ln.strip() and "apple-bolt is available" not in ln and "To update," not in ln and "To skip" not in ln]
            if tl_lines:
                out_lines.append("=== bolt batch timeline ===")
                out_lines.extend(tl_lines[:20])

            lst = subprocess.run(
                [bolt_bin, "batch", "logs", job_id, "--list"],
                env=bolt_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            log_paths = [
                ln.strip().lstrip("- ").strip()
                for ln in (lst.stdout or "").splitlines()
                if ln.strip().startswith("- ")
            ]
            chosen = next((p for p in log_paths if "worker" in p and "console" in p), None)
            if not chosen:
                chosen = next((p for p in log_paths if "worker" in p), None)
            if not chosen:
                chosen = next((p for p in log_paths if p.endswith("console")), None)
            if not chosen and log_paths:
                chosen = log_paths[0]
            if chosen:
                lp = subprocess.run(
                    [bolt_bin, "batch", "logs", job_id, "--path", chosen, "--no-follow", "--tail", str(n_lines)],
                    env=bolt_env(),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                body = ((lp.stdout or "") + "\n" + (lp.stderr or "")).strip().splitlines()
                out_lines.append(f"=== bolt batch logs --path {chosen} ===")
                out_lines.extend(_extract_smart_log_tail(body, n_lines=max(40, n_lines - len(out_lines))))
            return out_lines[-max(n_lines, 90):] if out_lines else ["(no batch logs returned)"]

        cmd = [bolt_bin, spec.primitive, "logs", job_id]
        proc = subprocess.run(cmd, env=bolt_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=45)
        lines = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()
        return _extract_smart_log_tail(lines, n_lines=n_lines) if lines else ["(no container logs returned)"]
    except Exception as exc:
        return [f"(could not fetch logs: {exc})"]


def pull_compact_artifacts(bolt_bin: str, spec: StageSpec, job_id: str, profile: str) -> None:
    """Pull ONLY compact JSON/manifest results to laptop (never GBs of images or checkpoints)."""
    if not spec.compact_artifacts:
        return
    base_dest = ROOT / ("results_smoke" if profile == "smoke" else "results") / spec.stage_id
    base_dest.mkdir(parents=True, exist_ok=True)
    for src in spec.compact_artifacts:
        dest = base_dest / Path(src).name if "." in Path(src).name else base_dest
        cmd = [bolt_bin, spec.primitive, "copy_artifacts", job_id, "--src", src, "--dest", str(dest)]
        log(f"Pulling compact artifact {src} for {spec.stage_id} -> {dest}")
        subprocess.run(cmd, env=bolt_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=180)


def git_commit_and_push(commit_msg: str, tag: Optional[str] = None) -> None:
    if not commit_msg:
        return
    subprocess.run(["git", "add", "README.md", "assets/"], cwd=str(ROOT), stdin=subprocess.DEVNULL, check=False)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(ROOT), stdin=subprocess.DEVNULL)
    if diff.returncode != 0:
        subprocess.run(["git", "commit", "-m", commit_msg], cwd=str(ROOT), stdin=subprocess.DEVNULL, check=False)
    if tag:
        subprocess.run(["git", "tag", "-f", tag], cwd=str(ROOT), stdin=subprocess.DEVNULL, check=False)
    subprocess.run(["git", "push", "origin", "main", "--tags"], cwd=str(ROOT), stdin=subprocess.DEVNULL, check=False)
    log(f"Git synced milestone: tag={tag or 'none'}")


def _build_env_inject(spec: StageSpec, state: Dict[str, Any]) -> Dict[str, str]:
    env_inject: Dict[str, str] = {}
    stages = state.get("stages", {})
    dep_env_map = {
        "01_data_prep": "DATA_TASK_ID",
        "03a_cpt_30b": "CPT_30B_TASK_ID",
        "03b_cpt_235b": "CPT_235B_TASK_ID",
        "04_retrieval_sft": "SFT_TASK_ID",
        "05b_rl_235b": "RL_235B_TASK_ID",
    }
    for dep in spec.depends_on:
        dep_id = stages.get(dep, {}).get("job_id")
        if dep_id and dep in dep_env_map:
            env_inject[dep_env_map[dep]] = dep_id
    return env_inject


def run_tick(bolt_bin: str, profile: str, skip_git_push: bool = False) -> int:
    """Execute one stateless idempotent orchestration step across the entire DAG.

    Returns exit code: 0 (healthy / advancing / waiting / done), 2 (real unrecoverable Bolt stage failure).
    """
    state = load_state(profile)
    stages = state.setdefault("stages", {})
    ts_now = time.strftime("%Y-%m-%d %H:%M:%S")
    state["last_tick_at"] = ts_now

    # Pass 1: Reconcile any currently RUNNING/active stages against Bolt ground truth
    any_failed = False
    for spec in PIPELINE:
        rec = stages.get(spec.stage_id)
        if not rec or not rec.get("job_id"):
            continue
        cur_status = rec.get("status", "")
        if cur_status in SUCCESS_STATES:
            continue
        if cur_status in FAIL_STATES:
            any_failed = True
            log(f"Stage {spec.stage_id} ({rec['job_id']}) remains in {cur_status}; run `--retry-stage {spec.stage_id}` after fixing.")
            continue

        job_id = rec["job_id"]
        bolt_state, raw_obj, transient_err = query_bolt_state(bolt_bin, spec, job_id)
        rec["last_checked_at"] = ts_now

        if transient_err is not None or bolt_state is None:
            rec["transient_errors"] = int(rec.get("transient_errors", 0)) + 1
            log(f"[warn] Transient local error polling {spec.stage_id} ({job_id}) [count={rec['transient_errors']}]: {transient_err}")
            if rec["transient_errors"] in (12, 36, 72):
                send_alert(
                    f"mm-rec-agent ({profile}): Mac offline / Bolt CLI unreachable",
                    f"Failed to poll {spec.stage_id} ({job_id}) {rec['transient_errors']} consecutive ticks.\nLast error: {transient_err}",
                    level="WARN",
                )
            save_state(profile, state)
            continue

        rec["transient_errors"] = 0
        rec["bolt_state"] = bolt_state
        url = bolt_url_for(spec.primitive, job_id)

        if bolt_state in SUCCESS_STATES:
            log(f"Stage {spec.stage_id} ({job_id}) COMPLETED on Bolt! ({url})")
            rec["status"] = "COMPLETED"
            rec["completed_at"] = ts_now
            save_state(profile, state)

            pull_compact_artifacts(bolt_bin, spec, job_id, profile)
            if profile == "full" and not skip_git_push and spec.commit_msg:
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "eval/generate_report_assets.py"),
                        "--results_dir",
                        str(ROOT / "results"),
                        "--assets_dir",
                        str(ROOT / "assets"),
                        "--readme_path",
                        str(ROOT / "README.md"),
                        "--update_readme",
                    ],
                    stdin=subprocess.DEVNULL,
                    check=False,
                )
                git_commit_and_push(spec.commit_msg, tag=spec.git_tag)

            send_alert(
                f"Milestone Completed [{profile}]: {spec.stage_id}",
                f"Stage `{spec.stage_id}` succeeded on Bolt.\nJob ID: `{job_id}`\nURL: {url}\nTag: {spec.git_tag or 'none'}",
                level="MILESTONE",
            )

        elif bolt_state in FAIL_STATES:
            cur_retry = int(raw_obj.get("current_retry") or 0)
            max_retries = int(raw_obj.get("max_retries") or 0)
            if max_retries > 0 and cur_retry < max_retries and bolt_state == "PREEMPTED":
                log(f"Stage {spec.stage_id} ({job_id}) preempted ({cur_retry}/{max_retries}); waiting for Bolt auto-retry.")
                save_state(profile, state)
                continue

            tail = fetch_bolt_log_tail(bolt_bin, spec, job_id, n_lines=80)
            rec["status"] = bolt_state
            rec["failed_at"] = ts_now
            rec["bolt_url"] = url
            rec["error_tail"] = tail
            save_state(profile, state)
            any_failed = True

            log(f"Stage {spec.stage_id} ({job_id}) FAILED on Bolt (state={bolt_state}, retries={cur_retry}/{max_retries}): {url}")
            for ln in tail:
                log(f"  | {ln}")
            send_alert(
                f"Stage FAILED [{profile}]: {spec.stage_id} ({bolt_state})",
                f"Stage `{spec.stage_id}` ended in `{bolt_state}` (retries {cur_retry}/{max_retries}).\nJob ID: `{job_id}`\nURL: {url}",
                level="ERROR",
                log_tail=tail,
            )
        else:
            rec["status"] = "RUNNING"
            log(f"Stage {spec.stage_id} ({job_id}) active [bolt_state={bolt_state}] ({url})")
            save_state(profile, state)

    if any_failed:
        save_state(profile, state)
        return 2

    # Pass 2: Submit any eligible stage whose dependencies are all COMPLETED (allows parallel 02/03a/03b!)
    all_done = True
    for spec in PIPELINE:
        rec = stages.get(spec.stage_id, {})
        st = rec.get("status", "")
        if st in SUCCESS_STATES:
            continue
        all_done = False
        if st == "RUNNING" and rec.get("job_id"):
            continue
        deps_ok = all(stages.get(d, {}).get("status") in SUCCESS_STATES for d in spec.depends_on)
        if not deps_ok:
            continue

        env_inject = _build_env_inject(spec, state)
        job_id = submit_bolt_stage(bolt_bin, spec, profile, env_inject)
        if job_id:
            url = bolt_url_for(spec.primitive, job_id)
            stages[spec.stage_id] = {
                "job_id": job_id,
                "primitive": spec.primitive,
                "status": "RUNNING",
                "bolt_state": "SUBMITTED",
                "bolt_url": url,
                "submitted_at": ts_now,
                "transient_errors": 0,
            }
            save_state(profile, state)
            log(f"Submitted {spec.stage_id} -> {job_id} ({url})")
        else:
            log(f"[warn] Submission deferred for {spec.stage_id}; will retry automatically on next tick.")

    if all_done and not state.get("all_completed_notified"):
        state["all_completed_notified"] = True
        save_state(profile, state)
        msg = f"ALL {len(PIPELINE)} STAGES COMPLETED for profile=`{profile}`!"
        log(msg)
        send_alert(f"Pipeline COMPLETE [{profile}]", msg, level="MILESTONE")

    save_state(profile, state)
    return 0


def print_status(profile: str) -> None:
    state = load_state(profile)
    stages = state.get("stages", {})
    print(f"=== mm-rec-agent Autopilot Status (profile={profile}, last_tick={state.get('last_tick_at', 'never')}) ===")
    for spec in PIPELINE:
        rec = stages.get(spec.stage_id, {})
        st = rec.get("status", "PENDING")
        jid = rec.get("job_id", "-")
        bst = rec.get("bolt_state", "-")
        url = rec.get("bolt_url", "-")
        print(f"  {spec.stage_id:20s} | {st:10s} | bolt={bst:10s} | id={jid:16s} | {url}")


def run_dry_run_autopilot() -> None:
    """Verify all 6 pipeline stages + stateless `--tick` error classification locally (0 GPUs, 0 Bolt calls)."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        data_dir = t / "data"
        res_dir = t / "results"
        assets_dir = t / "assets"

        log("[dry-run] Stage 1: Data prep + Interleaved CPT mixture + Fail-fast validator check")
        subprocess.run([sys.executable, str(ROOT / "data_pipeline/fetch_and_pack_images.py"), "--mode", "dry_run", "--output_dir", str(data_dir)], check=True)
        subprocess.run([sys.executable, str(ROOT / "data_pipeline/build_cpt_interleaved.py"), "--domain_jsonl", str(data_dir / "cpt_interleaved_domain.jsonl"), "--output_dir", str(data_dir / "cpt_mix_60"), "--domain_ratio", "0.60"], check=True)
        rej = subprocess.run([sys.executable, str(ROOT / "data_pipeline/validate_dataset.py"), "--data_dir", str(data_dir), "--min_train_queries", "10", "--min_test_queries", "5", "--min_cpt_docs", "20", "--no_require_parquet"], capture_output=True)
        assert rej.returncode != 0, "Validator MUST reject synthetic data without --allow_synthetic!"
        subprocess.run([sys.executable, str(ROOT / "data_pipeline/validate_dataset.py"), "--data_dir", str(data_dir), "--min_train_queries", "10", "--min_test_queries", "5", "--min_cpt_docs", "20", "--allow_synthetic", "--no_require_parquet"], check=True)

        log("[dry-run] Stage 2: Baselines + General Retention")
        subprocess.run([sys.executable, str(ROOT / "eval/run_retrieval_baselines.py"), "--test_file", str(data_dir / "rl_test.jsonl"), "--output_dir", str(res_dir), "--models", "lexical"], check=True)
        subprocess.run([sys.executable, str(ROOT / "eval/run_vlm_baseline.py"), "--model", "Qwen/Qwen3-VL-30B-A3B-Instruct", "--test_file", str(data_dir / "rl_test.jsonl"), "--backend", "dry_run", "--output_dir", str(res_dir)], check=True)
        subprocess.run([sys.executable, str(ROOT / "eval/eval_general.py"), "--model", "Qwen/Qwen3-VL-235B-A22B-Instruct", "--stage", "cpt", "--output_dir", str(res_dir), "--dry-run"], check=True)

        log("[dry-run] Stage 3: MoE CPT (30B-A3B & 235B-A22B)")
        subprocess.run([sys.executable, str(ROOT / "training/cpt/launch_megatron_moe.py"), "--config", str(ROOT / "configs/cpt/qwen3_vl_30b_a3b_cpt.yaml"), "--save_dir", str(t / "ckpt30"), "--artifact_dir", str(res_dir / "cpt30"), "--dry-run"], check=True)
        subprocess.run([sys.executable, str(ROOT / "training/cpt/launch_megatron_moe.py"), "--config", str(ROOT / "configs/cpt/qwen3_vl_235b_a22b_cpt.yaml"), "--save_dir", str(t / "ckpt235"), "--artifact_dir", str(res_dir / "cpt235"), "--dry-run"], check=True)

        log("[dry-run] Stage 4: Retrieval Alignment + Multi-Turn Cold-Start SFT")
        subprocess.run([sys.executable, str(ROOT / "training/retrieval/train_retrieval_alignment.py"), "--train_file", str(data_dir / "rl_train.jsonl"), "--output_dir", str(res_dir / "ret"), "--dry-run"], check=True)
        subprocess.run([sys.executable, str(ROOT / "training/sft/generate_coldstart_trajectories.py"), "--train_file", str(data_dir / "rl_train.jsonl"), "--output_file", str(t / "sft.jsonl"), "--min_ndcg", "0.85"], check=True)
        subprocess.run([sys.executable, str(ROOT / "training/sft/train_coldstart_sft.py"), "--sft_file", str(t / "sft.jsonl"), "--output_dir", str(res_dir / "sft"), "--dry-run"], check=True)

        log("[dry-run] Stage 5: Agentic RL Multi-Turn Loop (GRPO vs DAPO)")
        subprocess.run([sys.executable, str(ROOT / "training/rl/multi_turn_agent_loop.py"), "--test_file", str(data_dir / "rl_test.jsonl"), "--output_dir", str(res_dir), "--algo", "grpo", "--dry-run"], check=True)
        subprocess.run([sys.executable, str(ROOT / "training/rl/multi_turn_agent_loop.py"), "--test_file", str(data_dir / "rl_test.jsonl"), "--output_dir", str(res_dir), "--algo", "dapo", "--dry-run"], check=True)

        log("[dry-run] Stage 6: 235B->Student Distillation + Latency Benchmark + SVG Report Assets")
        subprocess.run([sys.executable, str(ROOT / "training/distill/distill_teacher_to_student.py"), "--train_file", str(data_dir / "rl_train.jsonl"), "--output_dir", str(res_dir / "distill"), "--dry-run"], check=True)
        subprocess.run([sys.executable, str(ROOT / "eval/bench_latency.py"), "--output_dir", str(res_dir), "--dry-run"], check=True)
        subprocess.run([sys.executable, str(ROOT / "eval/generate_report_assets.py"), "--results_dir", str(res_dir), "--assets_dir", str(assets_dir)], check=True)

        rendered_smoke = render_config_with_env(PIPELINE[0], "smoke", {})
        rendered_txt = rendered_smoke.read_text(encoding="utf-8")
        assert "PIPELINE_PROFILE=smoke" in rendered_txt and "-smoke" in rendered_txt
        rendered_full = render_config_with_env(PIPELINE[3], "full", {"DATA_TASK_ID": "abc1234567"})
        assert "DATA_TASK_ID=abc1234567" in rendered_full.read_text(encoding="utf-8")

        assert (assets_dir / "rl_dapo_vs_grpo_dynamics.svg").exists()
        assert (assets_dir / "pareto_ndcg_vs_latency.svg").exists()
        log("=== FULL 6-STAGE AUTOPILOT DRY-RUN PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stateless idempotent Apple Bolt pipeline orchestrator.")
    parser.add_argument("--profile", choices=["smoke", "full"], default="smoke", help="Execution profile: short 15-30m `smoke` or flagship `full`.")
    parser.add_argument("--tick", action="store_true", help="Run one idempotent check+advance step and exit (for launchd/cron).")
    parser.add_argument("--watch", action="store_true", help="Continuously call `--tick` every --poll_sec seconds.")
    parser.add_argument("--status", action="store_true", help="Print current pipeline status table and exit.")
    parser.add_argument("--retry-stage", type=str, default="", help="Clear FAILED state for one stage_id so next tick resubmits it.")
    parser.add_argument("--reset-failed", action="store_true", help="Clear all FAILED stage entries so next tick resubmits them.")
    parser.add_argument("--auto-promote-full", action="store_true", help="When --profile smoke finishes 100% green, automatically promote into --profile full.")
    parser.add_argument("--dry-run", action="store_true", help="Verify all 6 stages locally without submitting to Bolt.")
    parser.add_argument("--poll_sec", type=int, default=120, help="Polling interval in --watch mode.")
    parser.add_argument("--skip_git_push", action="store_true", help="Do not auto git commit/push milestones.")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run_autopilot()
        return

    if args.status:
        print_status(args.profile)
        return

    if args.retry_stage:
        st = load_state(args.profile)
        if args.retry_stage in st.get("stages", {}):
            st["stages"].pop(args.retry_stage)
            save_state(args.profile, st)
            log(f"Cleared state for stage `{args.retry_stage}` in profile `{args.profile}`.")
        return

    if args.reset_failed:
        st = load_state(args.profile)
        removed = [k for k, v in list(st.get("stages", {}).items()) if v.get("status") in FAIL_STATES]
        for k in removed:
            st["stages"].pop(k, None)
        save_state(args.profile, st)
        log(f"Cleared failed stages {removed} in profile `{args.profile}`.")
        return

    harden_daemon_stdio()
    bolt_bin = resolve_bolt_bin()
    lp = lock_path_for(args.profile)

    with lp.open("w") as lf:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log(f"Another autopilot instance is already running for profile={args.profile}; skipping this tick.")
            return

        if args.watch and not args.tick:
            log(f"Autopilot watch started (profile={args.profile}, poll_sec={args.poll_sec}, bolt={bolt_bin})")
            while True:
                rc = run_tick(bolt_bin, profile=args.profile, skip_git_push=args.skip_git_push)
                st = load_state(args.profile)
                if rc != 0:
                    sys.exit(rc)
                if st.get("all_completed_notified"):
                    break
                time.sleep(args.poll_sec)
        else:
            auto_promote = args.auto_promote_full or os.environ.get("AUTO_PROMOTE_FULL", "").strip().lower() in {"1", "true", "yes"}
            if args.profile == "smoke" and auto_promote:
                smoke_st = load_state("smoke")
                if all(smoke_st.get("stages", {}).get(s.stage_id, {}).get("status") == "COMPLETED" for s in PIPELINE):
                    marker = ROOT / ".smoke_promoted_to_full"
                    if not marker.exists():
                        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
                        send_alert(
                            "SMOKE 100% GREEN -> Auto-Promoting to FULL Flagship Run",
                            "All 8 smoke stages passed! Automatically launching `--profile full` (5-8d unattended flagship run).",
                            level="MILESTONE",
                        )
                    log("[auto-promote] All 8 smoke stages COMPLETED; ticking profile=full automatically.")
                    rc = run_tick(bolt_bin, profile="full", skip_git_push=args.skip_git_push)
                    sys.exit(rc)

            rc = run_tick(bolt_bin, profile=args.profile, skip_git_push=args.skip_git_push)
            if rc == 0 and args.profile == "smoke" and auto_promote:
                smoke_st = load_state("smoke")
                if all(smoke_st.get("stages", {}).get(s.stage_id, {}).get("status") == "COMPLETED" for s in PIPELINE):
                    marker = ROOT / ".smoke_promoted_to_full"
                    if not marker.exists():
                        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
                        send_alert(
                            "SMOKE 100% GREEN -> Auto-Promoting to FULL Flagship Run",
                            "All 8 smoke stages passed! Automatically launching `--profile full` (5-8d unattended flagship run).",
                            level="MILESTONE",
                        )
                    log("[auto-promote] Smoke just finished 100% green; immediately kicking off profile=full!")
                    rc = run_tick(bolt_bin, profile="full", skip_git_push=args.skip_git_push)
            sys.exit(rc)


if __name__ == "__main__":
    main()
