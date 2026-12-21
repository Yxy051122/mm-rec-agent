#!/usr/bin/env python3
"""Zero-Touch Autonomous Apple Bolt Pipeline Orchestrator for MM-Rec-Agent.

Executes the entire Qwen3-VL MoE (30B-A3B & 235B-A22B) project end-to-end on Apple Bolt
(`apple_spot`) without manual intervention, automatically:
  1. Strips local proxies for *.apple.com (`NO_PROXY=".apple.com,apple.com"`)
  2. Submits each Bolt `task` / `batch` stage with upstream artifact IDs injected
  3. Polls until terminal status (respecting Bolt retries & preemption resilience)
  4. Copies compact JSON metrics from `BOLT_ARTIFACT_DIR` via `bolt task/batch copy_artifacts`
  5. Regenerates vector charts (`assets/*.svg`) & updates `README.md` live table
  6. Commits, tags (`v0.1-baselines` .. `v1.0-release`), and pushes to GitHub after each stage.

Usage (launch once in background on MacBook after `sudo pmset -a disablesleep 1`):
  nohup /Users/xiaoyayi/dev/bolt-cli/venv-new/bin/python3 scripts/run_autopilot.py > autopilot.log 2>&1 &
  tail -f autopilot.log

Zero-GPU local validation:
  python3 scripts/run_autopilot.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = ROOT / ".autopilot_state.json"
DEFAULT_BOLT_BIN = "/Users/xiaoyayi/dev/bolt-cli/venv-new/bin/bolt"

ID_RE = re.compile(r"\b([a-z0-9]{10,16})\b")
SUCCESS_STATES = {"COMPLETED", "SUCCEEDED", "FINISHED"}
FAIL_STATES = {"FAILED", "CANCELLED", "CANCELED", "ERROR", "TIMED_OUT"}


@dataclass
class StageSpec:
    stage_id: str
    primitive: str              # "task" | "batch"
    config_rel: str
    depends_on: List[str]
    git_tag: Optional[str] = None
    commit_msg: str = ""
    artifact_subdir: str = ""


PIPELINE: List[StageSpec] = [
    StageSpec(
        stage_id="01_data_prep",
        primitive="task",
        config_rel="configs/bolt/01_data_prep_cpu.yaml",
        depends_on=[],
        artifact_subdir="data_v1",
    ),
    StageSpec(
        stage_id="02_baselines",
        primitive="task",
        config_rel="configs/bolt/02_baselines_8gpu.yaml",
        depends_on=["01_data_prep"],
        git_tag="v0.1-baselines",
        commit_msg="results(v0.1): publish BGE, SigLIP, Qwen3-VL-30B-A3B & 235B-A22B baselines",
        artifact_subdir="baselines",
    ),
    StageSpec(
        stage_id="03a_cpt_30b",
        primitive="task",
        config_rel="configs/bolt/03a_cpt_30b_8gpu.yaml",
        depends_on=["01_data_prep"],
        artifact_subdir="cpt_30b",
    ),
    StageSpec(
        stage_id="03b_cpt_235b",
        primitive="batch",
        config_rel="configs/bolt/03b_cpt_235b_batch_h200.yaml",
        depends_on=["01_data_prep"],
        git_tag="v0.2-moe-cpt",
        commit_msg="results(v0.2): publish Stage 1 Qwen3-VL MoE (30B-A3B & 235B-A22B) Domain CPT",
        artifact_subdir="cpt_235b",
    ),
    StageSpec(
        stage_id="04_retrieval_sft",
        primitive="task",
        config_rel="configs/bolt/04_stage2_retrieval_sft_8gpu.yaml",
        depends_on=["01_data_prep"],
        git_tag="v0.3-retrieval-sft",
        commit_msg="results(v0.3): publish Stage 2 cross-modal retrieval alignment & cold-start SFT",
        artifact_subdir="sft_30b",
    ),
    StageSpec(
        stage_id="05a_rl_30b",
        primitive="task",
        config_rel="configs/bolt/05a_rl_30b_ablation_8gpu.yaml",
        depends_on=["01_data_prep", "04_retrieval_sft"],
        git_tag="v0.4-30b-rl-ablation",
        commit_msg="results(v0.4): publish Stage 3 30B-A3B GRPO vs DAPO Agentic RL ablation",
    ),
    StageSpec(
        stage_id="05b_rl_235b",
        primitive="batch",
        config_rel="configs/bolt/05b_rl_235b_dapo_batch.yaml",
        depends_on=["01_data_prep", "05a_rl_30b"],
        git_tag="v0.5-235b-rl",
        commit_msg="results(v0.5): publish Stage 3 flagship 235B-A22B DAPO Agentic RL & scaling curve",
    ),
    StageSpec(
        stage_id="06_distill_pareto",
        primitive="task",
        config_rel="configs/bolt/06_distill_and_pareto_8gpu.yaml",
        depends_on=["01_data_prep", "05b_rl_235b"],
        git_tag="v1.0-release",
        commit_msg="results(v1.0): publish 235B->30B/8B distillation & NDCG-Latency Pareto closure",
        artifact_subdir="latency",
    ),
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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


def load_state() -> Dict[str, Any]:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"stages": {}}


def save_state(state: Dict[str, Any]) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_FILE)


def render_config_with_env(config_path: Path, env_inject: Dict[str, str]) -> Path:
    """Inject upstream DATA_TASK_ID / SFT_TASK_ID cleanly into single-line stage command."""
    raw = config_path.read_text(encoding="utf-8")
    kv_prefix = " ".join(f"{k}={v}" for k, v in env_inject.items() if v)
    if kv_prefix:
        raw = raw.replace('command: "bash scripts/stages/', f'command: "{kv_prefix} bash scripts/stages/', 1)
    tmp_dir = Path(tempfile.gettempdir()) / "mm_rec_agent_bolt_cfgs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rendered = tmp_dir / config_path.name
    rendered.write_text(raw, encoding="utf-8")
    return rendered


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


def submit_bolt_stage(bolt_bin: str, spec: StageSpec, env_inject: Dict[str, str]) -> str:
    cfg = render_config_with_env(ROOT / spec.config_rel, env_inject)
    if spec.primitive == "task":
        cmd = [bolt_bin, "task", "submit", "--config", str(cfg), "--ignore-git", "--tar", ".", "--max-retries", "4", "--json"]
    else:
        cmd = [bolt_bin, "batch", "submit", "--config", str(cfg), "--ignore-git", "--tar", ".", "--json"]

    log(f"Submitting {spec.stage_id} ({spec.primitive}): {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=bolt_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    if proc.returncode != 0:
        log(f"ERROR submitting {spec.stage_id} (rc={proc.returncode}):\n{combined}")
        raise RuntimeError(f"Bolt submit failed for {spec.stage_id} (rc={proc.returncode}):\n{combined}")
    log(f"Submit output for {spec.stage_id}:\n{combined}")

    # 1. Try clean JSON parse first (since we pass --json)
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

    # 2. Fallback regex parse
    m = re.search(r"(?:tasks|jobs|batch)/([a-z0-9]{10,16})", combined) or re.search(
        r"(?:Task|Job|Batch)\s+ID[:\s]+([a-z0-9]{10,16})", combined, re.I
    )
    if not m:
        candidates = [c for c in ID_RE.findall(combined) if any(ch.isdigit() for ch in c) and any(ch.isalpha() for ch in c)]
        if not candidates:
            raise RuntimeError(f"Failed to parse Bolt ID from output:\n{combined}")
        return candidates[-1]
    return m.group(1)


def poll_bolt_stage(bolt_bin: str, spec: StageSpec, job_id: str, poll_sec: int = 60) -> str:
    consecutive_cli_errors = 0
    while True:
        cmd = [bolt_bin, spec.primitive, "show", job_id, "--json"]
        proc = subprocess.run(cmd, env=bolt_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if proc.returncode != 0:
            consecutive_cli_errors += 1
            err_snip = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            log(f"[warn] Transient bolt CLI error #{consecutive_cli_errors} polling {job_id} (rc={proc.returncode}): {' | '.join(err_snip)}")
            if consecutive_cli_errors >= 30:
                raise RuntimeError(f"Bolt CLI failed 30 consecutive times polling {job_id}: {err_snip}")
            time.sleep(poll_sec)
            continue

        consecutive_cli_errors = 0
        state_str = ""
        try:
            obj = json.loads(proc.stdout)
            state_str = str(obj.get("state") or obj.get("status") or "").upper()
        except Exception:
            pass

        if state_str:
            if state_str in SUCCESS_STATES:
                log(f"Stage {spec.stage_id} ({job_id}) reached {state_str}!")
                return state_str
            if state_str in FAIL_STATES:
                log(f"Stage {spec.stage_id} ({job_id}) ended in {state_str}!")
                return state_str
        else:
            out = proc.stdout.upper()
            for st in SUCCESS_STATES:
                if re.search(rf"\b{st}\b", out):
                    log(f"Stage {spec.stage_id} ({job_id}) reached {st}!")
                    return st
            for st in FAIL_STATES:
                if re.search(rf"\b{st}\b", out):
                    log(f"Stage {spec.stage_id} ({job_id}) ended in {st}!")
                    return st

        log(f"Polling {spec.stage_id} ({job_id}) [state={state_str or 'PENDING/RUNNING'}]... next check in {poll_sec}s.")
        time.sleep(poll_sec)


def pull_stage_artifacts(bolt_bin: str, spec: StageSpec, job_id: str) -> None:
    if not spec.artifact_subdir:
        return
    dest = ROOT / "results" / spec.stage_id
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [bolt_bin, spec.primitive, "copy_artifacts", job_id, "--src", spec.artifact_subdir, "--dest", str(dest)]
    log(f"Copying compact artifacts for {spec.stage_id}: {' '.join(cmd)}")
    subprocess.run(cmd, env=bolt_env(), stdin=subprocess.DEVNULL, check=False)


def git_commit_and_push(commit_msg: str, tag: Optional[str] = None) -> None:
    if not commit_msg:
        return
    subprocess.run(["git", "add", "README.md", "assets/"], cwd=str(ROOT), check=False)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(ROOT))
    if diff.returncode != 0:
        subprocess.run(["git", "commit", "-m", commit_msg], cwd=str(ROOT), check=True)
    if tag:
        subprocess.run(["git", "tag", "-f", tag], cwd=str(ROOT), check=False)
    subprocess.run(["git", "push", "origin", "main", "--tags"], cwd=str(ROOT), check=False)
    log(f"Git synced milestone: tag={tag or 'none'}")


def run_dry_run_autopilot() -> None:
    """Verify the complete 6-stage DAG locally (0 GPUs, 0 Bolt calls, 0 git pushes)."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        data_dir = t / "data"
        res_dir = t / "results"
        assets_dir = t / "assets"

        log("[dry-run] Stage 1: Data prep + Interleaved CPT mixture")
        subprocess.run([sys.executable, str(ROOT / "data_pipeline/fetch_and_pack_images.py"), "--mode", "dry_run", "--output_dir", str(data_dir)], check=True)
        subprocess.run([sys.executable, str(ROOT / "data_pipeline/build_cpt_interleaved.py"), "--domain_jsonl", str(data_dir / "cpt_interleaved_domain.jsonl"), "--output_dir", str(data_dir / "cpt_mix_60"), "--domain_ratio", "0.60"], check=True)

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

        assert (assets_dir / "rl_dapo_vs_grpo_dynamics.svg").exists()
        assert (assets_dir / "pareto_ndcg_vs_latency.svg").exists()
        log("=== FULL 6-STAGE AUTOPILOT DRY-RUN PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-touch autonomous Apple Bolt pipeline runner.")
    parser.add_argument("--dry-run", action="store_true", help="Verify all 6 stages locally without submitting to Bolt.")
    parser.add_argument("--poll_sec", type=int, default=60, help="Polling interval in seconds.")
    parser.add_argument("--skip_git_push", action="store_true", help="Run Bolt stages without auto git push.")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run_autopilot()
        return

    harden_daemon_stdio()
    bolt_bin = resolve_bolt_bin()
    state = load_state()
    log(f"Autopilot started using bolt={bolt_bin} | repo={ROOT}")

    for spec in PIPELINE:
        st_rec = state["stages"].get(spec.stage_id, {})
        if st_rec.get("status") in SUCCESS_STATES:
            log(f"Skipping already completed stage: {spec.stage_id} ({st_rec.get('job_id')})")
            continue

        # Ensure upstream dependencies succeeded
        env_inject: Dict[str, str] = {}
        for dep in spec.depends_on:
            dep_rec = state["stages"].get(dep, {})
            if dep_rec.get("status") not in SUCCESS_STATES:
                raise RuntimeError(f"Dependency {dep} not completed before {spec.stage_id}; stopping autopilot.")
            if dep == "01_data_prep":
                env_inject["DATA_TASK_ID"] = dep_rec["job_id"]
            elif dep == "04_retrieval_sft":
                env_inject["SFT_TASK_ID"] = dep_rec["job_id"]

        job_id = st_rec.get("job_id")
        if not job_id or st_rec.get("status") in FAIL_STATES:
            job_id = submit_bolt_stage(bolt_bin, spec, env_inject)
            state["stages"][spec.stage_id] = {"job_id": job_id, "status": "RUNNING"}
            save_state(state)

        final_status = poll_bolt_stage(bolt_bin, spec, job_id, poll_sec=args.poll_sec)
        state["stages"][spec.stage_id]["status"] = final_status
        save_state(state)

        if final_status not in SUCCESS_STATES:
            try:
                log_cmd = [bolt_bin, spec.primitive, "logs", job_id]
                lproc = subprocess.run(log_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=bolt_env(), timeout=60)
                tail_lines = ((lproc.stdout or "") + "\n" + (lproc.stderr or "")).strip().splitlines()[-100:]
                log(f"--- Last {len(tail_lines)} lines of `{spec.primitive} logs {job_id}` ---")
                for ln in tail_lines:
                    log(f"  | {ln}")
            except Exception as exc:
                log(f"[warn] Could not fetch failure logs for {job_id}: {exc}")
            raise RuntimeError(f"Stage {spec.stage_id} ({job_id}) failed with status={final_status}. Check `bolt {spec.primitive} logs {job_id}`.")

        pull_stage_artifacts(bolt_bin, spec, job_id)
        if not args.skip_git_push and spec.commit_msg:
            subprocess.run(
                [sys.executable, str(ROOT / "eval/generate_report_assets.py"), "--results_dir", str(ROOT / "results"), "--assets_dir", str(ROOT / "assets"), "--readme_path", str(ROOT / "README.md"), "--update_readme"],
                check=False,
            )
            git_commit_and_push(spec.commit_msg, tag=spec.git_tag)

    log("ALL 6 STAGES COMPLETED TO v1.0-release!")


if __name__ == "__main__":
    main()
