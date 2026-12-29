"""Zero-GPU end-to-end smoke test (data, packer, baselines, sandbox, reward, eval)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.build_esci_benchmark import build_episode  # noqa: E402
from data_pipeline.fetch_and_pack_images import run_dry_run_mode  # noqa: E402
from env.listwise_reward import compute_score, compute_score_detailed  # noqa: E402
from env.search_sandbox import CandidateItem, InMemorySearchSandbox  # noqa: E402
from eval.eval_rerank import evaluate_predictions  # noqa: E402


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        data_dir = tmp_dir / "packed"
        res_dir = tmp_dir / "results"

        # 1. Test multi-res JPEG packing + JSONL/Parquet export
        run_dry_run_mode(data_dir, n_train=20, n_test=10)
        test_path = data_dir / "rl_test.jsonl"
        test_rows = [json.loads(line) for line in test_path.open("r", encoding="utf-8")]
        assert len(test_rows) == 10, f"Expected 10 test rows, got {len(test_rows)}"
        from data_pipeline.path_utils import resolve_image_path
        assert resolve_image_path(test_rows[0]["images"][0], data_dir).exists(), "Packed 224px JPEG thumbnail missing"

        # Candidates arrive best-first from the source dataset; episodes must not keep that order
        labels = ["E", "E", "S", "S", "C", "C", "I", "I"]
        n_eps, in_order = 50, 0
        for qi in range(n_eps):
            cands = [{"item_id": f"q{qi}_i{j}", "title": f"item {j}", "esci_label": lbl} for j, lbl in enumerate(labels)]
            ep = build_episode(f"leak_{qi}", f"query {qi}", cands, constraints={})
            gt = ep["ground_truth"]
            rels = [gt["relevance_map"][c] for c in gt["candidate_ids"]]
            in_order += rels == sorted(rels, reverse=True)
        print(f"Position-leak check: {in_order}/{n_eps} episodes keep best-first order")
        assert in_order <= n_eps // 10, f"{in_order}/{n_eps} episodes list candidates best-first"

        # 2. Test InMemorySearchSandbox & dynamic visual token savings
        ep0 = test_rows[0]
        gt0 = ep0["ground_truth"]
        items = [
            CandidateItem(
                item_id=iid,
                title=f"Product {iid}",
                price=meta["price"],
                brand=meta["brand"],
                thumb_path=meta["thumb_path"],
                hires_path=meta["hires_path"],
                ocr_text=meta["ocr_text"],
                attrs=meta["attrs"],
                reviews=meta["reviews"],
            )
            for iid, meta in gt0["item_metadata"].items()
        ]
        sb = InMemorySearchSandbox(items=items, max_turns=4)
        obs1 = sb.execute_raw(f'<tool_call>{{"name": "zoom_in", "arguments": {{"item_id": "{items[0].item_id}"}}}}</tool_call>')
        obs2 = sb.execute_raw(f'<tool_call>{{"name": "get_reviews", "arguments": {{"item_id": "{items[0].item_id}", "aspect": "slim"}}}}</tool_call>')
        assert obs1 and obs1.ok and obs1.image_path and resolve_image_path(obs1.image_path, data_dir).exists(), "zoom_in failed"
        assert obs2 and obs2.ok, "get_reviews failed"
        actual_tok, static_tok, savings = sb.visual_token_savings_vs_static_hires()
        assert savings > 0.5, f"Expected >50% visual token savings, got {savings:.2%}"

        # 3. Test List-wise Reward (oracle order vs reversed order)
        oracle_order = sorted(gt0["relevance_map"].keys(), key=lambda k: gt0["relevance_map"][k], reverse=True)
        bad_order = list(reversed(oracle_order))
        oracle_sol = f"<think>Checked zoom_in and reviews.</think><rank>{json.dumps(oracle_order)}</rank>"
        bad_sol = f"<think>Guessing.</think><rank>{json.dumps(bad_order)}</rank>"

        r_oracle = compute_score_detailed(oracle_sol, gt0, extra_info={"num_tool_calls": 2})
        r_bad = compute_score_detailed(bad_sol, gt0, extra_info={"num_tool_calls": 0})
        assert r_oracle["score"] > r_bad["score"], "Oracle ranking must outscore reversed ranking"
        assert abs(compute_score("amazon_esci_mm", oracle_sol, gt0, {"num_tool_calls": 2}) - r_oracle["score"]) < 1e-9

        # 4. Test CLI baseline runners (lexical + VLM dry_run)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval" / "run_retrieval_baselines.py"),
                "--test_file",
                str(test_path),
                "--output_dir",
                str(res_dir),
                "--models",
                "lexical",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval" / "run_vlm_baseline.py"),
                "--model",
                "Qwen/Qwen3-VL-30B-A3B-Instruct",
                "--test_file",
                str(test_path),
                "--backend",
                "dry_run",
                "--output_dir",
                str(res_dir),
            ],
            check=True,
        )
        assert (res_dir / "lexical_overlap_metrics.json").exists()
        assert (res_dir / "qwen_qwen3-vl-30b-a3b-instruct_metrics.json").exists()

        # 5. Test Difficulty-Bucketed Evaluator directly
        preds = {}
        for idx, row in enumerate(test_rows):
            rel_map = row["ground_truth"]["relevance_map"]
            ordered = sorted(rel_map.keys(), key=lambda k: rel_map[k], reverse=(idx % 3 != 0))
            preds[row["query_id"]] = {
                "query_id": row["query_id"],
                "solution_str": f"<think>Ranked candidates.</think><rank>{json.dumps(ordered)}</rank>",
                "num_tool_calls": 1 if row["difficulty"] == "hard_visual_multi_constraint" else 0,
            }
        summary = evaluate_predictions(test_rows, preds)
        assert "overall" in summary and "simple" in summary and "hard_visual_multi_constraint" in summary

        print("=== SMOKE TEST PASSED ===")
        print(f"Visual token budget: dynamic={actual_tok} vs static_hires={static_tok} (savings={savings:.1%})")
        print(f"Reward check: oracle={r_oracle['score']:.4f} (ndcg={r_oracle['ndcg']:.4f}) > bad={r_bad['score']:.4f}")


if __name__ == "__main__":
    main()
