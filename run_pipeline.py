"""End-to-end run:  python run_pipeline.py [--approve auto|manual]

Set ANTHROPIC_API_KEY to use the Claude-backed planner; otherwise the offline rule-based stand-in runs.
"""
import argparse, json, sys
import numpy as np
import pandas as pd

from copilot import agent, datagen, features, model
from copilot.agent import PendingBatch
from copilot.config import OUT, SEED
from copilot.planner import PendingLLM, make_planner


def main(approve_mode="auto", planner_mode="auto"):
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    log = []
    users, rest, visits, truth = datagen.generate()
    con = features.make_db(users, rest, visits)
    feats, metrics, deciles = model.train_and_score(con, visits)
    feats["segment"] = agent.assign_segments(feats)
    scan = agent.scan(feats)
    planner = make_planner(log, planner_mode)
    log.append({"step": "planner", "name": planner.name})

    hyps = planner.propose(scan)
    bad = {h["id"]: guardrails_issues for h in hyps if (guardrails_issues := __import__("copilot.guardrails", fromlist=["x"]).check_hypothesis(h))}
    assert not bad, bad
    rows1, rec1 = agent.run_round("round1", hyps, planner, feats, truth, rest, rng, approve_mode, log)

    follow = planner.followup(rows1)
    rows2, rec2 = ([], [])
    if follow:
        rows2, rec2 = agent.run_round("round2", follow, planner, feats, truth, rest, rng, approve_mode, log)

    res = pd.DataFrame(rows1 + rows2)
    res.to_csv(OUT / "experiment_results.csv", index=False)
    ctx = {"model": metrics,
           "segments_scanned": scan,
           "experiments": [{"hypothesis_id": r["hypothesis"]["id"], "segment": r["hypothesis"]["segment"],
                            "hypothesis": r["hypothesis"]["hypothesis"], "design": r["design"]} for r in rec1 + rec2],
           "results": json.loads(res[["round", "hypothesis_id", "segment", "bonus_pct", "n_treated", "n_control", "lift_abs",
                                      "lift_ci_low", "lift_ci_high", "mde_abs_80pct_power", "incr_spend_per_reward_usd",
                                      "incr_spend_per_reward_usd_optimistic", "decision", "decision_reason"]]
                                 .round(4).to_json(orient="records")),
           "detector_validation": (json.loads(pd.read_csv(OUT / "detector_validation.csv").round(3).to_json(orient="records"))
                                   if (OUT / "detector_validation.csv").exists() else None),
           "assumptions": ["synthetic data; true effects hidden from the agent", "return threshold 2.5 gross spend per reward $ is a placeholder",
                           "round-2 intervals Bonferroni-adjusted for 3 arms"]}
    readout = planner.readout(ctx)
    (OUT / "readout.md").write_text(f"<!-- planner: {planner.name} -->\n# Experiment readout\n\n{readout}\n")
    deciles.to_csv(OUT / "lapse_model_deciles.csv", index=False)
    seg_counts = feats.segment.value_counts().to_dict()
    json.dump({"model": metrics, "segments": seg_counts, "scan": scan}, open(OUT / "model_and_scan.json", "w"), indent=2)
    json.dump({"hypotheses": hyps + follow, "records": rec1 + rec2}, open(OUT / "plan_and_records.json", "w"), indent=2, default=str)
    json.dump(log, open(OUT / "agent_log.json", "w"), indent=2, default=str)
    samples = [r["braze"]["sample"] for r in rec1 + rec2]
    json.dump(samples[:2], open(OUT / "braze_payload_samples.json", "w"), indent=2)
    print("planner:", planner.name)
    print(json.dumps(metrics, indent=1))
    print(pd.Series(seg_counts).to_string())
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    cols = ["round", "hypothesis_id", "segment", "arm", "n_treated", "n_control", "lift_abs", "lift_ci_low", "lift_ci_high",
            "true_lift_abs", "p_value", "incr_spend_per_reward_usd", "decision"]
    print(res[cols].round(3).to_string(index=False))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--approve", default="auto", choices=["auto", "manual"])
    ap.add_argument("--planner", default="auto", choices=["auto", "rules", "claude", "handoff"],
                    help="auto = Claude API if ANTHROPIC_API_KEY is set, else rules")
    a = ap.parse_args()
    try:
        main(a.approve, "rules" if a.planner == "rules" else a.planner)
    except PendingBatch as e:
        print("WAITING on LLM responses:"); [print(" -", i.key, "->", i.response_path) for i in e.items]; sys.exit(2)
    except PendingLLM as e:
        print("WAITING on LLM response:", e.key, "->", e.response_path); sys.exit(2)
