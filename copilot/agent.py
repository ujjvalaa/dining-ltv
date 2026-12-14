"""The loop: scan -> hypothesize -> guardrail -> approve -> run experiment -> read out -> follow up."""
import numpy as np
import pandas as pd

from . import braze, guardrails
from .planner import PendingLLM
from .experiment import analyze, design, simulate


class PendingBatch(Exception):
    def __init__(self, items):
        super().__init__(f"{len(items)} pending LLM request(s)")
        self.items = items


def assign_segments(f: pd.DataFrame) -> pd.Series:
    seg = pd.Series("other", index=f.index)
    seg[(f.visits_total == 1) & (f.tenure_days <= 120)] = "new_one_and_done"
    seg[(f.visits_180d >= 3) & (f.lapse_prob >= 0.5) & (f.recency_days <= 100) & (seg == "other")] = "lapsing_regulars"
    seg[(f.recency_days > 100) & (f.visits_total >= 4) & (seg == "other")] = "dormant_valuable"
    seg[(f.visits_90d >= 5) & (f.lapse_prob < 0.25) & (seg == "other")] = "loyal_active"
    return seg


def scan(f: pd.DataFrame) -> list:
    out = []
    for s, g in f.groupby("segment"):
        if s == "other":
            continue
        out.append({"segment": s, "n": int(len(g)), "avg_lapse_prob": round(float(g.lapse_prob.mean()), 3),
                    "avg_check": round(float(g.avg_spend.mean()), 1),
                    "median_recency_days": int(g.recency_days.median()),
                    "median_visits_180d": float(g.visits_180d.median()),
                    "consentable_share": round(float((g.push_opt_in | g.email_opt_in).mean()), 3)})
    return out


def run_round(round_id, hyps, planner, feats, truth, rest, rng, approve_mode, log):
    """Returns (analysis rows, per-hypothesis records). Every step is appended to `log`."""
    plan = {"hypotheses": [{k: h[k] for k in ("id", "segment", "action", "expected_lift_abs")} for h in hyps]}
    approval = guardrails.approval_gate(plan, approve_mode, round_id)
    log.append({"step": "approval", "round": round_id, "status": approval["status"], "approver": approval["approver"]})
    if approval["status"] != "approved":
        return [], []
    pending = []
    for h in hyps:   # surface every outstanding LLM request in one go
        try:
            planner.write_copy(h)
        except PendingLLM as e:
            pending.append(e)
    if pending:
        raise PendingBatch(pending)
    rows, records = [], []
    for h in hyps:
        seg_df = feats[feats.segment == h["segment"]]
        arms = h.get("arms") or [int(h["action"]["bonus_pct"])]
        copy_by_arm, all_checked = {}, []
        for b in arms:
            hb = {**h, "action": {**h["action"], "bonus_pct": b}}
            checked = []
            for v in planner.write_copy(hb):
                j = planner.judge_copy(v, b)
                checked.append({**v, "bonus_pct": b, "approved": j["pass"], "issues": j["issues"], "judge": j["judge"]})
            copy_by_arm[b] = [c for c in checked if c["approved"]]
            all_checked += checked
            log.append({"step": "copy", "hypothesis": h["id"], "bonus_pct": b, "variants": len(checked),
                        "passed": len(copy_by_arm[b]),
                        "rejected": [{"angle": c["angle"], "issues": c["issues"]} for c in checked if not c["approved"]]})
        if not all(copy_by_arm.values()):
            log.append({"step": "blocked", "hypothesis": h["id"], "reason": "an arm had no copy variant that passed guardrails"})
            continue
        assigned, info = design(seg_df, h, arms, rng)
        res = simulate(assigned, truth, rng)
        treated = res[res.arm != "control"]
        payload = braze.build_payloads(treated, rest, h, copy_by_arm, rng)
        a = analyze(res, h["segment"], h["id"], n_comparisons=len(arms))
        for r in a:
            r["round"] = round_id
            r["bonus_pct"] = int(r["arm"].replace("bonus", ""))
        rows += a
        records.append({"hypothesis": h, "design": info, "copy": all_checked, "braze": payload})
        log.append({"step": "experiment", "hypothesis": h["id"], "design": info,
                    "braze_calls": {"track": payload["track_calls"], "send": payload["send_calls"]}})
    return rows, records
