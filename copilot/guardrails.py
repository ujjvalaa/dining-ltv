"""Hard guardrails. These run on every plan regardless of whether a rule-based planner or an LLM wrote it."""
import json
import re
from datetime import datetime, timezone

import pandas as pd

from .config import (ALLOWED_ACTIONS, ALLOWED_CHANNELS, ALLOWED_DEPTHS, EXPERIMENT_BUDGET_USD, FREQ_CAP_7D,
                     MAX_BONUS_PCT, MIN_SEGMENT_SIZE, OUT, PUSH_MAX_CHARS)

KNOWN_SEGMENTS = {"lapsing_regulars", "dormant_valuable", "new_one_and_done", "loyal_active"}

BANNED = [
    (r"\bfree\b", "says 'free' (the offer is extra rewards, not free food)"),
    (r"guarantee", "guarantee claim"),
    (r"last chance|act now|expires? (today|tonight)|hurry", "false-urgency language"),
    (r"!{2,}", "multiple exclamation marks"),
    (r"\b[A-Z]{5,}\b", "shouting (all caps)"),
    (r"\$\s?\d", "dollar amounts we can't verify per user"),
    (r"you spent|your spending|your balance|diet|health|calories", "references sensitive or unverifiable personal data"),
]


def check_hypothesis(h: dict) -> list:
    issues = []
    if h.get("segment") not in KNOWN_SEGMENTS:
        issues.append(f"unknown segment {h.get('segment')!r}")
    a = h.get("action", {})
    if a.get("type") not in ALLOWED_ACTIONS:
        issues.append(f"action type {a.get('type')!r} not allowed")
    try:
        if not (0 < float(a.get("bonus_pct", -1)) <= MAX_BONUS_PCT):
            issues.append(f"bonus_pct must be in (0, {MAX_BONUS_PCT}]")
    except (TypeError, ValueError):
        issues.append("bonus_pct not numeric")
    try:
        if int(a.get("bonus_pct", -1)) not in ALLOWED_DEPTHS:
            issues.append(f"bonus_pct must be one of {sorted(ALLOWED_DEPTHS)}")
    except (TypeError, ValueError):
        pass
    if "arms" in h and (not isinstance(h["arms"], list) or not h["arms"]
                        or any(b not in ALLOWED_DEPTHS for b in h["arms"])):
        issues.append(f"arms must be a non-empty list drawn from {sorted(ALLOWED_DEPTHS)}")
    if a.get("channel_pref") not in ALLOWED_CHANNELS:
        issues.append(f"channel {a.get('channel_pref')!r} not allowed")
    if not isinstance(h.get("expected_lift_abs"), (int, float)):
        issues.append("expected_lift_abs missing")
    if not h.get("hypothesis"):
        issues.append("empty hypothesis")
    return issues


def check_copy(text: str, bonus_pct: float, channel: str, title: str = "") -> list:
    """Worst-case check: callers pass copy with placeholders already padded to realistic length."""
    issues = []
    for pat, why in BANNED:
        if re.search(pat, text + " " + title, flags=re.I if pat != r"\b[A-Z]{5,}\b" else 0):
            issues.append(why)
    if f"{int(bonus_pct)}%" not in text:
        issues.append("offer depth not stated accurately in the copy")
    if text.count("!") > 1:
        issues.append("more than one exclamation mark")
    if channel == "push" and len(text) > PUSH_MAX_CHARS:
        issues.append(f"push body {len(text)} chars > {PUSH_MAX_CHARS}")
    return issues


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    """Consent + frequency cap. Returns eligible rows with the channel we will actually use."""
    d = df.copy()
    d = d[d.contacts_last_7d < FREQ_CAP_7D]
    d = d[d.push_opt_in | d.email_opt_in]
    d["channel"] = d.push_opt_in.map({True: "push", False: "email"})
    return d


def cap_by_budget(n_eligible: int, exp_cost_per_treated: float, treat_share: float,
                  budget: float = EXPERIMENT_BUDGET_USD) -> int:
    """Largest experiment size whose projected reward cost stays under budget."""
    if exp_cost_per_treated <= 0:
        return n_eligible
    max_treated = int(budget / exp_cost_per_treated)
    return min(n_eligible, int(max_treated / treat_share))


def segment_ok(n: int) -> bool:
    return n >= MIN_SEGMENT_SIZE


def approval_gate(plan: dict, mode: str, round_id: str) -> dict:
    """Nothing launches without a recorded approval. 'auto' exists for the demo and says so in the record."""
    OUT.mkdir(exist_ok=True, parents=True)
    rec = {"round": round_id, "requested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "summary": plan}
    if mode == "auto":
        rec.update(status="approved", approver="auto-approve (demo mode; no human reviewed this)")
    else:
        rec.update(status="pending", approver=None)
    (OUT / f"approval_{round_id}.json").write_text(json.dumps(rec, indent=2, default=str))
    return rec
