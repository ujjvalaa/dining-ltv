"""Experiment design, outcome simulation (from hidden truth) and analysis."""
import numpy as np
import pandas as pd
from scipy import stats

from . import guardrails
from .config import (ALPHA, EXPERIMENT_BUDGET_USD, HOLDOUT_SHARE, MIN_INCR_SPEND_PER_REWARD_USD)
from .datagen import DEAD_RATE_MULT

DEPTH_MULT = {5: 0.55, 10: 0.8, 20: 1.0}   # hidden truth: concave response to offer depth


def power_n(p0: float, mde_abs: float, alpha: float = ALPHA, power: float = 0.8) -> int:
    """Per-arm n to detect an absolute lift with a two-sided two-proportion z-test."""
    p1 = min(p0 + mde_abs, 0.999)
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p0 + p1) / 2
    num = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(np.ceil(num / mde_abs ** 2))


def true_probs(df: pd.DataFrame, truth: pd.DataFrame, depth_pct: int):
    """Ground-truth 30-day visit probability, control (p0) and treated (p1). Simulator only."""
    t = truth.set_index("user_id").loc[df.user_id]
    lam, ch = t.lam.to_numpy(), t.churned.to_numpy()
    dd, resp = t.dormant_days.to_numpy(), t.responsiveness.to_numpy()
    p0 = 1 - np.exp(-np.where(ch, DEAD_RATE_MULT * lam, lam))
    m = DEPTH_MULT[depth_pct] if depth_pct else 0.0
    revive = 0.20 * np.exp(-dd / 100.0)
    lift_churned = revive * resp * m * (1 - np.exp(-0.7 * lam)) * (1 - p0)
    new_user = (df.tenure_days.to_numpy() <= 120)
    lift_active = (0.06 + 0.08 * new_user) * resp * m * (1 - p0)
    p1 = p0 + np.where(ch, lift_churned, lift_active)
    return p0, p1, lam


def design(seg_df, hyp, arms_pct, rng, budget=EXPERIMENT_BUDGET_USD):
    """Apply guardrails, cap by budget, randomize. arms_pct e.g. [20] or [10, 20]."""
    el = guardrails.eligible(seg_df)
    treat_share = 1 - HOLDOUT_SHARE
    share_each = treat_share / len(arms_pct)
    p_visit_guess = max(0.15, 1 - seg_df.lapse_prob.mean())
    per_user_cost = sum(share_each * (b / 100) * seg_df.avg_spend.mean() * p_visit_guess for b in arms_pct)
    n_cap = int(budget / per_user_cost) if per_user_cost > 0 else len(el)
    n = min(len(el), n_cap)
    sample = el.sample(n=n, random_state=int(rng.integers(1e9))).copy()
    labels = ["control"] + [f"bonus{b}" for b in arms_pct]
    probs = [HOLDOUT_SHARE] + [share_each] * len(arms_pct)
    sample["arm"] = rng.choice(labels, size=n, p=probs)
    p0_guess = float(1 - seg_df.lapse_prob.mean()) * 0.6
    need = power_n(max(p0_guess, 0.05), max(hyp["expected_lift_abs"], 0.005))
    info = {"eligible": int(len(el)), "ineligible_removed": int(len(seg_df) - len(el)),
            "budget_capped": bool(n < len(el)), "n_in_experiment": int(n),
            "projected_reward_cost_usd": round(n * per_user_cost, 0),
            "n_per_arm_needed_for_expected_lift": need,
            "control_n_actual": int((sample.arm == "control").sum()),
            "underpowered_for_expected_lift": bool((sample.arm == "control").sum() < need)}
    return sample, info


def simulate(assigned, truth, rng):
    out = assigned.copy()
    p = np.zeros(len(out)); true_lift = np.zeros(len(out)); lam = None
    for arm in out.arm.unique():
        m = (out.arm == arm).to_numpy()
        depth = 0 if arm == "control" else int(arm.replace("bonus", ""))
        p0, p1, l = true_probs(out[m], truth, depth)
        p[m] = p1 if depth else p0
        # true effect of this arm on every user in it, for validation later
        _, p1_full, _ = true_probs(out[m], truth, depth or 20)
        true_lift[m] = (p1_full - p0) if depth else 0.0
        if lam is None:
            lam = np.zeros(len(out))
        lam[m] = l
    out["visited"] = rng.random(len(out)) < p
    out["extra_visits"] = np.where(out.visited, rng.poisson(0.25 * lam), 0)
    first = out.avg_spend.to_numpy() * rng.lognormal(0, 0.2, len(out))
    extra = out.extra_visits.to_numpy() * out.avg_spend.to_numpy() * rng.lognormal(0, 0.2, len(out))
    out["spend"] = np.where(out.visited, first + extra, 0.0)
    bonus = out.arm.map(lambda a: 0 if a == "control" else int(a.replace("bonus", "")) / 100).to_numpy()
    out["reward_cost"] = np.where(out.visited, bonus * first, 0.0)
    out["n_visits"] = np.where(out.visited, 1 + out.extra_visits, 0)
    out["p_visit"] = p
    out["_arm_true_lift"] = true_lift
    return out


def analyze(res: pd.DataFrame, segment: str, hyp_id: str, n_comparisons: int = 1):
    """Bonferroni-adjusts alpha when several arms are compared with the same control."""
    alpha = ALPHA / n_comparisons
    zc = stats.norm.ppf(1 - alpha / 2)
    c = res[res.arm == "control"]
    rows = []
    for arm in sorted((a for a in res.arm.unique() if a != "control"), key=lambda a: int(a.replace("bonus", ""))):
        t = res[res.arm == arm]
        pt, pc = t.visited.mean(), c.visited.mean()
        diff = pt - pc
        se = np.sqrt(pt * (1 - pt) / len(t) + pc * (1 - pc) / len(c))
        pool = (t.visited.sum() + c.visited.sum()) / (len(t) + len(c))
        z = diff / np.sqrt(pool * (1 - pool) * (1 / len(t) + 1 / len(c)))
        pval = 2 * (1 - stats.norm.cdf(abs(z)))
        sp_diff = t.spend.mean() - c.spend.mean()
        sp_se = np.sqrt(t.spend.var(ddof=1) / len(t) + c.spend.var(ddof=1) / len(c))
        cost = t.reward_cost.sum()
        incr_visits = diff * len(t)
        incr_spend = sp_diff * len(t)
        roi = (max(incr_spend, 0) / cost) if cost > 0 else 0.0
        roi_hi = (max(sp_diff + zc * sp_se, 0) * len(t) / cost) if cost > 0 else 0.0
        lo, hi = diff - zc * se, diff + zc * se
        sig_pos = (lo > 0) and (pval < alpha)
        if sig_pos and roi >= MIN_INCR_SPEND_PER_REWARD_USD:
            decision, why = "scale", "significant lift and spend returns clear the threshold"
        elif roi_hi < MIN_INCR_SPEND_PER_REWARD_USD:
            decision, why = "kill", "even the optimistic end of the CI misses the return threshold"
        else:
            decision, why = "iterate", ("lift is real but returns are below threshold" if sig_pos
                                        else "inconclusive: the data cannot rule out a profitable effect")
        rows.append({
            "hypothesis_id": hyp_id, "segment": segment, "arm": arm,
            "n_treated": len(t), "n_control": len(c),
            "visit_rate_treated": pt, "visit_rate_control": pc,
            "lift_abs": diff, "mde_abs_80pct_power": (zc + 0.84) * se, "lift_ci_low": lo, "lift_ci_high": hi, "p_value": pval,
            "true_lift_abs": float(t._arm_true_lift.mean()),
            "spend_per_user_diff": sp_diff, "spend_diff_ci_low": sp_diff - zc * sp_se, "spend_diff_ci_high": sp_diff + zc * sp_se,
            "reward_cost_usd": cost,
            "incr_visits": incr_visits,
            "cost_per_incr_visit_usd": (cost / incr_visits) if (sig_pos and incr_visits > 0) else None,
            "incr_spend_per_reward_usd": roi, "incr_spend_per_reward_usd_optimistic": roi_hi,
            "n_per_arm_to_confirm_observed_lift": (power_n(max(pc, 0.02), diff) if diff > 0.003 else None),
            "decision": decision, "decision_reason": why,
        })
    return rows
