"""Lapse-risk model: P(no visit in the next 45 days). Time-split validation, no leakage."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from .config import (LAPSE_HORIZON_DAYS, SCORE_SNAPSHOT, SEED, TRAIN_SNAPSHOT,
                     VALID_SNAPSHOT)
from .features import MODEL_FEATURES, build_features, lapse_labels


def _clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=4,
                                          l2_regularization=1.0, random_state=SEED)


def decile_table(y, p):
    d = pd.DataFrame({"y": y, "p": p})
    d["decile"] = pd.qcut(d.p.rank(method="first"), 10, labels=False) + 1   # 10 = riskiest
    t = d.groupby("decile").agg(users=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()
    t["lift"] = t.actual / d.y.mean()
    return t


def train_and_score(con, visits):
    """Train on the earlier snapshot, validate on a later one, refit on both, score the latest."""
    Xtr_df = build_features(con, TRAIN_SNAPSHOT)
    ytr = lapse_labels(visits, Xtr_df, TRAIN_SNAPSHOT, LAPSE_HORIZON_DAYS)
    Xva_df = build_features(con, VALID_SNAPSHOT)
    yva = lapse_labels(visits, Xva_df, VALID_SNAPSHOT, LAPSE_HORIZON_DAYS)

    m = _clf().fit(Xtr_df[MODEL_FEATURES], ytr)
    pva = m.predict_proba(Xva_df[MODEL_FEATURES])[:, 1]
    deciles = decile_table(yva, pva)
    baseline = roc_auc_score(yva, Xva_df.recency_days)   # "just use recency" benchmark
    metrics = {
        "train_snapshot": str(TRAIN_SNAPSHOT), "valid_snapshot": str(VALID_SNAPSHOT),
        "horizon_days": LAPSE_HORIZON_DAYS,
        "n_train": int(len(ytr)), "n_valid": int(len(yva)),
        "base_lapse_rate_valid": float(yva.mean()),
        "auc_valid": float(roc_auc_score(yva, pva)),
        "auc_recency_only_baseline": float(baseline),
        "brier_valid": float(brier_score_loss(yva, pva)),
        "top_decile_lift": float(deciles.lift.iloc[-1]),
        "top_decile_actual_lapse": float(deciles.actual.iloc[-1]),
    }

    final = _clf().fit(pd.concat([Xtr_df[MODEL_FEATURES], Xva_df[MODEL_FEATURES]]),
                       np.concatenate([ytr, yva]))
    now = build_features(con, SCORE_SNAPSHOT)
    now["lapse_prob"] = final.predict_proba(now[MODEL_FEATURES])[:, 1]
    return now, metrics, deciles
