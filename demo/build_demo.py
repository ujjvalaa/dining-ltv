"""Rebuilds the interactive demo page (demo/index.html) from the project.

Run from the project root:  python demo/build_demo.py
Fits a simple logistic score (so it can run in a browser), runs a grid of simulated tests
(4 groups x 3 offer sizes x 5 draws), samples 1,500 diners, and writes them into the page template.
"""
import json, pathlib, sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from copilot import agent, datagen, features, model
from copilot.config import TRAIN_SNAPSHOT, VALID_SNAPSHOT
from copilot.experiment import analyze, design, simulate

HERE = pathlib.Path(__file__).resolve().parent
users, rest, visits, truth = datagen.generate()
con = features.make_db(users, rest, visits)
f, metrics, _ = model.train_and_score(con, visits)
f["segment"] = agent.assign_segments(f)

F = ["recency_days", "tenure_days", "visits_total", "visits_90d", "visits_180d", "avg_spend", "overdue_ratio", "visit_rate_per_30d"]
def X(df):
    x = df[F].copy()
    for c in F:
        if c != "tenure_days":
            x[c] = np.log1p(x[c])
    return x
tr = features.build_features(con, TRAIN_SNAPSHOT); ytr = features.lapse_labels(visits, tr, TRAIN_SNAPSHOT, 45)
va = features.build_features(con, VALID_SNAPSHOT); yva = features.lapse_labels(visits, va, VALID_SNAPSHOT, 45)
Xt = X(tr); mu, sd = Xt.mean(), Xt.std()
lr = LogisticRegression(max_iter=500).fit((Xt - mu) / sd, ytr)
auc = roc_auc_score(yva, lr.predict_proba((X(va) - mu) / sd)[:, 1])
model_js = {"features": F, "mean": mu.round(6).tolist(), "std": sd.round(6).tolist(), "w": lr.coef_[0].round(6).tolist(),
            "b": round(float(lr.intercept_[0]), 6), "median_gap": round(float(f.mean_gap_days.median()), 2),
            "auc": round(float(auc), 3), "auc_gbm": round(metrics["auc_valid"], 3)}

rows = []
for seg in ["lapsing_regulars", "new_one_and_done", "dormant_valuable", "loyal_active"]:
    for depth in (5, 10, 20):
        for k in range(5):
            rng = np.random.default_rng(1000 + 97 * k + depth)
            a, _ = design(f[f.segment == seg], {"expected_lift_abs": 0.04}, [depth], rng)
            x = analyze(simulate(a, truth, rng), seg, "G")[0]
            rows.append({"seg": seg, "depth": depth, "k": k, "nt": int(x["n_treated"]), "nc": int(x["n_control"]),
                         "rt": round(x["visit_rate_treated"], 4), "rc": round(x["visit_rate_control"], 4),
                         "lift": round(x["lift_abs"], 4), "lo": round(x["lift_ci_low"], 4), "hi": round(x["lift_ci_high"], 4),
                         "p": round(x["p_value"], 4), "cost": round(x["reward_cost_usd"], 0),
                         "roi": round(x["incr_spend_per_reward_usd"], 3),
                         "roihi": round(x["incr_spend_per_reward_usd_optimistic"], 3), "true": round(x["true_lift_abs"], 4)})

rng = np.random.default_rng(5); diners = []
for seg, g in f.groupby("segment"):
    for x in g.sample(min(300, len(g)), random_state=int(rng.integers(1e9))).itertuples():
        diners.append([x.first_name, x.top_cuisine, int(x.recency_days), int(x.visits_total), int(x.visits_90d),
                       int(x.visits_180d), int(x.tenure_days), int(round(x.avg_spend)), x.segment])

scan = json.load(open(HERE.parent / "outputs" / "model_and_scan.json"))["scan"]
data = {"model": model_js, "grid": rows, "scan": scan, "diners": diners}
(HERE / "data.json").write_text(json.dumps(data))
html = (HERE / "template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"))
(HERE / "index.html").write_text(html)
print("wrote demo/index.html", len(html), "bytes; simple-model AUC", model_js["auc"])
