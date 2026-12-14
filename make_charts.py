import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from copilot.config import OUT

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})

def clean(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)

# 1. Forest plot: estimated lift with CI vs the hidden true lift
r = pd.read_csv(OUT / "experiment_results.csv")
r["label"] = r["round"] + " " + r.hypothesis_id + " " + r.segment.str.replace("_", " ") + " · " + r.bonus_pct.astype(str) + "% back"
r = r.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 0.42 * len(r) + 1.6)); clean(ax)
for i, x in r.iterrows():
    ax.plot([x.lift_ci_low * 100, x.lift_ci_high * 100], [i, i], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(x.lift_abs * 100, i, "o", color=BLUE, ms=8, mec="white", mew=2, zorder=3)
    ax.plot(x.true_lift_abs * 100, i, "D", color=ORANGE, ms=7, mec="white", mew=1.5, zorder=4)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(len(r))); ax.set_yticklabels(r.label, fontsize=9, color=INK)
ax.set_xlabel("Lift in 30-day visit rate vs holdout (percentage points)")
ax.set_title("Estimated lift vs true simulated effect", loc="left", fontsize=12, fontweight="bold", pad=22)
ax.plot([], [], "o", color=BLUE, label="Estimate and 95% CI"); ax.plot([], [], "D", color=ORANGE, label="True effect (hidden from the agent)")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=8.5)
fig.text(0.01, 0.01, "Synthetic data. Round 2 intervals use a Bonferroni-adjusted level for 3 arms.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "chart_experiment_forest.png", dpi=160); plt.close(fig)

# 2. Lapse model calibration by risk decile
d = pd.read_csv(OUT / "lapse_model_deciles.csv")
fig, ax = plt.subplots(figsize=(7.5, 4)); clean(ax); ax.grid(axis="y", color=GRID, lw=0.8); ax.grid(axis="x", visible=False)
ax.plot(d.decile, d.predicted * 100, "-o", color=BLUE, lw=2, ms=7, mec="white", mew=2)
ax.plot(d.decile, d.actual * 100, "-o", color=ORANGE, lw=2, ms=7, mec="white", mew=2)
ax.text(10.1, d.predicted.iloc[-1] * 100 + 3, "Predicted", color=INK, fontsize=9, ha="right")
ax.text(5.2, d.actual.iloc[4] * 100 - 14, "Actual", color=INK, fontsize=9)
ax.set_xticks(range(1, 11)); ax.set_xlabel("Risk decile on the validation snapshot (10 = highest predicted lapse risk)")
ax.set_ylabel("Share with no visit in 45 days (%)")
ax.set_title("Lapse model: predicted vs actual by decile (later time window)", loc="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.01, "Synthetic data. Trained on the 31 Aug snapshot, validated on 30 Sep.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "chart_lapse_calibration.png", dpi=160); plt.close(fig)
