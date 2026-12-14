"""Does the experiment machinery itself deserve trust?  python validate_detector.py

Re-runs the same experiment design many times on the synthetic world and checks:
  1. A/A test: with the treatment effect switched off, how often does it call a 'significant' lift? (want ~5%)
  2. CI coverage: how often does the 95% interval contain the true average lift of the treated users? (want ~95%)
  3. Power: how often does it detect the real lift at the sample sizes the agent actually used?
"""
import json
import numpy as np
import pandas as pd
from copilot import agent, datagen, features, model
from copilot.config import OUT, SEED
from copilot.experiment import analyze, design, simulate

REPS = 300


def main():
    users, rest, visits, truth = datagen.generate()
    con = features.make_db(users, rest, visits)
    feats, _, _ = model.train_and_score(con, visits)
    feats["segment"] = agent.assign_segments(feats)
    null_truth = truth.assign(responsiveness=0.0)
    out = []
    for seg in ["lapsing_regulars", "new_one_and_done", "dormant_valuable"]:
        seg_df = feats[feats.segment == seg]
        hyp = {"expected_lift_abs": 0.04}
        aa_sig, cover, power_hits, lifts = 0, 0, 0, []
        for i in range(REPS):
            rng = np.random.default_rng(10_000 + i)
            a, info = design(seg_df, hyp, [20], rng)
            r_null = analyze(simulate(a, null_truth, rng), seg, "AA")[0]
            aa_sig += int(r_null["lift_ci_low"] > 0 or r_null["lift_ci_high"] < 0)
            rng = np.random.default_rng(20_000 + i)
            a, info = design(seg_df, hyp, [20], rng)
            r = analyze(simulate(a, truth, rng), seg, "T")[0]
            cover += int(r["lift_ci_low"] <= r["true_lift_abs"] <= r["lift_ci_high"])
            power_hits += int(r["lift_ci_low"] > 0)
            lifts.append(r["true_lift_abs"])
        out.append({"segment": seg, "n_in_experiment": info["n_in_experiment"], "reps": REPS,
                    "aa_false_positive_rate": aa_sig / REPS, "ci_coverage": cover / REPS,
                    "power_at_used_n": power_hits / REPS, "true_lift_abs": float(np.mean(lifts))})
    df = pd.DataFrame(out)
    df.to_csv(OUT / "detector_validation.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
