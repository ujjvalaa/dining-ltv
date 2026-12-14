import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from copilot import guardrails
from copilot.experiment import power_n
from copilot.planner import ClaudePlanner, RuleBasedPlanner

SCAN = [{"segment": "lapsing_regulars", "n": 1000, "avg_lapse_prob": .6, "avg_check": 80}]

def test_copy_guardrails_block_bad_copy():
    assert not guardrails.check_copy("Earn an extra 20% back on your next meal.", 20, "push", "Table's waiting")
    bad = guardrails.check_copy("FREE dinner! Act now!! Earn 20% back", 20, "push")
    assert len(bad) >= 3
    assert guardrails.check_copy("Earn 15% back", 20, "push")  # offer depth mismatch

def test_hypothesis_guardrails():
    h = RuleBasedPlanner().propose([{"segment": "lapsing_regulars", "n": 1000, "avg_lapse_prob": .6, "avg_check": 80}])[0]
    assert not guardrails.check_hypothesis(h)
    h["action"]["bonus_pct"] = 50
    assert guardrails.check_hypothesis(h)

def test_eligibility_consent_and_freq_cap():
    df = pd.DataFrame({"push_opt_in": [True, False, False, True], "email_opt_in": [False, True, False, True],
                       "contacts_last_7d": [0, 0, 0, 5]})
    assert list(guardrails.eligible(df).index) == [0, 1]

def test_power_n_known_value():
    assert 670 < power_n(0.10, 0.05) < 700   # 10% vs 15%: ~686 per arm (standard result)

def test_claude_planner_rejects_invalid_and_falls_back():
    log = []
    bad = json.dumps({"hypotheses": [{"id": "X", "segment": "lapsing_regulars", "hypothesis": "h",
        "action": {"type": "bonus_rewards", "bonus_pct": 90, "channel_pref": "push"}, "expected_lift_abs": .1}]})
    p = ClaudePlanner(lambda s, u, key='': bad, log=log)
    out = p.propose(SCAN)
    assert out and out[0]["id"] != "X" and any("dropped" in m for m in log)

def test_claude_planner_accepts_valid_json_with_prose_wrapper():
    good = {"hypotheses": [{"id": "C1", "segment": "lapsing_regulars", "hypothesis": "h", "rationale": "r",
        "action": {"type": "bonus_rewards", "bonus_pct": 10, "channel_pref": "email"}, "expected_lift_abs": .04}]}
    p = ClaudePlanner(lambda s, u, key="": "Here you go:\n" + json.dumps(good) + "\nThanks", log=[])
    assert p.propose(SCAN)[0]["id"] == "C1"

def test_claude_planner_network_error_falls_back():
    def boom(s, u, key=''): raise OSError("no network")
    log = []
    assert ClaudePlanner(boom, log=log).propose(SCAN)
    assert any("failed" in m for m in log)

def test_template_copy_passes_its_own_guardrails():
    pl = RuleBasedPlanner()
    h = pl.propose(SCAN)[0]
    for b in (5, 10, 20):
        hb = {**h, "action": {**h["action"], "bonus_pct": b}}
        for v in pl.write_copy(hb):
            padded = v["body"].replace("{{${first_name}}}", "Alexandria").replace("{{custom_attribute.${fav_restaurant}}}", "x" * 26) \
                .replace("{{custom_attribute.${rec_restaurant}}}", "x" * 26).replace("{{custom_attribute.${top_cuisine}}}", "Mediterranean")
            assert pl.judge_copy({**v, "body": padded}, b)["pass"], (b, v)


def test_unsupported_depth_and_arms_rejected():
    h = RuleBasedPlanner().propose(SCAN)[0]
    h["action"]["bonus_pct"] = 15
    assert guardrails.check_hypothesis(h)
    h["action"]["bonus_pct"] = 10; h["arms"] = [5, 25]
    assert guardrails.check_hypothesis(h)

def test_segment_not_in_scan_is_dropped():
    from copilot.planner import ClaudePlanner
    hy = {"hypotheses": [{"id": "Z", "segment": "loyal_active", "hypothesis": "h", "rationale": "r",
          "action": {"type": "bonus_rewards", "bonus_pct": 10, "channel_pref": "push"}, "expected_lift_abs": .01}]}
    log = []
    out = ClaudePlanner(lambda s, u, key="": json.dumps(hy), log=log).propose(SCAN)
    assert out[0]["id"] != "Z" and any("too small" in m for m in log)

def test_file_handoff_waits_then_reads(tmp_path):
    from copilot.planner import FileHandoffTransport, PendingLLM
    t = FileHandoffTransport(tmp_path)
    try:
        t("sys", "prompt", key="k1"); assert False
    except PendingLLM as e:
        assert (tmp_path / "requests" / "k1.json").exists()
    (tmp_path / "responses" / "k1.txt").write_text("hello")
    assert t("sys", "prompt", key="k1") == "hello"

def test_pending_is_not_swallowed_by_fallback():
    import pytest
    from copilot.planner import ClaudePlanner, FileHandoffTransport, PendingLLM
    import tempfile
    with pytest.raises(PendingLLM):
        ClaudePlanner(FileHandoffTransport(tempfile.mkdtemp()), log=[]).propose(SCAN)
