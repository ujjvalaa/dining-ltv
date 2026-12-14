"""Planners: the 'brain' of the agent loop.

RuleBasedPlanner  - deterministic stand-in. Runs offline, no API key. NOT an LLM.
ClaudePlanner     - same interface, backed by the Anthropic Messages API. Every output goes through the
                    same hard guardrails; anything invalid is dropped and the rule-based plan is used.
"""
import json
import os
import pathlib
import urllib.request

from . import guardrails
from .config import ALLOWED_DEPTHS, MAX_BONUS_PCT, ROOT, MIN_SEGMENT_SIZE

ANGLES = ["reward_forward", "familiar_place", "discovery"]


# ---------------------------------------------------------------- rule-based
class RuleBasedPlanner:
    name = "rule-based (offline stand-in, not an LLM)"

    def propose(self, scan: list) -> list:
        by = {s["segment"]: s for s in scan}
        out = []
        spec = {
            "lapsing_regulars": ("Regulars who are overdue against their own rhythm will come back sooner "
                                 "with a one-time extra 20% back at a restaurant they already love.", 0.06, "familiar_place"),
            "new_one_and_done": ("A second-visit bonus turns one-time diners into repeat diners while the "
                                 "first experience is still fresh.", 0.08, "discovery"),
            "dormant_valuable": ("Diners who used to dine often and went quiet can be won back with a "
                                 "one-time extra 20% back, with a decaying chance the longer they have been gone.", 0.03, "familiar_place"),
            "loyal_active": ("Rewarding already-frequent diners with extra back will lift visits. "
                             "Included as a cannibalization check: I expect most of this spend to happen anyway.", 0.01, "reward_forward"),
        }
        for i, (seg, (txt, lift, angle)) in enumerate(spec.items(), 1):
            if seg not in by or not guardrails.segment_ok(by[seg]["n"]):
                continue
            out.append({
                "id": f"H{i}", "segment": seg, "hypothesis": txt,
                "rationale": f"{by[seg]['n']} users, mean lapse risk {by[seg]['avg_lapse_prob']:.2f}, "
                             f"typical check ${by[seg]['avg_check']:.0f}.",
                "action": {"type": "bonus_rewards", "bonus_pct": 20, "channel_pref": "push"},
                "primary_metric": "visit_rate_30d", "expected_lift_abs": lift,
                "primary_angle": angle,
                "kill_criteria": "kill if lift CI includes 0 or incremental spend per reward $ is below the threshold",
            })
        return out

    def write_copy(self, hyp: dict) -> list:
        b = int(hyp["action"]["bonus_pct"])
        L = "{{${first_name}}}"
        fav = "{{custom_attribute.${fav_restaurant}}}"
        rec = "{{custom_attribute.${rec_restaurant}}}"
        cu = "{{custom_attribute.${top_cuisine}}}"
        seg = hyp["segment"]
        t = {
            "reward_forward": (f"Extra {b}% back, just for you", f"{L}, earn an extra {b}% back on your next meal. One visit, any restaurant."),
            "familiar_place": (f"{L}, a table's waiting", f"It's been a while since {fav}. Dine there and earn an extra {b}% back."),
            "discovery": (f"New {cu} spot for you", f"Try {rec} and earn an extra {b}% back on your next visit."),
        }
        order = [hyp["primary_angle"]] + [a for a in ANGLES if a != hyp["primary_angle"]]
        return [{"angle": a, "title": t[a][0], "body": t[a][1], "segment": seg} for a in order]

    def judge_copy(self, variant: dict, bonus_pct: float) -> dict:
        issues = guardrails.check_copy(variant["body"], bonus_pct, "push", variant["title"])
        return {"pass": not issues, "issues": issues, "judge": "rules"}

    def readout(self, ctx: dict) -> str:
        lines = ["## Results (templated summary from the rule-based planner)", ""]
        for r in ctx["results"]:
            lines.append(f"- {r['round']} {r['hypothesis_id']} {r['segment']} at {r['bonus_pct']}%: lift "
                         f"{r['lift_abs']*100:+.1f} pts (95% CI {r['lift_ci_low']*100:+.1f} to {r['lift_ci_high']*100:+.1f}), "
                         f"verdict {r['decision']}.")
        return "\n".join(lines)

    def followup(self, results: list) -> list:
        """Round-1 verdicts are about 20% depth only. Take the two segments with the best return among
        those showing a positive lift and test shallower offers (5% / 10%) against 20% and a holdout."""
        cands = [r for r in results if r["lift_abs"] > 0]
        cands = sorted(cands, key=lambda r: r["incr_spend_per_reward_usd"], reverse=True)[:2]
        out = []
        for k, w in enumerate(cands, 5):
            out.append({
                "id": f"H{k}", "segment": w["segment"],
                "hypothesis": f"On {w['segment']}, a shallower bonus (5% or 10%) keeps most of the lift at a fraction of "
                              f"the reward cost, so spend returns per reward dollar improve versus 20%.",
                "rationale": f"Round 1 (20% back): lift {w['lift_abs']*100:.1f} pts, {w['incr_spend_per_reward_usd']:.2f} "
                             f"incremental spend per reward $, verdict '{w['decision']}'. Depth was never varied.",
                "action": {"type": "bonus_rewards", "bonus_pct": 10, "channel_pref": "push"},
                "primary_metric": "visit_rate_30d", "expected_lift_abs": round(max(w["lift_abs"], 0.01) * 0.8, 3),
                "primary_angle": "familiar_place", "arms": [5, 10, 20],
                "kill_criteria": "pick the cheapest depth whose return clears the threshold; if none, stop the segment",
            })
        return out


# ---------------------------------------------------------------- Claude-backed
SYSTEM = ("You are the planning brain of a consumer-growth agent for a restaurant rewards app. "
          "You propose, you do not execute. Reply with a single JSON object only, no prose, unless told otherwise. "
          f"Hard limits: action.type must be 'bonus_rewards'; bonus_pct one of {sorted(ALLOWED_DEPTHS)}; "
          "channel_pref in ['push','email']; segment must be one of "
          f"{sorted(guardrails.KNOWN_SEGMENTS)}. Be honest about expected lift; cannibalization is real. "
          "Ground every claim in the numbers you are given; do not invent data.")


class PendingLLM(Exception):
    """Raised by the file-handoff transport when a response has not been written yet."""
    def __init__(self, key, request_path, response_path):
        super().__init__(key)
        self.key, self.request_path, self.response_path = key, request_path, response_path


def anthropic_transport(api_key: str, model: str):
    def call(system: str, user: str, key: str = "") -> str:
        body = json.dumps({"model": model, "max_tokens": 3000, "system": system,
                           "messages": [{"role": "user", "content": user}]}).encode()
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, method="POST", headers={
            "x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read())["content"][0]["text"]
    return call


class FileHandoffTransport:
    """No API key? Each prompt is written to llm/requests/<key>.json and the answer is read from
    llm/responses/<key>.txt. A person (or a Claude chat session) writes the response file by hand.
    Nothing here calls a model; the response is whatever is in the file."""
    def __init__(self, root=None):
        root = pathlib.Path(root or ROOT / "llm")
        self.req, self.res = root / "requests", root / "responses"
        self.req.mkdir(parents=True, exist_ok=True); self.res.mkdir(parents=True, exist_ok=True)

    def __call__(self, system: str, user: str, key: str = "step") -> str:
        rp = self.res / f"{key}.txt"
        qp = self.req / f"{key}.json"
        qp.write_text(json.dumps({"key": key, "write_response_to": str(rp), "system": system, "prompt": user}, indent=2))
        if not rp.exists():
            raise PendingLLM(key, qp, rp)
        return rp.read_text()


def _json_from(text: str):
    i, j = text.find("{"), text.rfind("}")
    return json.loads(text[i:j + 1])


class ClaudePlanner:
    def __init__(self, transport, fallback=None, log=None, label="claude (Messages API)", llm_judge=False):
        self.t, self.fb, self.log = transport, fallback or RuleBasedPlanner(), (log if log is not None else [])
        self.name = f"{label} with rule-based fallback"
        self.llm_judge = llm_judge
        self._copy_cache = {}

    def _note(self, msg):
        self.log.append(msg)

    def propose(self, scan: list) -> list:
        prompt = ("Segment scan (observed data only; lapse_prob is a model score for no visit in 45 days):\n" + json.dumps(scan) +
                  '\nReturn {"hypotheses":[{"id","segment","hypothesis","rationale",'
                  '"action":{"type","bonus_pct","channel_pref"},"primary_metric":"visit_rate_30d",'
                  '"expected_lift_abs","primary_angle":"reward_forward|familiar_place|discovery","kill_criteria"}]}. '
                  "Propose 3-4 hypotheses, at most one per segment, ids H1.. . The rationale must cite the scan numbers.")
        try:
            raw = _json_from(self.t(SYSTEM, prompt, key="propose"))["hypotheses"]
        except PendingLLM:
            raise
        except Exception as e:
            self._note(f"claude propose failed ({type(e).__name__}); used rule-based plan")
            return self.fb.propose(scan)
        sizes = {s["segment"]: s["n"] for s in scan}
        good = []
        for h in raw:
            iss = guardrails.check_hypothesis(h)
            if sizes.get(h.get("segment"), 0) < MIN_SEGMENT_SIZE:
                iss.append("segment missing from scan or too small")
            if iss:
                self._note(f"dropped {h.get('id')}: {iss}")
            else:
                h.setdefault("primary_angle", "familiar_place")
                good.append(h)
        if not good:
            self._note("no valid hypotheses from claude; used rule-based plan")
            return self.fb.propose(scan)
        return good

    def write_copy(self, hyp: dict) -> list:
        hid = hyp["id"]
        if hid not in self._copy_cache:
            prompt = ("Write 3 push-notification variants for this hypothesis as "
                      '{"variants":[{"angle","title","body"}]}. Body <= 110 chars once placeholders are filled. '
                      "Use only these Braze Liquid placeholders: {{${first_name}}}, "
                      "{{custom_attribute.${fav_restaurant}}}, {{custom_attribute.${rec_restaurant}}}, "
                      "{{custom_attribute.${top_cuisine}}}. Write the offer depth as the token {bonus} immediately followed by % "
                      "(for example 'extra {bonus}% back'); code fills it per arm. No urgency tricks, no 'free', no dollar amounts.\n"
                      + json.dumps(hyp))
            try:
                self._copy_cache[hid] = _json_from(self.t(SYSTEM, prompt, key=f"copy_{hid}"))["variants"]
            except PendingLLM:
                raise
            except Exception as e:
                self._note(f"claude copy failed ({type(e).__name__}); used templates")
                self._copy_cache[hid] = None
        vs = self._copy_cache[hid]
        if vs is None:
            return self.fb.write_copy(hyp)
        b = int(hyp["action"]["bonus_pct"])
        return [{"angle": v.get("angle", "?"), "title": v["title"].replace("{bonus}", str(b)),
                 "body": v["body"].replace("{bonus}", str(b)), "segment": hyp["segment"]} for v in vs]

    def judge_copy(self, variant: dict, bonus_pct: float) -> dict:
        hard = guardrails.check_copy(self._fill(variant["body"]), bonus_pct, "push", variant["title"])
        if hard or not self.llm_judge:
            return {"pass": not hard, "issues": hard, "judge": "rules"}
        prompt = ('Score this push copy 1-5 on clarity, offer_accuracy, tone (warm, not pushy). '
                  'Reply {"clarity":n,"offer_accuracy":n,"tone":n,"issues":[...]}.\n' + json.dumps(variant))
        try:
            j = _json_from(self.t(SYSTEM, prompt, key=f"judge_{abs(hash(variant['body'])) % 10**6}"))
            return {"pass": min(j["clarity"], j["offer_accuracy"], j["tone"]) >= 4,
                    "issues": j.get("issues", []), "scores": j, "judge": "claude"}
        except PendingLLM:
            raise
        except Exception as e:
            self._note(f"claude judge failed ({type(e).__name__}); rules-only")
            return {"pass": True, "issues": [], "judge": "rules"}

    @staticmethod
    def _fill(body: str) -> str:
        """Pad placeholders to realistic worst-case length before length and rule checks."""
        return (body.replace("{{${first_name}}}", "Alexandria")
                .replace("{{custom_attribute.${fav_restaurant}}}", "x" * 26)
                .replace("{{custom_attribute.${rec_restaurant}}}", "x" * 26)
                .replace("{{custom_attribute.${top_cuisine}}}", "Mediterranean"))

    def followup(self, results: list) -> list:
        slim = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in (
            "hypothesis_id", "segment", "bonus_pct", "n_treated", "n_control", "lift_abs", "lift_ci_low", "lift_ci_high",
            "mde_abs_80pct_power", "incr_spend_per_reward_usd", "incr_spend_per_reward_usd_optimistic", "decision",
            "decision_reason")} for r in results]
        prompt = ("Round-1 experiment results (30-day visit-rate lift vs holdout; each row states the bonus_pct that was tested). Decide what to test in "
                  "round 2. Return {\"hypotheses\":[...]} using the same schema as before plus \"arms\": a list of offer "
                  f"depths drawn from {sorted(ALLOWED_DEPTHS)} to run against a holdout. Max 2 hypotheses, ids H5, H6. "
                  "Say in the rationale what the round-1 numbers do and do not show. Be explicit about power: if an "
                  "experiment could not detect the expected effect, say so rather than reading noise as signal.\n" + json.dumps(slim))
        try:
            raw = _json_from(self.t(SYSTEM, prompt, key="followup"))["hypotheses"]
        except PendingLLM:
            raise
        except Exception as e:
            self._note(f"claude followup failed ({type(e).__name__}); used rule-based follow-up")
            return self.fb.followup(results)
        good = []
        for h in raw[:2]:
            iss = guardrails.check_hypothesis(h)
            if iss:
                self._note(f"dropped followup {h.get('id')}: {iss}")
            else:
                h.setdefault("primary_angle", "familiar_place"); good.append(h)
        return good or self.fb.followup(results)

    def readout(self, ctx: dict) -> str:
        prompt = ("Write the final results readout as plain-English markdown for a non-technical hiring manager. "
                  "Sections: What we tested; What we found (one line per experiment with the lift and its 95% interval); "
                  "What we can and cannot conclude (power!); Recommendation for the next step. Use only the numbers below, "
                  "quote them accurately, and do not claim effects the intervals do not support. Under 450 words. "
                  "Reply with the markdown only.\n" + json.dumps(ctx))
        try:
            return self.t(SYSTEM, prompt, key="readout")
        except PendingLLM:
            raise
        except Exception as e:
            self._note(f"claude readout failed ({type(e).__name__}); used templated readout")
            return self.fb.readout(ctx)


def make_planner(log: list, mode: str = "auto"):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if mode == "handoff":
        return ClaudePlanner(FileHandoffTransport(), log=log,
                             label="Claude via file handoff (responses authored in a Claude chat session; not a live API call)")
    if mode == "claude" or (mode == "auto" and key):
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        return ClaudePlanner(anthropic_transport(key, model), log=log, llm_judge=True)
    return RuleBasedPlanner()
