"""Braze-shaped payloads, MOCK-SENT ONLY. Nothing here calls Braze.

Shapes follow Braze's REST API as I know it (/users/track attributes, /campaigns/trigger/send
with trigger_properties). Verify batch limits and field names against current Braze docs before
pointing this at a real workspace.
"""
import numpy as np
import pandas as pd

BATCH = 50


def _lookup(rest: pd.DataFrame):
    rest = rest.sort_values("popularity", ascending=False)
    top = {k: g.restaurant_id.tolist() for k, g in rest.groupby(["city", "cuisine"])}
    city_top = {k: g.restaurant_id.tolist() for k, g in rest.groupby("city")}
    return top, city_top, rest.set_index("restaurant_id").name.to_dict()


def build_payloads(treated: pd.DataFrame, rest: pd.DataFrame, hyp: dict, copy_by_arm: dict, rng):
    top, city_top, names = _lookup(rest)

    def rec(city, cuisine, fav):
        for rid in top.get((city, cuisine), []) + city_top.get(city, []):
            if rid != fav:
                return names[rid]
        return names[fav]

    attrs, trig = [], []
    for r in treated.itertuples():
        bp = int(r.arm.replace("bonus", ""))
        a = rng.choice([c["angle"] for c in copy_by_arm[bp]])
        attrs.append({"external_id": str(r.user_id), "top_cuisine": r.top_cuisine,
                      "fav_restaurant": names[int(r.fav_restaurant_id)],
                      "rec_restaurant": rec(r.city, r.top_cuisine, int(r.fav_restaurant_id)),
                      "bonus_pct": int(r.arm.replace("bonus", "")), "experiment_id": hyp["id"],
                      "experiment_arm": r.arm})
        trig.append({"external_user_id": str(r.user_id), "trigger_properties": {"copy_angle": a, "channel": r.channel}})
    chunks = lambda xs: [xs[i:i + BATCH] for i in range(0, len(xs), BATCH)]
    track_calls = [{"mock_send": True, "endpoint": "POST /users/track", "payload": {"attributes": c}} for c in chunks(attrs)]
    send_calls = [{"mock_send": True, "endpoint": "POST /campaigns/trigger/send",
                   "payload": {"campaign_id": f"SIM-{hyp['id']}", "broadcast": False, "recipients": c}} for c in chunks(trig)]
    return {"track_calls": len(track_calls), "send_calls": len(send_calls), "users": len(attrs),
            "sample": [track_calls[0], send_calls[0]] if track_calls else []}
