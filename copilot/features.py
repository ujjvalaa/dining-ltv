"""Feature building in SQL (sqlite stands in for Snowflake; the SQL is portable with minor changes)."""
import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

FEATURE_SQL = """
WITH v AS (
  SELECT v.user_id, v.visit_date, v.spend, v.restaurant_id, r.cuisine
  FROM visits v JOIN restaurants r USING (restaurant_id)
  WHERE v.visit_date <= :snap
)
SELECT
  u.user_id,
  CAST(julianday(:snap) - julianday(MAX(v.visit_date)) AS INT) AS recency_days,
  CAST(julianday(:snap) - julianday(u.signup_date) AS INT)     AS tenure_days,
  COUNT(*)                                                     AS visits_total,
  SUM(CASE WHEN julianday(:snap) - julianday(v.visit_date) <  30 THEN 1 ELSE 0 END) AS visits_30d,
  SUM(CASE WHEN julianday(:snap) - julianday(v.visit_date) <  90 THEN 1 ELSE 0 END) AS visits_90d,
  SUM(CASE WHEN julianday(:snap) - julianday(v.visit_date) < 180 THEN 1 ELSE 0 END) AS visits_180d,
  AVG(v.spend)                                                 AS avg_spend,
  SUM(CASE WHEN julianday(:snap) - julianday(v.visit_date) < 90 THEN v.spend ELSE 0 END) AS spend_90d,
  COUNT(DISTINCT v.restaurant_id)                              AS distinct_restaurants,
  COUNT(DISTINCT v.cuisine)                                    AS distinct_cuisines,
  (julianday(MAX(v.visit_date)) - julianday(MIN(v.visit_date))) / NULLIF(COUNT(*) - 1, 0) AS mean_gap_days
FROM users u JOIN v ON v.user_id = u.user_id
WHERE u.signup_date <= :snap
GROUP BY u.user_id
"""

TOP_CUISINE_SQL = """
SELECT user_id, cuisine AS top_cuisine, 1.0 * n / total AS top_cuisine_share FROM (
  SELECT user_id, cuisine, COUNT(*) AS n,
         SUM(COUNT(*)) OVER (PARTITION BY user_id) AS total,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY COUNT(*) DESC, cuisine) AS rn
  FROM (SELECT v.user_id, r.cuisine FROM visits v JOIN restaurants r USING (restaurant_id)
        WHERE v.visit_date <= :snap)
  GROUP BY user_id, cuisine
) WHERE rn = 1
"""

FAV_REST_SQL = """
SELECT user_id, restaurant_id AS fav_restaurant_id FROM (
  SELECT user_id, restaurant_id, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY COUNT(*) DESC, MAX(visit_date) DESC) rn
  FROM visits WHERE visit_date <= :snap GROUP BY user_id, restaurant_id
) WHERE rn = 1
"""

MODEL_FEATURES = [
    "recency_days", "tenure_days", "visits_total", "visits_30d", "visits_90d", "visits_180d",
    "avg_spend", "spend_90d", "distinct_restaurants", "distinct_cuisines",
    "mean_gap_days", "overdue_ratio", "top_cuisine_share", "visit_rate_per_30d",
]


def make_db(users, rest, visits) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    u = users.copy(); u["signup_date"] = u.signup_date.astype(str)
    v = visits.copy(); v["visit_date"] = v.visit_date.astype(str)
    u.to_sql("users", con, index=False)
    rest.to_sql("restaurants", con, index=False)
    v.to_sql("visits", con, index=False)
    con.execute("CREATE INDEX ix_v ON visits(user_id, visit_date)")
    return con


def build_features(con: sqlite3.Connection, snapshot: date) -> pd.DataFrame:
    p = {"snap": snapshot.isoformat()}
    f = pd.read_sql_query(FEATURE_SQL, con, params=p)
    f = f.merge(pd.read_sql_query(TOP_CUISINE_SQL, con, params=p), on="user_id", how="left")
    f = f.merge(pd.read_sql_query(FAV_REST_SQL, con, params=p), on="user_id", how="left")
    # a one-visit user has no gap yet: assume the population median so "overdue" is defined
    med_gap = float(f.mean_gap_days.median())
    f["mean_gap_days"] = f.mean_gap_days.fillna(med_gap)
    f["overdue_ratio"] = f.recency_days / f.mean_gap_days.clip(lower=1.0)
    f["visit_rate_per_30d"] = f.visits_total / (f.tenure_days.clip(lower=30) / 30.0)
    users = pd.read_sql_query("SELECT user_id, first_name, city, push_opt_in, email_opt_in, contacts_last_7d FROM users", con)
    users[["push_opt_in", "email_opt_in"]] = users[["push_opt_in", "email_opt_in"]].astype(bool)
    return f.merge(users, on="user_id", how="left")


def lapse_labels(visits: pd.DataFrame, feats: pd.DataFrame, snapshot: date, horizon: int) -> np.ndarray:
    end = snapshot + timedelta(days=horizon)
    w = visits[(visits.visit_date > snapshot) & (visits.visit_date <= end)]
    returned = set(w.user_id.unique())
    return (~feats.user_id.isin(returned)).astype(int).to_numpy()
