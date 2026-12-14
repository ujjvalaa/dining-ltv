"""Synthetic dining-app data with a hidden ground truth.

The agent and the model only ever see `users`, `restaurants` and `visits`.
The `truth` table (latent visit rate, churn state, responsiveness to nudges) is used
only by the experiment simulator to produce outcomes, so we can check whether the
system recovers real effects instead of grading itself.
"""
from datetime import timedelta

import numpy as np
import pandas as pd

from .config import DATA_END, DATA_START, SEED

CITIES = ["New York", "Washington DC", "Chicago", "Los Angeles", "Miami", "Austin"]
CITY_P = [0.22, 0.16, 0.17, 0.18, 0.14, 0.13]
CUISINES = ["Italian", "Japanese", "Mexican", "American", "Steakhouse",
            "Seafood", "Mediterranean", "Thai", "Indian", "Pizza"]
TIER_CHECK = {1: 28, 2: 48, 3: 85, 4: 150}
FIRST_NAMES = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie",
               "Avery", "Quinn", "Priya", "Maya", "Diego", "Lena", "Omar", "Chen",
               "Nora", "Ravi", "Sofia", "Theo"]
DEAD_RATE_MULT = 0.04   # a churned user still visits ~4% as often as before


def generate(n_users: int = 60000, n_restaurants: int = 600, seed: int = SEED):
    rng = np.random.default_rng(seed)
    total_days = (DATA_END - DATA_START).days

    # ---- restaurants
    rest = pd.DataFrame({
        "restaurant_id": np.arange(n_restaurants),
        "city": rng.choice(CITIES, n_restaurants, p=CITY_P),
        "cuisine": rng.choice(CUISINES, n_restaurants),
        "price_tier": rng.choice([1, 2, 3, 4], n_restaurants, p=[0.25, 0.40, 0.25, 0.10]),
    })
    rest["popularity"] = rng.pareto(2.0, n_restaurants) + 1.0
    rest["name"] = [f"{c} House #{i}" for i, c in zip(rest.restaurant_id, rest.cuisine)]

    # ---- users (observable)
    signup_off = (rng.beta(1.0, 1.3, n_users) * (total_days - 5)).astype(int)
    users = pd.DataFrame({
        "user_id": np.arange(n_users),
        "first_name": rng.choice(FIRST_NAMES, n_users),
        "city": rng.choice(CITIES, n_users, p=CITY_P),
        "pref_cuisine": rng.choice(CUISINES, n_users),
        "signup_date": [DATA_START + timedelta(days=int(o)) for o in signup_off],
        "push_opt_in": rng.random(n_users) < 0.62,
        "email_opt_in": rng.random(n_users) < 0.80,
        "contacts_last_7d": rng.poisson(0.6, n_users),
    })

    # ---- hidden truth
    lam = np.clip(rng.lognormal(np.log(0.9), 0.65, n_users), 0.15, 8.0)   # visits / month while active
    mean_life = 240.0 * lam ** 0.3                                         # frequent diners are stickier
    life = rng.exponential(mean_life)
    life[rng.random(n_users) < 0.25] = np.inf                              # 25% never churn
    since_signup = total_days - signup_off
    churned = life < since_signup
    active_days = np.minimum(life, since_signup)
    dead_days = np.where(churned, since_signup - life, 0.0)
    resp = rng.beta(2, 3, n_users) * 2.0 * np.where(users.push_opt_in, 1.15, 1.0)
    truth = pd.DataFrame({
        "user_id": users.user_id, "lam": lam, "churned": churned,
        "dormant_days": dead_days, "responsiveness": resp,
    })

    # ---- visits: first visit on signup day, then active-period and dead-period visits
    n_extra_active = rng.poisson(lam * active_days / 30.0)
    n_dead = rng.poisson(DEAD_RATE_MULT * lam * dead_days / 30.0)
    uid_first = np.arange(n_users)
    day_first = signup_off

    uid_a = np.repeat(np.arange(n_users), n_extra_active)
    day_a = signup_off[uid_a] + rng.random(len(uid_a)) * active_days[uid_a]
    uid_d = np.repeat(np.arange(n_users), n_dead)
    day_d = signup_off[uid_d] + active_days[uid_d] + rng.random(len(uid_d)) * dead_days[uid_d]

    v_uid = np.concatenate([uid_first, uid_a, uid_d])
    v_day = np.concatenate([day_first, day_a, day_d]).astype(int)
    v_day = np.minimum(v_day, total_days)
    visits = pd.DataFrame({"user_id": v_uid, "day": v_day}).sort_values(["user_id", "day"]).reset_index(drop=True)

    # restaurant choice: 55% user's preferred cuisine in home city, otherwise any in home city
    u_city = users.city.to_numpy()[visits.user_id]
    u_pref = users.pref_cuisine.to_numpy()[visits.user_id]
    pick_pref = rng.random(len(visits)) < 0.55
    rid = np.full(len(visits), -1)
    for city in CITIES:
        in_city = rest[rest.city == city]
        w_city = in_city.popularity / in_city.popularity.sum()
        m_city = (u_city == city)
        # general pick
        sel = m_city & ~pick_pref
        rid[sel] = rng.choice(in_city.restaurant_id.to_numpy(), sel.sum(), p=w_city.to_numpy())
        for cu in CUISINES:
            cell = in_city[in_city.cuisine == cu]
            sel = m_city & pick_pref & (u_pref == cu)
            if sel.sum() == 0:
                continue
            pool = cell if len(cell) else in_city
            w = pool.popularity / pool.popularity.sum()
            rid[sel] = rng.choice(pool.restaurant_id.to_numpy(), sel.sum(), p=w.to_numpy())
    visits["restaurant_id"] = rid

    tier = rest.set_index("restaurant_id").price_tier.reindex(rid).to_numpy()
    party = 1 + rng.poisson(1.2, len(visits))
    base = np.vectorize(TIER_CHECK.get)(tier)
    visits["spend"] = np.round(base * (0.6 + 0.4 * party) * rng.lognormal(0, 0.25, len(visits)), 2)
    visits["reward_earned"] = np.round(visits.spend * 0.20, 2)
    visits["visit_date"] = [DATA_START + timedelta(days=int(d)) for d in visits.day]
    visits = visits.drop(columns="day")
    return users, rest, visits, truth
