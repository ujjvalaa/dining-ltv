"""Central configuration. Every threshold the agent and guardrails use lives here."""
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

SEED = 7

# Synthetic data window. DATA_END is "today" for targeting purposes.
DATA_START = date(2025, 1, 1)
DATA_END = date(2026, 11, 15)

# Model snapshots (time-split: train earlier, validate later, then score the latest).
TRAIN_SNAPSHOT = date(2026, 8, 31)
VALID_SNAPSHOT = date(2026, 9, 30)
SCORE_SNAPSHOT = DATA_END
LAPSE_HORIZON_DAYS = 45      # label: no visit in the next 45 days
OUTCOME_WINDOW_DAYS = 30     # experiment outcome window

# Guardrails
MAX_BONUS_PCT = 20           # never offer more than 20% extra back
FREQ_CAP_7D = 2              # skip users already contacted twice in the last 7 days
EXPERIMENT_BUDGET_USD = 15000 # max projected reward cost per experiment arm set
HOLDOUT_SHARE = 0.25         # control share inside each experiment
MIN_SEGMENT_SIZE = 300
PUSH_MAX_CHARS = 110
ALLOWED_ACTIONS = {"bonus_rewards"}
ALLOWED_DEPTHS = {5, 10, 20}   # offer depths the simulator and policy support
ALLOWED_CHANNELS = {"push", "email"}

# Decision rule (ASSUMPTION, replace with real unit economics): gross dining spend we need per $1 of reward
# cost. 2.5 is roughly a 40% contribution margin on incremental spend (breakeven = 1 / margin).
MIN_INCR_SPEND_PER_REWARD_USD = 2.5
ALPHA = 0.05
