# Dining LTV Copilot

**A small working system that shows how AI can help a restaurant-rewards app win back customers who are drifting away, safely and with honest measurement.**

Everything here runs on **made-up (synthetic) data**: 60,000 pretend diners and about 605,000 visits. No real company or customer is involved.

> New here? Read "The idea in one minute", then jump to "Try it yourself".

---

## The idea in one minute

A restaurant-rewards app wants diners to keep coming back. Some diners are slipping away. The question is: **who is slipping, what offer might bring them back, and did the offer really work?**

This project answers each part:

| Question | What the project does |
|---|---|
| Who is slipping away? | A model gives every diner a score for how likely they are to stop visiting in the next 45 days. |
| What kind of diner are they? | Diners are sorted into four groups (see below). |
| What offer should we try? | Claude proposes an offer for each group, explains why, and writes the messages. |
| Is the offer safe to send? | Code (not Claude) checks consent, message limits, offer size and wording. Anything that fails is dropped. |
| Did it work? | Some diners get the offer and a similar group does not (the **holdout**). We compare the two groups. |
| Was it worth the money? | We compare the extra spending the offer brought in with what the bonus cost. |

The four groups:
- **New one-time diners:** came once and haven't returned.
- **Lapsing regulars:** used to visit often, now slipping.
- **Long-lapsed diners:** haven't visited for a long time.
- **Loyal active diners:** visit often and are not at risk.

---

## What happens, step by step

1. **Make the data.** Creates the diners, restaurants and visits (copies are in `data/`).
2. **Score each diner.** Estimates the chance each one stops visiting.
3. **Sort into groups.** Fixed rules assign each diner to one of the four groups.
4. **Claude proposes ideas (round 1).** For each group: an offer, the reasoning from the numbers, an expected result, a stop rule, and three message drafts.
5. **Safety checks.** Rules in code reject unsafe ideas: no consent, too many messages, bonus above 20%, pushy wording, over budget.
6. **Approval.** A recorded approval step. In demo mode it approves automatically, and the record says so.
7. **Run the test.** Diners are randomly split into an offer group and a holdout group. The outcomes are simulated, using a hidden "answer key" the system never sees.
8. **Claude plans round 2.** It reads the round-1 results and decides what to test next.
9. **Write the readout.** A plain-English summary in `outputs/readout.md`.
10. **Show what would be sent.** Example messages in the format of Braze (a marketing-messaging tool). **Nothing is actually sent.**

---

## Try it yourself

You need Python 3.10 or newer. Open a terminal in the project folder.

**Install once**
```
pip install -r requirements.txt
```

**Run the whole thing (about 12 seconds, no AI key needed)**

| Windows | Mac / Linux |
|---|---|
| `py run_pipeline.py --planner rules` | `python run_pipeline.py --planner rules` |

Then open the `outputs/` folder. Start with **`readout.md`**.

**Other commands** (use `py` instead of `python` on Windows)

| Command | What it does |
|---|---|
| `python make_charts.py` | Saves two charts into `outputs/`. It prints nothing; check the folder. |
| `python validate_detector.py` | Repeats the experiment 300 times to check the statistics are trustworthy (about 45 seconds). |
| `python -m pytest -q tests` | Runs the 12 automatic checks. All should pass. |

### Three ways to get the plan

| Mode | What it means |
|---|---|
| `--planner rules` | Fixed built-in rules, no AI. Works offline. Start here. |
| `--planner handoff` | The program writes each question to `llm/requests/` and pauses. A Claude chat writes the answer into `llm/responses/`, and you re-run. The saved answers in `llm/` reproduce the results reported below exactly. |
| `--planner claude` | Calls the Claude API live. Needs your own `ANTHROPIC_API_KEY`. **Not yet tested live;** only tested with fake responses. |

**Where to look afterwards (in `outputs/`)**
- `readout.md`: the findings in plain English.
- `experiment_results.csv`: every test result as a table.
- `chart_experiment_forest.png`: each estimate next to the hidden truth.
- `chart_lapse_calibration.png`: do predicted risks match what happened?
- `agent_log.json`: every decision, safety result and approval.
- `braze_payload_samples.json`: example messages (mock).

Full details and a glossary are in [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md).

---

## What it found (seed 7, handoff run)

- **The drift model works, modestly.** It ranked diners better than "just look at how long since their last visit" (accuracy score 0.863 vs 0.835) on a later time window.
- **Claude's plan:** test lapsing regulars at 10%, new one-time diners at 20%, long-lapsed diners at 10%. It skipped loyal diners, who would mostly come back anyway.
- **One clear effect:** a 20% bonus on new one-time diners brought about 12 extra returning diners per 100 (range 6 to 18). At the placeholder cost threshold it was still too expensive per return.
- **Everything else was inconclusive.** The tests did not have enough diners to be sure. The report says so rather than overstating.
- **Checked against the hidden truth:** 5 of 6 estimates contained the true effect, as expected for 95% ranges.
- **Can the statistics be trusted?** Yes for false alarms (3 to 6%, near the 5% target). But the tests only had 36 to 46% chance of catching a real effect at the sizes used, so real effects can be missed. This weakness is stated in the readout.

---

## Honest limits

- **Synthetic data.** It says nothing about any real company's customers. The effect sizes are my assumptions.
- **Claude's plan wasn't written blind.** The same chat that built the simulator wrote the planning answers, so it knew how the hidden truth was built. A live API run on data Claude did not create is the real test.
- **Handoff mode isn't a live API call.** The answers were written in a chat and saved as files.
- **Message wording isn't measured.** The simulator models offer size and targeting, not copy quality.
- **Approval is automatic in demo mode.** Use `--approve manual` to make it stop and wait.
- **Braze payloads are mock-ups.** Field names and limits should be checked against Braze's current docs.
- **The cost threshold is a placeholder:** extra spending of at least $2.50 per bonus dollar (about a 40% margin). A real company would supply its own figure.

---

## Taking this to production

1. Swap the local database for Snowflake. The feature queries port with small edits.
2. Replace the simulator with real sends through Braze, with the holdout enforced at the audience level and exposure logged to the warehouse.
3. Keep a human approving anything that spends money.
4. Fix test power first: longer windows, bigger holdouts, and a minimum effect size agreed in advance.

---

## Project map

- `run_pipeline.py`: runs the whole loop.
- `copilot/`: the code.
  - `datagen.py` makes the fake world.
  - `features.py` builds per-diner facts with SQL.
  - `model.py` scores drift risk.
  - `planner.py` holds the rules, live-Claude and handoff planners.
  - `guardrails.py` holds the safety checks.
  - `experiment.py` designs, simulates and analyses tests.
  - `braze.py` builds the mock messages.
  - `agent.py` ties the loop together.
- `data/`: the four CSV files (diners, restaurants, visits, hidden truth).
- `llm/`: every question asked of Claude and every answer (audit trail).
- `outputs/`: results, charts and the readout.
- `demo/`: source for the interactive demo page.
- `docs/`: full documentation.
- `tests/`: automatic checks.
