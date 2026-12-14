# Dining LTV Copilot

Full documentation: [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md). Interactive demo source: `demo/`.

## Goal

Show, with a working prototype, how an AI-assisted growth loop for a restaurant-rewards app can work: find diners who are drifting away, have Claude propose win-back ideas, check them against safety rules, test them against a holdout group, and report honestly what worked. Built as a portfolio piece for an AI and automation growth role.

Everything runs on **synthetic data** (60,000 made-up diners, 605,480 visits). A hidden "answer key" lets us check whether the system finds the truth.

## What happens when you run it

1. **Data:** generates the diners, restaurants and visits (`data/` has CSV copies).
2. **Scoring:** a model estimates each diner's chance of not returning within 45 days.
3. **Grouping:** fixed rules sort diners into four groups: lapsing regulars, new one-time diners, long-lapsed diners, loyal active diners.
4. **Claude plans (round 1):** reads the group statistics and writes hypotheses, each with an offer, a reason citing the numbers, an expected lift and a stop rule. It also writes three push-message variants per hypothesis.
5. **Guardrails:** code (not Claude) checks consent, message frequency, offer size (5/10/20% only), banned wording and a budget cap. Anything failing is dropped.
6. **Approval:** a recorded approval step. In demo mode it auto-approves and the record says so.
7. **Experiments:** diners are randomly split into offer and holdout groups; outcomes are simulated from the hidden truth; statistics compare the groups.
8. **Claude plans (round 2):** reads the round-1 results and decides what to test next, including how to split the offers given sample sizes.
9. **Claude writes the readout:** plain-English findings, limits and a recommendation, saved to `outputs/readout.md`.
10. **Mock Braze payloads:** shows what would be sent. Nothing is actually sent.

## How to operate it

```bash
pip install -r requirements.txt
python run_pipeline.py --planner rules     # whole loop with fixed rules, no Claude, ~12 s
python run_pipeline.py --planner handoff   # Claude-written plan via files (see below)
ANTHROPIC_API_KEY=sk-... python run_pipeline.py --planner claude   # live Claude API
python validate_detector.py                # 300x repeat test of the experiment statistics, ~45 s
python make_charts.py                      # charts into outputs/
python -m pytest -q tests                  # 12 tests
```

**Three planner modes**
- `rules`: a fixed-rule stand-in. No AI. Always works offline.
- `claude`: calls the Anthropic Messages API with your key. **Untested live in this build;** only unit-tested with fake responses.
- `handoff`: no key needed. The program writes each question to `llm/requests/` and stops. A person or a Claude chat writes the answer into `llm/responses/`, then you rerun. The files already in `llm/` are the Claude-written answers from the run reported below, so rerunning `--planner handoff` reproduces it exactly. Delete `llm/responses/` to start fresh.

**Where to look afterwards**
- `outputs/readout.md`: the plain-English findings.
- `outputs/experiment_results.csv`: every number. `outputs/chart_experiment_forest.png`: estimates against the hidden truth.
- `outputs/agent_log.json`: every decision, guardrail result and approval.
- `outputs/braze_payload_samples.json`: example Braze-shaped messages.
- `llm/`: every question asked of Claude and every answer, as an audit trail.

## Results (seed 7, handoff run)

- **Lapse model:** validation AUC 0.863 on a later time window, vs 0.835 for "just use recency". A real but modest gain.
- **Claude's plan:** tested lapsing regulars at 10%, new one-time diners at 20%, long-lapsed diners at 10%. It skipped loyal active diners, since their lapse risk is only 0.13 and most would come anyway. Round 2 tested 10% on new diners and 5% / 10% on long-lapsed diners.
- **Findings:** the only clear effect is new one-time diners at 20% (+12.0 points, interval +6.0 to +17.9), and it costs too much per return at the placeholder threshold. Everything else is inconclusive, with the long-lapsed result bounded at roughly 2 points or less. Full wording in `outputs/readout.md`.
- **Against the hidden truth:** 5 of 6 intervals contain the true lift. The miss is H2, where the true lift (5.8 points) sits just under the lower bound (6.0). With 95% intervals one miss in six is not unusual, and the 300-run check below shows coverage near 96%.
- **Can the statistics be trusted?** `validate_detector.py` (run at 20% offers): false-positive rate 3 to 6% with no effect present; interval coverage 96 to 97%. Power at the sample sizes used is only 36 to 46%, so many real effects go undetected. That weakness is stated in the readout.

## Honest limits

- **Synthetic data.** Says nothing about any real company's customers. Effect sizes are my assumptions.
- **Claude's plan was not written blind.** The same chat session that wrote the simulator also wrote the planning answers, so Claude knew how the hidden truth was built. I limited each answer to the numbers in its request, but a live API run on data Claude did not generate is the real test.
- **The handoff mode is not live.** Responses were authored in a chat session, not by an API call from the code.
- **Copy quality is not measured.** The simulator models offer depth and targeting, not wording.
- **Approval is auto in demo mode.** `--approve manual` stops after writing a pending request.
- **Braze payloads are mocks.** Verify field names and limits against current Braze docs.
- **The return threshold is a placeholder:** `MIN_INCR_SPEND_PER_REWARD_USD = 2.5` (roughly a 40% contribution margin). Spend is gross dining spend, not company revenue.

## Taking this to production

1. Swap sqlite for Snowflake; the feature SQL ports with small edits.
2. Replace the simulator with real sends through Braze, holdouts enforced at the audience level, exposure logged to the warehouse.
3. Keep human approval for anything that spends money.
4. Fix power first: longer windows, larger holdouts, variance reduction, and a pre-set minimum detectable effect.

## Files

`copilot/` holds the code: `datagen.py` (synthetic world), `features.py` (SQL features), `model.py` (lapse model), `planner.py` (rules, live Claude and handoff planners), `guardrails.py`, `experiment.py` (design, simulation, statistics), `braze.py`, `agent.py` (the loop).
