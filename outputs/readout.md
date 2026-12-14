<!-- planner: Claude via file handoff (responses authored in a Claude chat session; not a live API call) with rule-based fallback -->
# Experiment readout

## What we tested

Four groups of diners in a synthetic restaurant-rewards app, each offered a one-time bonus on their next meal, always against a holdout that got nothing. Round 1 tested one offer per group. Round 2 followed up on the two groups where the evidence was most worth chasing, using cheaper offers.

## What we found

Lifts are the change in the share of diners who visited within 30 days. Round 2 intervals are widened to account for testing more than one offer.

- **Lapsing regulars, 10% back:** +3.2 points (95% interval -0.5 to +6.9). Not clearly different from zero. Returns were 0.52 of incremental spend per reward dollar, and even the optimistic end (2.24) misses our 2.5 placeholder threshold, so the rule stopped this one.
- **New one-time diners, 20% back:** +12.0 points (+6.0 to +17.9). The only clear effect in the whole study. Returns were 1.88 per reward dollar, below 2.5, so the offer works but costs too much.
- **New one-time diners, 10% back (round 2):** +4.9 points (-1.4 to +11.2). Too uncertain to say whether the cheaper offer holds the lift.
- **Long-lapsed diners, 10% back:** +0.6 points (-0.6 to +1.7).
- **Long-lapsed diners, 5% back (round 2):** +0.5 points (-0.9 to +1.9).
- **Long-lapsed diners, 10% back (round 2):** +0.8 points (-0.7 to +2.2).

## What we can and cannot conclude

- New diners respond to a second-visit bonus. That is the one finding we can stand behind.
- For long-lapsed diners the large test was well powered. It rules out a lift much above 2 points; it does not show the lift is zero.
- Small groups limit what we can learn. The new-diner test had about 280 diners in the holdout, so it could only reliably detect lifts above roughly 9 points. The 10% result is inconclusive for that reason, not because the offer failed.
- The testing machinery itself held up in a 300-run check: false alarms 3 to 6% of the time, intervals covering the true value about 96% of the time. At these sample sizes it detects real effects only about 36 to 46% of the time.
- The data is synthetic and the 2.5 return threshold is a placeholder, so none of this says anything about real diners.

## Recommendation

1. Re-run the new-diner test at 10% for longer, collecting about 500 diners per arm, before deciding on offer depth.
2. Stop spending on deeper offers for long-lapsed diners. Try a cheaper channel such as email, or target only those lapsed more recently.
3. Do not retest lapsing regulars until the return threshold is set from real unit economics.
4. Plan every future test around the smallest lift worth detecting, and size the holdout to match.

*Written by Claude in a chat session via a file handoff, using only the numbers in this run's request. Not a live API call.*

