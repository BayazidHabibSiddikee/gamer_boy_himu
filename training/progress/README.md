# Forecasting score progress

The private [Kaggle CPU experiment](https://www.kaggle.com/code/bayazidhs/gga-progress-forecast-v1)
uses the 32 recordings from [Sustain V1](https://www.kaggle.com/code/bayazidhs/gga-paired-sustain-check-v1).
It asks whether an agent could tell when its current approach is unlikely
to raise the best score over the next 15 seconds.

## Decision

Keep the forecast out of the agent. Kaggle completed the [first run](forecast-report.json)
with 624 usable intervals, including 172 with a new best score. All 32 sessions
had both outcomes. The average within-session AUC was 0.48378 for the
model and 0.48374 for motion. Neither showed reliable discrimination.
Motion alone ranged from 0.247 on Pulsegrid to 0.779 on Canvas TD. A rule
that treats activity as progress could therefore penalize a successful tactic.

## Method

Each 600-second recording supplies up to 20 separate 30-second intervals.
The first half supplies changes between sparse grayscale images, action
diversity, repeated actions and fractions of decisions spent in different
control modes. The label compares the last available best score in each
half. Scores, seeds, game identity and policy names are excluded from the
inputs. Intervals with insufficient frames, missing score readings, large
gaps at the boundaries or a falling best score are skipped.

For each game the script trains a logistic regression on the other seven,
using only those games to fit the feature scaling. Each training game has
equal total weight. Each evaluation compares intervals from the same
recording. AUC measures how often a scoring interval ranks above one with
no new best score, with ties receiving half credit. Random ranking averages
0.5. The comparison uses mean pixel change alone on the same intervals.
We average within each game and then across games. Runs containing only
one outcome cannot provide an AUC and are counted separately.

The final weights in Kaggle Output use all eight games. The reported
metrics come from the eight separate fits that excluded the game being
scored. A failure to set a new best may also reflect a score cap, a slow
objective or recovery after a restart. This comparison cannot show that
interrupting the current tactic would help. That requires paired gameplay.

The script runs on Kaggle with the sustain output attached and internet
disabled. It writes `forecast-report.json` and `forecast-weights.json`.
