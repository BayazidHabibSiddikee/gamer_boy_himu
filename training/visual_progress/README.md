# Recognizing recent score gains from screenshots

**Keep the detector out of the competition entry.** It beat raw motion on four of eight Sustain games and three of seven measurable Gym games. Its small average advantage on Gym also fell short of a baseline that simply ranks earlier intervals higher.

The [private Kaggle CPU run](https://www.kaggle.com/code/bayazidhs/gga-visual-progress-v1) saved the fitted weights in `progress-detector.json`. The [evaluation report](detector-report.json) includes per-game counts and results.

| Evaluation | Intervals | Gains | Games ranked | Detector AUC | Motion AUC | Earlier first AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sustain, one game held out per fold | 5,116 | 598 | 8 | 0.596 | 0.690 | 0.487 |
| Game Gym, separate recordings | 395 | 211 | 7 | 0.649 | 0.644 | 0.732 |

## What the experiment measures

The label records whether the best score increased across the last three transitions in a ten-view window. Each endpoint uses the preceding action receipt to avoid looking ahead. Windows share history and reset after a gap over two seconds. A logistic regression uses 28 features from grayscale screenshots, including motion, persistent changes and novelty. Scores, controls, game IDs and timestamps are excluded from the feature vector.

Each fold fits its own weighted scaler and classifier on the other seven games from 32 ten-minute Sustain recordings. The final fit uses all eight Sustain games. Its separate evaluation covers 24 one-minute Gym demonstrations from eight different games. No Gym recordings enter the fit.

AUC compares intervals with and without gains within the same minute of a run. We average eligible minutes within each run, runs within each game, then games equally. Bubble Merge had gains in every interval, so it could not be ranked. Paddle Duel had only two gains and one eligible run. The results measure recognition of past gains. A gameplay comparison would still be needed to establish any effect on competition scores.
