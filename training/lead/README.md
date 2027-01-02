# Predict moving targets one decision ahead

[Private Kaggle training run](https://www.kaggle.com/code/bayazidhs/gga-motion-lead-v1/versions/1)
· [Source of the tracker](../../agent/adaptive/quick_entry/gga-quick-start-v3.ipynb)

A small neural network estimates how much of a screen patch's most recent
movement to repeat when aiming 200 milliseconds ahead. The input has 18
measurements of movement, shape, matching consistency and distance to the
edge. The output ranges from zero to one. The weights export to JSON so that
inference can use NumPy.

The notebook reads the same tracker used in the Qwen entry. It samples up
to 240 consecutive frames per session from
[120 public gameplay sessions](https://www.kaggle.com/datasets/sefacicek46/gga-visual-action-gameplay-trajectories)
and uses 24 one-minute [Game Gym recordings](https://www.kaggle.com/code/bayazidhs/gga-gym-demonstrations-v1).
No game names, score readings or expert commands enter the features.
Even random play can supply motion observations.

Each target is the next matched patch, subject to timing, ambiguity and
appearance checks. A tracker can follow the wrong object. This measure also
excludes disappearing and unmatched objects. The coverage table records
these losses. The baseline methods use the last observed position, the
original V6 stability check and constant velocity. Each game has equal
weight during fitting and evaluation. Entire games are excluded in turn
during development. Bubble Merge and Paddle Duel stay out of every fit.

Use `python3 training/lead/build.py` to assemble the notebook without running
any model code. Training and evaluation run only on Kaggle. Inspect
`report.json`, `coverage.json` and `lead.json`. The export check compares
NumPy and PyTorch outputs. A tracking improvement still needs paired
gameplay evaluation before the predictor can enter a submission.
