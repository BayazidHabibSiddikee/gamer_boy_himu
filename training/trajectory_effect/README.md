# Forecasting progress from recent gameplay

[Kaggle CPU version 3](https://www.kaggle.com/code/bayazidhs/gga-trajectory-effect-v1/versions/3)
uses [Sefa Cicek's gameplay trajectories](https://www.kaggle.com/datasets/sefacicek46/gga-visual-action-gameplay-trajectories)
on four public games. Kaggle lists the input as CC0. The run saved a 91,441-row
index with session IDs, action parameters and frame paths, plus two models and
the [report](report.json). Screenshots remain in the source dataset.

The models use the last 5, 25 and 75 actions and visual change statistics
provided by the dataset. They predict whether any positive score change will
occur over about five seconds. The 120 sessions yield 3,222 disjoint target
windows including 551 gains. Random play contributes observations, never
expert action labels.

Each fold excludes one entire game. Within a session, AUC measures how often
the model ranks a window with a gain above one without. Only 56 sessions
contain both kinds. Average sessions equally within each game, then games
equally. Motion alone scored 0.649, the boosted classifier 0.566 and the
pairwise logistic model 0.692. The latter improved on motion in three games
and lost on Blarglike. Cavebots had only six eligible sessions.

The pairwise model was designed after reviewing the first model on these
games, so this is development evidence. The exported models use all four
games. The linear model takes the dot product of its coefficients with
standardized log1p(100 × features). Its score orders observations and has
no calibrated probability interpretation. Before using it for control,
match the source motion calculations and frame cadence, then measure
actual gameplay on separate games. The run did not fine-tune Qwen.
