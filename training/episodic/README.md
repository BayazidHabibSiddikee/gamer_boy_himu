# Reusing recent moves

[Kaggle V1](https://www.kaggle.com/code/bayazidhs/gga-episodic-controller-v1) and [Kaggle V2](https://www.kaggle.com/code/bayazidhs/gga-episodic-controller-v2) trained on Kaggle CPU for 32 epochs each. Both used 6,334 decisions from ten games. V2 adds frequencies of moves following the previous one, two or four actions and distances to previous screens. It also replays the saved V1 weights on the original 27 features.

The two evaluation games were excluded from training. We had already seen their V1 results before designing V2. Each model uses the teacher's past moves. Precision measures matches among the actions it would issue. The frequency baseline is scored on those same decisions. This is an offline comparison, so it cannot establish a change in gameplay scores.

| Game | Version | Issued / decisions | Matches | Precision | Frequency baseline |
|---|---|---:|---:|---:|---:|
| Bubble Merge | V1 | 433 / 590 | 236 | 54.50% | 72.52% |
| Bubble Merge | V2 | 303 / 590 | 205 | 67.66% | 89.44% |
| Paddle Duel | V1 | 0 / 451 | 0 | — | — |
| Paddle Duel | V2 | 24 / 451 | 12 | 50.00% | 12.50% |

V1 ranked an idle action first 340 times on Paddle Duel, declined 16 times and fell below the confidence threshold 95 times. V2 still ranked idle first 322 times. In 116 cases the matching action was absent from the candidate set. These counts of absent targets overlap the other categories. Neither model qualified for deployment. For moving objects, a future policy should use their position and velocity to generate actions beyond the recorded candidates.

Run `python3 training/episodic/build.py` to package the V2 notebook without training. The baseline and V1 notebooks are frozen snapshots. Run training only on Kaggle. The output includes metrics.json, streams.json, memory.pt and memory.json.
