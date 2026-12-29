# GGA data audit

Read-only inventory checked on 2026-12-29. Sizes below are separate copies and
storage locations; do not add duplicate copies together.

## Google Drive inventory

| Drive path | Observed size | What it contains | Training decision |
|---|---:|---|---|
| `datasets/shofo-gameplay-24-games` | 16.903 GiB, 138 objects | 24 PC-game sessions with video, frame inputs and session metadata. The [dataset card](https://huggingface.co/datasets/Shofo/shofo-gameplay-24-games) declares MIT terms and model-training use. | Eligible for an experiment. The completed 24-session action fine-tune did not change the paired decision metrics, so do not repeat the same recipe. |
| `datasets/call-of-duty-archive-v01/archive` | 37.259 GiB, 42 objects | 1,933 clips, 19,151.650 seconds and 874,412 frames. The archive retains inputs and capture metadata. | Exclude from training and model evaluation. Its [NOTICE](https://huggingface.co/datasets/DiogenesLab/Diogenes_Gameplay_Call_of_Duty_Archive_v01/blob/main/NOTICE.md) says every clip is marked `non_trainable: true`, and publication grants no new rights to the underlying game content. |
| `datasets/harvest_out` | 12.963 GiB, 482 objects | GGA visual/action collection used to make the 396-shard visual bundle. | Use only reviewed, non-random action rows for imitation. The V12 four-game run had 582 eligible action rows; visual pretraining did not improve its held-out action metric. |
| `datasets/rocket-league-replays` | 791 MiB, 887 objects | Replay collection. | Keep out of action training until replay state and player controls are reconstructed and aligned. |
| `datasets/` total | 75.034 GiB, 1,559 objects | Includes the rows above plus other small collections and metadata. | This is not 75 GiB of labeled GGA actions. |
| `kaggle-training-data/gga-action-training-v3-v12` | 2.514 GiB, 18 objects | Saved checkpoints and training logs. | Model outputs, not additional raw training examples. |

The external SSD has a separate 22 GB Shofo copy. The active repository has
about 16 GB under `data/`, mostly Rocket League and a partial Shofo cache. The
Drive, SSD and repository copies have not been verified as byte-identical, so
their sizes must not be summed into a claimed training total. The earlier
“137 GB of training data” figure is not supported by this inventory.

## GGA Game Gym labels

The completed Kaggle [demonstration collection](https://www.kaggle.com/code/bayazidhs/gga-gym-demonstrations-v1)
recorded 30 one-minute episodes across ten games. Its output manifest reports:

- 12 clean, reviewable training episodes across six games, with 3,296 decisions.
- 1,857 `skip` decisions (56.3%); 926 `hold_keys`, 361 `press_key`, 40 `sequence`, 110 `click` and 2 `wait` decisions.
- Three reviewable validation episodes across Bubble Merge and Paddle Duel, with 836 decisions. They must stay out of training.
- Six incomplete episodes, all from Rooftop Runner and Tower Guard. They are excluded.
- No exact duplicate episodes and no rejected inputs in the manifest.

The current `ActionCNN` key vocabulary does not include `z`, which appears in
150 training key labels. Add it with an explicit checkpoint-vocabulary update
before using these demonstrations for supervised training. Do not treat the
small held-out action agreement as proof of a competition-score gain; compare
full-game progress against the frozen generalist on the two reserved games.

## Competition result

Adaptive Generalist V2 completed with public score **0.375**. The previous
completed candidate scored **0.379**. These are single draws, so the 0.004
difference is smaller than observed run-to-run variation in public notebook
reports. V2 has no demonstrated competition gain and is not a basis for another
submission without stronger paired evidence.

One public Qwen-agent comparison reports a 0.020 standard deviation across 78
score reads and no clear aggregate gain from most small changes. See [GGA |
Many Versions, No Clear Gain](https://www.kaggle.com/code/goodpjw2008/gga-many-versions-no-clear-gain).
That makes a 0.004 single-run difference inconclusive. Keep the current
candidate and the previous candidate until a same-conditions comparison has
enough repeats to separate a real change from run noise.
