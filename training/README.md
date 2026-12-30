# GGA action-model training

`action_model.py` is the first trainable baseline for the competition track.
It is intentionally smaller than the eventual multimodal Qwen/Gemma model so
we can verify data loading, labels, losses, and metrics locally first.

## What it learns

The model has separate heads for:

- tool: one of the 11 GGA tools;
- pointer: normalized `x,y` plus a point-presence classifier;
- key and mouse button: the first controls in a one-step `sequence`;
- duration: normalized hold/duration value;
- game identity: conditioning across the four practice games.

The tar reader streams `<key>.jpg` + `<key>.json` pairs and uses
`torch.utils.data.get_worker_info()` to assign shards to distinct workers. It
does not read the 4 GB JSONL file or the full 32 GB local dataset into memory.
Behavior-cloning training excludes samples collected by the `random` policy by
default. The local corpus has 4.09M random-policy manifest rows, but only about
1.40M complete tar pairs survive an integrity audit. Even intact random labels
would teach random behavior, not improve the policy.

## Smoke run

```bash
python3 training/train_action_model.py \
  --train-shards /tmp/gga-fulltrace/asteroid_capitalist/w0_000000.tar \
  --include-policies vision \
  --max-samples 32 \
  --epochs 1 \
  --batch-size 8 \
  --device cpu \
  --save /tmp/gga-action-baseline.pt
```

## Four-game curated run

Train on curated `vision` trajectories and validate on separately collected
episodes. Add `--games` to keep the sample-game scope explicit. New controller
versions can be selected with `--include-policy-versions` to avoid mixing labels
from changed policies.

```bash
python3 training/train_action_model.py \
  --train-shards /tmp/gga-fulltrace/*/*.tar \
  --val-shards /tmp/gga-valtrace/*/*.tar \
  --games asteroid_capitalist blarglike cavebots off_line \
  --exclude-policies random \
  --balance-games \
  --init-checkpoint /tmp/gga-conditioned-validated.pt \
  --learning-rate 3e-5 \
  --epochs 5 \
  --batch-size 32 \
  --workers 0 \
  --device cpu \
  --save /tmp/gga-public4-action-cnn.pt
```

`--init-checkpoint` checks vocabulary compatibility before loading weights;
`--reset-key-head` reinitializes the key classifier if its label distribution
changed. When a validation set is provided, the trainer evaluates before and
after each epoch and saves the checkpoint with the best validation accuracy
(breaking ties by validation loss), so later epochs cannot silently replace a
better earlier model.

The random-policy corpus remains available for self-supervised visual or
action-effect pretraining. It should only be used for behavior cloning after
progress-based filtering provides evidence that its actions are useful.

## Kaggle harvest sample and action fine-tuning

The private GPU script in `kaggle-action` requires the expanded folders in
`bayazidhs/gga-action-training-inputs-v1` and
`bayazidhs/gga-harvest-visual-pretraining-v1`. Check the action bundle
before staging harvest images. The visual manifest includes four empty
worker tails, leaving 396 folders and 137,149 image pairs. VICReg uses
complete batches only. Harvest actions are ignored.

The four curated shards contain 635 Blarglike and Cavebots examples before
removing exact screenshot matches with validation. The 949 validation rows
span four games and are used for epoch selection. They cannot establish
performance on unseen games. Compare `gga-action-control.pt` (seed model)
and `gga-action-vicreg-finetuned-v1.pt` (replacement visual encoder) using
the same fine-tuning settings. Kaggle saves the visual checkpoint and
training log alongside these outputs on successful batch completion.

## Reuse the large random corpus without copying its actions

The runnable Kaggle workflow is in
[`gga_visual_pretrain_kaggle.ipynb`](gga_visual_pretrain_kaggle.ipynb). It
expects the random corpus, verified 4,000-sample training collection, and
separate 1,600-sample holdout attached as Kaggle inputs. It saves its outputs
under `/kaggle/working`; it does not upload those inputs or submit a model.

`pretrain_visual.py` streams intact frame/action pairs from the large tar
corpus, ignores the action labels, and trains the CNN encoder with a VICReg
objective on two mild views of the same frame. VICReg avoids treating nearby,
visually similar frames as negatives. Horizontal flips are excluded because
left/right orientation is relevant to control. The output checkpoint has the
same model shape as `train_action_model.py`, so its encoder can initialize a
later four-game fine-tune; the separate 1,600-frame holdout remains
evaluation-only.

The full 1.4M-frame run needs a CUDA device and should be run in an authorized
Kaggle notebook after attaching the corpus as an input dataset. A bounded local
smoke-sized run can use a few shards:

```bash
python3 training/pretrain_visual.py \
  --shards 'harvest_out/w0_00000[0-9].tar' \
  --max-samples 2000 --epochs 1 --batch-size 64 --workers 2 \
  --device cpu --save /tmp/gga-visual-pretrain-smoke.pt
```

Then fine-tune from that encoder with the curated vision-policy shards and
fresh training split (never the holdout):

```bash
python3 training/train_action_model.py \
  --train-shards /tmp/gga-public4-verified/*.tar \
  --games asteroid_capitalist blarglike cavebots off_line \
  --include-policies vision --balance-games \
  --init-checkpoint /tmp/gga-visual-pretrain.pt \
  --epochs 5 --batch-size 32 --workers 0 \
  --save /tmp/gga-four-game-visual-ft.pt
```

The self-supervised objective has been run at smoke scale, but has not shown
benefit. Keep it only if it improves gameplay on held-out seeds; action
imitation accuracy alone is not the promotion criterion.

### 2,048-frame VICReg trial (not promoted)

An image-only VICReg run used 2,048 intact frames sampled from five audited
random-corpus shards (`w0_000003` through selected `w0_000008` shards), for one
CPU epoch. Its checkpoint is
`training/outputs/gga-four-game-vicreg-2k-v1.pt`. Fine-tuning all model
parameters from this checkpoint on the same 8,090 curated four-game pairs
produced 79.69% tool accuracy on the separate 1,600-example holdout, including
0% on Cavebots (0/321); it is rejected. The VICReg checkpoint contains a
pretrained encoder but randomly initialized action heads, so loading it as a
full model also discards learned action heads.

A follow-up transferred only that encoder into the seed-diverse checkpoint,
preserving its trained action heads, then fine-tuned on the same four-game
split. Holdout accuracy remained 93.25%, with the seed-diverse per-game
accuracies unchanged (Asteroid 99.08%, Blarglike 100%, Cavebots 67.60%,
OffLine 100%). Holdout loss was 0.7695 versus 0.5787 for the seed-diverse
checkpoint. The candidate
`training/outputs/gga-four-game-vicreg-encoder-ft-v1.pt` is not promoted; the
2,048-frame pretraining did not improve held-out imitation metrics, and no
gameplay gain was established. Retain
`training/outputs/gga-four-game-seed-diverse-v1.pt` as the preferred
four-game development checkpoint. Keep the 1,600-example holdout untouched.

## Runtime smoke test

The checkpoint is loadable by the competition agent without importing the
training package. Set `GGA_FAST_POLICY_PATH` to opt in:

```bash
GGA_FAST_POLICY_PATH=/tmp/gga-action-baseline.pt \
  python tools/evaluate_public.py --data /path/to/gga/data \
  --agent "$PWD/agent/agent.py" --games off_line --minutes 0.1
```

The agent validates the predicted tool and parameters with the official GGA
schema. If the checkpoint cannot load or predicts an unavailable tool, it
falls through to the VLM planner and then the visual reflex policy.

## Original four-game checkpoint (fallback)

The retained fallback model is `training/outputs/gga-four-game-v2.pt` (1.4 MB). It was
trained on 4,000 intact vision-policy samples and selected using a separate
1,600-sample holdout. Holdout tool accuracy is 93.25% (1,492/1,600), compared
with 72.50% for the warm-start model before fine-tuning. Sequence-tool accuracy
is 80.6%; on correctly predicted sequences, first-key accuracy is 50.2% and
button accuracy is 100%. These are imitation metrics, not game scores, and the
key result means the sequence policy still needs gameplay evaluation and
improvement before it should be treated as a strong controller.

## 600-sample line-following update (candidate only)

The harvester's OffLine detector previously confused blue health pickups with
the purple player and could erase the thin purple path when resizing frames.
The detector now keeps a 256px nearest-neighbor view, locates the compact
purple player component, and finds the vertical path. A new
`vision_linefix_v2` set contains 600 intact pairs: 166 Asteroid Capitalist,
182 Blarglike, 124 Cavebots, and 128 OffLine. The tar integrity audit found no
orphan or missing members.

Warm-start fine-tuning on the original 4,000 pairs plus these 600 lowered the
separate 1,600-pair holdout loss from 0.7987 to 0.7179 but kept tool accuracy
at 93.25%. Its candidate checkpoint is
`training/outputs/gga-four-game-linefix-v3.pt`. In one short four-game run its
visible HUD readings were `$460 / 1 / Stone 1 / OffLine 30`, versus
`$490 / 1 / Stone 1 / OffLine 32` for the prior checkpoint with the new
brief-triggered line-following reflex. Those are raw HUD readings from one
30-second run, not normalized scores. Keep `gga-four-game-v2.pt` as the active
checkpoint until the candidate shows a repeatable gameplay improvement.

## 2,400-sample four-game expansion (candidate only)

Collected a further `vision_more_v1` set from the same four public games:
597 Asteroid Capitalist, 684 Blarglike, 558 Cavebots, and 561 OffLine pairs.
All 2,400 manifest rows have matching image/action members, with no orphaned
files or archive errors. The data is local at
`/tmp/gga-public4-vision-more-v1`.

Fine-tuning from `gga-four-game-v2.pt` on all 7,000 curated pairs (the verified
4,000 + line-fix 600 + new 2,400) kept the separate 1,600-pair holdout tool
accuracy at 93.25%, while lowering loss from 0.7987 to 0.6981. The candidate
is `training/outputs/gga-four-game-expanded-v1.pt`. In one 30-second-per-game
run it produced visible HUD readings `$460 / 1 / Stone 0 / OffLine 30`, versus
`$490 / 1 / Stone 1 / OffLine 32` for the previous checkpoint with the same
brief-triggered OffLine reflex. Since this run did not improve progress, keep
`gga-four-game-v2.pt` active. These are raw HUD readings, not normalized
competition scores; repeat runs are needed to compare noisy gameplay.

## Seed-diverse four-game update (candidate)

Collected 1,090 additional intact `vision_seed_diverse_v1` pairs from the same
four games across four explicit game seeds. Per-game counts are 326 Asteroid,
272 Blarglike, 244 Cavebots, and 248 OffLine. The harvester records `game_seed`
in each manifest row, and all four shard audits passed with no missing pairs or
orphans. Files are in `/tmp/gga-public4-seed-diverse-v1`.

Fine-tuning from the 7,000-pair expanded checkpoint on all 8,090 curated pairs
kept the separate 1,600-pair holdout accuracy at 93.25% and reduced holdout loss
from 0.6981 to 0.5787. Per-game accuracy was 99.08% Asteroid, 100% Blarglike,
67.60% Cavebots, and 100% OffLine. The candidate is
`training/outputs/gga-four-game-seed-diverse-v1.pt`.

Two repeat gameplay runs of 30 seconds per game produced identical visible
HUDs: `$530 / 1 / Stone 1 / OffLine 30`. A fresh active-checkpoint run under
comparable render speeds produced `$490 / 1 / Stone 1 / OffLine 30`. OffLine is
controlled by the visual reflex, so Asteroid is the only clear model-facing
gain so far. All runs had zero errors and refused inputs. Use this as the
preferred development candidate for the next evaluation cycle, with the prior
checkpoint retained as fallback. Longer gameplay runs are still needed; short
HUD readings are not normalized leaderboard scores.

A matched one-minute-per-game run confirmed Asteroid at `$930` for the prior
checkpoint and `$980` for this candidate. Blarglike remained at `Score: 1`,
Cavebots at `Stone: 1`, and OffLine at `Score: 30` for both. The Asteroid runs
rendered at nearly identical speed (0.997 and 0.996); the candidate rendered
more slowly on Blarglike and Cavebots, though their visible HUD values held
steady. Run artifacts are under `/tmp/gga-eval-v2-matched-60s` and
`/tmp/gga-eval-seed-diverse-v1-matched-60s`.


## Progress-trace fine-tune (not promoted)

Captured 430 additional clean action traces from the four public games using
the current progress-producing agent. Frame/action SHA-256 matching found no
missing frames or mismatches; one action was invalid and excluded. A warm-start
fine-tune on all 8,520 curated examples selected epoch 0: holdout tool accuracy
stayed at 93.25%, while holdout loss rose from 0.5787 after initialization to
0.6436 by epoch 5. The resulting checkpoint
`training/outputs/gga-four-game-progress-trace-v1.pt` did not improve the
four-game model and was not promoted. This is evidence that more self-generated
rows from the existing controller are not enough; collect new examples only
when the controller reaches useful states or adds a new action pattern.

## Targeted Blarglike and Cavebots traces (not promoted)

To add useful examples for the two weakest games, recorded two 60-second
salted runs per game with the current progress-producing agent and saved the
observed frames. Blarglike reached Floor 4 / Score 8 and Floor 3 / Score 6 on
the two layouts. Cavebots ended both runs at Stone 12 / Iron 12 / Energy 1;
the visible Cavebots layout appeared the same in both, so those runs do not
establish map diversity. All four episodes completed with zero refused or
dropped actions.

`training/import_eval_traces.py` matched every included action to the frame
the agent saw. A first 467-pair import was fine-tuned with the previous
8,090-example training set and selected epoch 0; however, its `/tmp` source
shards and the old train/holdout shards were later cleared. The saved
`training/outputs/gga-four-game-progress-v2-v1.pt` has weights identical to
the seed-diverse checkpoint, so the experiment did not produce a new model.

The four source episodes were re-recorded and persisted under the ignored
`runs/progress-data-v2-seed1` and `runs/progress-data-v2-seed2` folders. The
current hash-matched import contains 635 pairs (246 Blarglike, 389 Cavebots)
under the ignored `trajectories/progress-traces-v2` folder. All four shards
pass integrity audit; there are no missing frames or image-hash mismatches.
The previous 8,090-example training shards and 1,600-example holdout were also
under `/tmp` and were not recoverable. A fresh 949-pair holdout was collected
and preserved at `trajectories/progress-holdout-v1`; it is validation-only.
Fine-tuning the seed-diverse checkpoint on these 635 pairs left exact tool
accuracy unchanged at 26.765% (Asteroid 0/248, Blarglike 55/158, Cavebots
51/248, OffLine 148/295), although holdout loss fell from 34.1838 to 21.2225.
In a one-minute same-salt full-agent comparison, the new candidate and the
original seed-diverse checkpoint both reached $900 in Asteroid Capitalist.
The new candidate reached $930 versus the reflex-only $540 on another salt,
and $900 versus $530 in a separate holdout run; this supports the fast policy
over reflex but does not show that the new 635 traces improved on the original
checkpoint. Keep the fine-tune as an experiment, not a promoted model.
Further examples should focus on varied Cavebots states, survival/build
actions, and new Blarglike layouts.

## Cavebots mining reflex (development candidate)

The visual controller previously cycled arrow keys in Cavebots, which only
scrolls the map. A brief-triggered mouse sweep along the starting tunnel edge
now mines blocks at spaced intervals. Two local 30-second runs ended at
Stone 11 / Iron 2 and Stone 11 / Iron 5, including one salted run; both had
zero refused or dropped actions. The harness has no Cavebots score reader, so
these HUD resources show exploration progress, not normalized score or Core
survival. The fixed sweep is still layout-dependent and has not been used as
training data. A visual corridor/terrain selector was compared on two salted
layouts and a default layout; its resource HUDs were Stone 11 / Iron 1,
Stone 11 / Iron 0, and Stone 8 / Iron 0. The fixed sweep produced higher
resource counts in the matched default-seed run, so the adaptive selector was
not promoted. The preferred four-game model candidate remains
`gga-four-game-seed-diverse-v1.pt`; `gga-four-game-v2.pt` is the fallback.

## Kaggle V12 visual pretraining and action fine-tuning

Kaggle kernel `bayazidhs/gga-action-training-v3/12` completed on a Tesla T4.
It packed all 396 attached visual shards (137,149 frame pairs), ran VICReg
pretraining, evaluated the baseline, and trained both a control and a
VICReg-initialized action checkpoint. The action train split had only 582
eligible rows: 204 Blarglike and 378 Cavebots. Asteroid Capitalist and OffLine
had no eligible training rows after the random-policy filter.

On the 949-row four-game holdout, the baseline `seed-diverse.pt` reached
26.765% tool accuracy. The control fine-tune reached 55.43%, selected epoch 8.
The VICReg-pretrained fine-tune reached 55.22%, selected epoch 3. The control
checkpoint is the better of these two candidates for this holdout; the visual
pretraining did not improve the metric. Per-game control accuracies were
42.34% Asteroid Capitalist, 48.73% Blarglike, 79.44% Cavebots, and 49.83%
OffLine.

This was not training on the previously claimed 137 GB Shofo/Call of Duty and
other raw gameplay collection; the total is not supported by the current
inventory. The V12 kernel attached only `gga-action-training-inputs-v1` and
`gga-harvest-visual-pretraining-v1`. The 55.43% result is action-tool accuracy
on the four public games, not a normalized game score and not evidence of a
top-three competition result. Checkpoints and complete logs are preserved in
Google Drive under `kaggle-training-data/gga-action-training-v3-v12/`.
The separate 37.259 GiB Call of Duty archive is explicitly marked
`non_trainable: true` in its [rights notice](https://huggingface.co/datasets/DiogenesLab/Diogenes_Gameplay_Call_of_Duty_Archive_v01/blob/main/NOTICE.md)
and is excluded from training and model evaluation.

## GGA Game Gym demonstration audit

The completed [Gym Demonstrations V1](kaggle-gym-demonstrations-v1/gga-gym-demonstrations-v1.ipynb)
Kaggle run wrote 30 one-minute episodes across ten games. Its output manifest
marks 12 training episodes across six games as reviewable, covering 3,296
decisions. The held-out Bubble Merge and Paddle Duel split has three reviewable
episodes and 836 decisions. Six episodes are incomplete, all from Rooftop
Runner and Tower Guard; exclude them. `skip` accounts for 1,857 of the 3,296
training decisions. The action model now includes the `z` key present in 150
training labels. The Gym trainer resets the old checkpoint's key head before
fitting these data. Keep Bubble Merge and Paddle
Duel out of training and require a full-game comparison before considering the
model for the competition agent. See [the data audit](../docs/GGA_DATASET_AUDIT.md)
for the storage and rights review.

### Gym action fine-tuning result

Both Gym action fine-tunes completed on Kaggle CPU and failed to improve held-out
tool accuracy. V1 stayed at 56.3% training accuracy, exactly the `skip` label
share; held-out macro accuracy was 17.9%. V2 added clipped inverse-frequency
tool weights and selected by held-out macro accuracy per game. It still reached
56.3% training accuracy and matched the baseline on both held-out games:
Paddle Duel 85/238 and Bubble Merge 0/598. The macro delta was 0.0. Keep this
checkpoint out of the competition agent. The [V2 run](https://www.kaggle.com/code/bayazidhs/gga-gym-action-fine-tune-v2)
and its [original report](kaggle-gym-action-v1/report-v2.json) are recorded.
The original report overwrote the first Bubble Merge episode with the second,
showing 0/299. The epoch log counted both episodes (0/598). The corrected
[builder](kaggle-gym-action-v1/build.py) aggregates by game and checks the
validation count against the packed rows. The macro score is unchanged.

### Progress forecasting

The [progress model](progress/README.md) trained on Kaggle CPU using the
32 ten-minute practice recordings. Its ability to predict a new best score
on unseen games was close to chance. Keep it out of live decisions.
