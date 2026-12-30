# Generalist Gaming Agent · plan for a competitive submission

**Keep the scored V6 fallback.** Use [Opening Comparison V3](../agent/adaptive/handoff/gga-opening-comparison-v3.ipynb) to check the start sequence. Base the next decision on [Quick Start Endurance V3](https://www.kaggle.com/code/bayazidhs/gga-quick-start-endurance-v3), which plays full ten-minute rounds. [Quick Start V3](https://www.kaggle.com/code/bayazidhs/gga-quick-start-v3) is the matching competition draft. Both new notebooks are saved without execution. All 11 shared code cells matched after downloading the saved versions. Verify a successful competition-mode startup and output before submitting.

The [timing analysis](../agent/adaptive/README.md#when-the-lead-changed) found six reversals among the 11 pairs with a clear winner at both 75 and 600 seconds. In those same 32 recordings, 301 of V6's 315 automatic inputs after handoff came later than 75 seconds. Only the longer comparison captures the effect of suppressing them over a whole game.

Use [Endurance V3 version 2](https://www.kaggle.com/code/bayazidhs/gga-quick-start-endurance-v3/versions/2) for the full comparison. The initial draft lacked an import in the practice collector. After reviewing the [reader calibration](https://www.kaggle.com/code/bayazidhs/gga-open-jam-calibration-v1), evaluate the frozen agent on [23 reserved Open Jam games](../agent/adaptive/README.md#independent-open-jam-comparison). Compare raw wins and losses within each game. Treat any later use of these results to tune the policy as development.

The [opening audit](gga-opening-audit.csv) covers 80 earlier episodes. In 32 of them the wrapper sent 25 automatic inputs before the model took control at 10.2 seconds. In 13 episodes it inserted another 26 inputs in total after the handoff. V3 limits the automatic phase to 1.6 seconds for key-first sequences and 2.8 seconds for click-first sequences. Compare the number of games reaching a first gain and the final scores on both seeds. Check that ending automatic menu handling early does not prevent restarts.

[Game inventory with 82 rows](gga-collection.csv) · [Official scores](https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard) · [Our submissions](https://www.kaggle.com/competitions/generalist-gaming-agent/submissions) · [Evaluation and deadlines](https://www.kaggle.com/competitions/generalist-gaming-agent/overview) · [Rules](https://www.kaggle.com/competitions/generalist-gaming-agent/rules)

## What has to improve

At the December 30, 2026 15:36 UTC check, Kaggle's public leaderboard listed **Bayazid HS** in position **1,056**. The top three scores were **0.588, 0.575 and 0.538**. Our best [V6](https://www.kaggle.com/code/bayazidhs/gga-strong-generalist-candidate-v1) submission scored **0.379**, leaving a **0.159** gap to third place. The score in a public notebook's title belongs to its author.

Kaggle scores each game from 0 to 1. The four sample games can contribute at most **0.250** to the 16-game public mean. Even with perfect sample scores, matching the leader would take an average of **0.451** on the other 12 public games. Matching third would take **0.384**. For example, the leader's target is (16 × 0.588 − 4) ÷ 12. The **16 different private games** alone determine the final rank. No practice pack reveals that rank.

The first priority is getting off the start screen, finding the controls and making progress in a wide variety of games. The next priority is making better decisions after the first point. Resolve timeouts and invalid controls before investing in larger models.

### Current comparison status

Both Kaggle CPU runs completed the [Open Jam calibration](gga-jam-calibration.csv).
The selected 46 episodes each reached 120 seconds. Seven random runs matched
or beat the pack's reference, so compare raw scores within each game.
The GPU evaluation now uses separate notebooks per seed to accommodate
slower games. The [run and merge instructions](../agent/adaptive/README.md#independent-open-jam-comparison)
cover both notebooks. No Open Jam model result is available yet.

**December 30 update.** The [scripted player comparison](../agent/adaptive/README.md#scripted-player-results)
on Kaggle CPU completed **16 pairs** with V3 ahead in 10, tied in 5 and behind in 1.
Median time before the player could act fell from **10.2 to 1.6 seconds**.
Four games improved on both seeds. Check V3 against V6 with Qwen on the
14-game practice panel before considering a submission. These short scripted
rounds cannot estimate the competition score. The separate number-key change
tied at zero in all three follow-up pairs and remains excluded.

The paired practice development run completed all **12** game/seed pairs with no errors. Its mean V2-minus-V6 score change was **+0.0218** across six games; seed means were both positive (**+0.0146** and **+0.0290**). The gains were concentrated in Black Hole Square (**+0.1250**) and Canvas Cruiser (**+0.0070**); the other four games were effectively flat. This passes the documented screening rule, but does not establish a broad or statistically reliable improvement. Practice notebook version 2 repeated the development panel because the uploaded notebook still contained the earlier settings. It completed with a mean change of **+0.0338**, including **+0.1667** in Black Hole Square. Repeated games provide no independent confirmation.

[Practice version 3](https://www.kaggle.com/code/bayazidhs/gga-paired-practice-lab-v2/versions/3) selects eight reserved games on seeds 1171 and 1453. All 16 code cells were checked against the source returned by Kaggle after upload. [All 16 pairs](gga-confirmation-v3.json) completed without errors. V2 gained **0.02954** on average (+0.01060 and +0.04849 by seed). Six game means improved. Canvas TD fell by 0.064 and Zero Volt X by 0.00175. Removing both Bounce Back and 2048 leaves just +0.00045 on average across the other six. Keep V6 available.

Kaggle accepted Adaptive Generalist version 2 as submission 60658232 on December 29. It completed with public score **0.375**, against **0.379** for the prior completed candidate. This is one draw per candidate; the small difference does not establish a real regression or gain. V2 is not a proven improvement. It used the daily slot after both short practice panels passed. The GPU budget had about three minutes left, so ten-minute practice pairs remain outstanding. This submission uses the frozen adaptive agent without Shofo or learned retrieval. The separate [episodic controllers](../training/episodic/README.md) failed their offline checks and are excluded from the entry.

The completed [Paired Sustain Check V1](../agent/adaptive/sustain/gga-paired-sustain-check-v1.ipynb) ran all 32 ten-minute episodes without errors. Adaptive V2 averaged **0.260** versus **0.298** for V6, a mean paired delta of **−0.0380** across the eight games. V2 won five pairs, tied one and lost ten. Excluding Pulsegrid changes the mean delta to +0.0267, so the size and direction of the gap depend heavily on the games selected. Keep V6 as the baseline. See the [summary](gga-sustain-v1-summary.json) and [paired scores](gga-sustain-v1-paired.csv).

The read-only storage and label findings are in the [data audit](GGA_DATASET_AUDIT.md). In particular, the 37.259 GiB Call of Duty archive is explicitly marked non-trainable by its own notice; it cannot be used as a shortcut to inflate the training set. The completed Gym demo collection has 3,296 reviewable training decisions; its 150 `z` key labels are now representable. Two CPU fine-tunes, including clipped inverse-frequency tool balancing, matched the baseline exactly on the untouched Bubble Merge and Paddle Duel episodes (17.86% macro tool accuracy). Do not use this action checkpoint in the competition agent. Continue with the frozen generalist and require paired gameplay gains before changing the entry.

The public [Many Versions, No Clear Gain](https://www.kaggle.com/code/goodpjw2008/gga-many-versions-no-clear-gain) notebook reports 78 score reads with standard deviation 0.020 and no clear overall gain from most small prompt/controller changes. It also reports an object-appearance tracker as its one promising change, but that evidence is from a small open-game experiment. If we adapt it, require paired evaluation on unfamiliar games and repeated scores before spending a competition slot.

## What to open on Kaggle

| Notebook | Purpose | What counts as success |
|---|---|---|
| [Opening Comparison V3](https://www.kaggle.com/code/bayazidhs/gga-opening-comparison-v3) | Compare automatic opening inputs against V6 in 28 pairs. Both use the V6 QwenAgent. | Version 2 is a quick save. All 17 code cells matched the repository after upload. A future execution should produce 56 episodes and a paired score report. |
| [Paired Practice Lab V2](https://www.kaggle.com/code/bayazidhs/gga-paired-practice-lab-v2) | Compare the old and new generalists under the same conditions. Uses an RTX PRO 6000 offline. | All 12 development pairs or 16 confirmation pairs in `paired.csv`, no errors and a positive result that survives the checks below. |
| [Paired Sustain Check V1](../agent/adaptive/sustain/gga-paired-sustain-check-v1.ipynb) | Check the short-run candidate through 600-second episodes on eight games with fresh seeds. Uses an RTX PRO 6000 offline. | All 32 episodes complete without errors; positive mean gain across both seeds, without gains depending only on one game. |
| [Adaptive Generalist V2](https://www.kaggle.com/code/bayazidhs/gga-adaptive-generalist-v2) | Offline competition entry using the pretrained Qwen model with new action handling. | The saved run loaded the model in 333 seconds and produced `submission.parquet`. Only a competition rerun gives an official score. |
| [Gym Demonstrations V1](https://www.kaggle.com/code/bayazidhs/gga-gym-demonstrations-v1) | Collect screen, action and score records on Kaggle CPU. | Check `demonstrations/manifest.json` for game coverage, usable episodes, failed inputs and repeats. |
| [Spatial Pointer V2](https://www.kaggle.com/code/bayazidhs/gga-spatial-pointer-v2) | Train an experimental small action model for 16 epochs. | Completed. The checkpoint missed the pointer target threshold and stays out of the entry. |
| [Shofo Action Fine-Tuning V1](https://www.kaggle.com/code/bayazidhs/gga-shofo-action-fine-tuning-v1) | Separate training experiment using video frames and the saved V12 encoder. | Version 6 uses the private Kaggle copy with 24 videos, 24 CSV files and 24 session records. Check paired-actions.json for changes in tool, first key and pointer matches. Check all 24 sessions in `shofo-audit.json` before comparing models. |

Keep training, data collection and model comparisons on Kaggle or Colab. The offline entry has no dependency on the SSD, passwords, Shofo, practice readers or our training checkpoints. Avoid duplicate runs while a version is queued or running.

## Dataset shopping list, in priority order

Sizes are approximate decimal download sizes. The inventory lists game builds across four packs, including overlaps. It does **not** represent 82 unique new games or completed downloads. Keep source notices with every build. Record exact input versions with each run and recheck availability and usage terms before incorporating external material in an entry.

| Priority | Source | What to collect or evaluate | Pitfall to avoid |
|---|---|---|---|
| 1 | [GGA Practice Pack Fixed](https://www.kaggle.com/datasets/dabblingfrancis/gga-practice-pack-fixed) · 4.9 MB | Compare policies on six games now, then eight reserved games. Capture score, time to first gain, action errors, decision delay and visual traces. | The reference scores are provisional. Use the same fixed version for both policies. Keep the eight reserved games out of training. |
| 2 | [GGA Game Gym](https://www.kaggle.com/datasets/abishek9324/gga-game-gym) · 1.4 MB | Ten games have scripted players. Record three one-minute episodes each. Keep Paddle Duel and Bubble Merge separate for validation. Marble Maze can check navigation later. | A script may lose or make the same moves on every seed. Use only reviewed successful episodes for imitation. |
| 3 | [GGA Open Jam Games](https://www.kaggle.com/datasets/alexchilton/gga-open-jam-games-test-set) · 3.9 MB | Of 54 games, 33 have score readers. Exclude 8 flagged as trivial, then Off-Line and Radius Raid. Reserve the remaining **23** for an independent comparison. | Reference players can be weak. Check each reader against idle play, inspect raw values and count wins. The 21 unscored games are for diagnosing startup or input problems. |
| 4 | [Visual Action & Gameplay Trajectories](https://www.kaggle.com/datasets/sefacicek46/gga-visual-action-gameplay-trajectories) · 687 MB | 120 sessions and 91,441 transitions on the four sample games. Learn visual changes from pairs of nearby frames and flag failed inputs. | The six policy types include 15,172 random transitions. Keep noisy actions out of imitation targets. Split by entire sessions and preserve original source IDs. |
| 5 | [Browser Game Holdouts](https://www.kaggle.com/datasets/mizeroluckygall/game-holdouts-for-gga) · 2.2 MB | Use Hextris to measure response to falling blocks and rotation delay. | 2048 and Radius Raid overlap with the practice pack. Count each game family once. |
| 6 | [GGA Arena 186 Plays](https://www.kaggle.com/datasets/mansiaggarwal88/gga-arena-186-plays) · 4.5 kB | Compare time to first and last progress. Look for games that need longer evaluation. | These are summary records. They cannot teach a model where to click. |
| 7 | [QuickGameBench discussion](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/772022) | Assess the 20 short games proposed by the author. Check provenance and overlap before adding any. | Treat this as a lead. Verify distribution terms, reader accuracy and runtime compatibility first. |
| 8 | [Shofo gameplay](https://huggingface.co/datasets/Shofo/shofo-gameplay-24-games) · roughly 22.7 GB | Optional visual transfer experiment, sampling every half second on Kaggle. Process one video at a time and compare against an equally trained control. | Access is gated. Confirm eligibility under the competition's public data requirement before using any derived weights. Keep it out of the entry for now. |

The four small game packs together are about **12.4 MB** before collecting frames. They let us measure actual progress without transferring a large archive to the computer. Call of Duty video needs aligned controls and verified use rights before supervised use. Rocket League replay files need reconstruction and action alignment. There is no verified count of 137 GB of labeled examples.

## How the comparison works

1. **Keep V6 fixed.** V2 uses the same model and model server. It checks stale click targets, repeated routes, number keys, scroll order and drag completion. Only the generalists enter practice. Both receive screenshots, controls and the public brief. The score reader and game identifiers stay outside the policy.
2. **Measure repeatedly.** Run Black Hole Square, Radius Raid, Space Huggers, Elematter, Canvas Cruiser and PuttLab on seeds 417 and 983. Alternate which agent goes first. At 75 seconds per episode, 24 episodes use 30 minutes of game time plus model startup and browser overhead. Results are paired by game and seed. Keep legitimate zero scores. Investigate failed episodes and repeat both arms of an affected pair.
3. **Require broad improvement.** The lab recommends confirmation only if every pair is valid, the average improvement is at least 0.02, each seed improves on average, the gain stays positive after removing the best game and no game's mean falls by 0.15 or more. These are screening thresholds. With only two seeds they do not establish statistical significance.
4. **Freeze the candidate.** In a separate saved version of the practice notebook, change `PANEL` to `'confirmation'`. Use seeds 1171 and 1453 on the other eight games. Require the same checks. Once used for tuning, games lose their holdout status. Use the 23 Open Jam games for a later independent check.
5. **Check sustained play.** Compare full ten-minute sessions on at least one fast action game, a puzzle and a slow progression game. Review raw scores, long stalls and the slowest 5% of decisions. A snappy start followed by ten minutes of repeating the same move is a failure. Budget at least one GPU hour for three full-length pairs plus startup.
6. **Submit a saved version only after it passes.** Select the exact version with internet off and `submission.parquet` present. Kaggle allowed one submission per day at the December check. Check the live limit and previous result first. Log version, data inputs and public result. Keep a previously scored fallback available. No score from a practice pack is a predicted Kaggle score.

## What to change next

| What the traces show | Next experiment | Decision measure |
|---|---|---|
| Game never starts or attempts repeatedly reopen the menu | Read the visible start prompt, try one advertised control and verify a screen change before trying a different action. | Fewer zero-progress games and faster first gain. |
| Good opening, then the same failed path | Compare the current HUD and last successful screen. Reset the short plan after repeated failures and pick a different objective. | Fewer repeated cycles and higher late score. |
| Moving targets escape | Use two observations and the measured input delay to predict the target position. Restrict it to scenes with consistent motion. | Better raw scores on fast games without damaging puzzle performance. |
| Missed small targets or wrong directions | Train a lightweight model from paired frames and held controls to predict a target region or movement, with a separate decision to keep the current action. Use it only when confident. | Better target matches and fewer unnecessary actions on reserved games, then a paired gameplay gain. |
| Many different failures | Disable one change at a time on development games, keeping model, duration, seed and hardware fixed. | Identify what actually drives wins before expanding compute. |

### Training decisions

- **Gameplay trajectories.** [Kaggle CPU version 3](../training/trajectory_effect/README.md) indexed all 91,441 transitions from 120 sessions and trained two progress models. Pairwise ranking reached 0.692 mean AUC against 0.649 for motion alone. Verify transfer to separate games before changing the entry.

- **Recent progress detection.** The [Kaggle CPU experiment](../training/visual_progress/README.md) reached 0.596 AUC against 0.690 for raw motion on held-out Sustain games. On separate Gym games it beat motion on only three of seven measurable games. Keep it out of the entry.

- **Click correction.** [Two Kaggle CPU runs](../training/aim/README.md) used 1,069 clicks across eight games. Limiting corrections to six pixels helped with large simulated errors but reduced hit rates for near-accurate clicks. Keep the V6 pointer behavior. The [progress predictor](../training/progress/README.md) also stays out after a mean within-session AUC of 0.484.

- **Small model result.** Of 3,258 training examples, 2,276 were skips. A separate 949-frame set from the same games had 397 active decisions and 194 pointer targets. Spatial V2 reached 56.59% overall tool accuracy, 40.05% on active decisions and only **10/194** correct pointer targets at the notebook's 8% tolerance. The previous temporal model got **27/194** and the simple baseline **21/194**. Idle examples alone account for 552/949, or 58.17%, of this set. Falling loss alone is insufficient.
- **Collection first.** Use seeds 101 and 1237 for the scripted teacher and 509 for a deliberately perturbed rollout. Keep full-game validation separate. Reject duplicate and broken runs, review trajectories for genuine progress, and retain the applied input frame. Treat scores at receipt as delayed evidence. Keep negative examples for failure recognition. Avoid assigning an immediate reward to every click.
- **Gym follow-up.** Keep the two validation games separate. Both completed experiments used the other six games. Collect new active demonstrations with varied inputs and measurable progress before repeating imitation training.
- **Shofo experiment.** [Version 6 results](gga-shofo-v6.json) cover all 24 sessions, 14,383 sampled frames over two visual epochs, and eight epochs per arm on 582 action labels from two games. Each model matched 504/949 tools, 55/397 active tools, 0/194 tool and pointer pairs, and 8/203 tool and first key pairs. No measured decision changed from incorrect to correct or vice versa. Keep both checkpoints for analysis. Prioritize wider coverage of labeled active actions before repeating visual pretraining.

## Proposed schedule

| Window | Milestone |
|---|---|
| Dec 29 – Jan 4 | Record the V6 competition result, complete development comparisons and audit Gym demonstrations. Resolve any runtime failures before spending a daily slot. |
| Jan 5 – Jan 24 | Improve the two most common failure types. Retain only changes with broad paired gains. Train a fast controller on Kaggle if the collected labels meet the quality checks. |
| Jan 25 – Feb 14 | Freeze promising candidates. Compare across untouched games and full ten-minute episodes. Reserve an independent set for the final comparison. |
| Feb 15 – Feb 26 | Verify the exact offline notebooks, startup time, dependency availability and source credits. Leave time for failed or slow competition reruns. |
| By Feb 26 | Select up to two eligible, scored finalists. Favor the most reliable generalist and a second candidate with complementary strengths if it also passed the checks. Recheck the official deadline, currently March 1, 2027 at 23:59 UTC. |

**Reproduction.** The [source directory](../agent/adaptive/) contains the controller, collection settings, scoring logic and a text-only notebook builder. Running `python3 agent/adaptive/build.py` from the repository root regenerates both competition candidates and five practice notebooks from the tracked V6 source. The builder does no training. The notebooks preserve credits to [ozertuu and the upstream contributors](https://www.kaggle.com/code/ozertuu/gga-agent-0-429). Generated examples, weight files and secrets stay outside Git.
