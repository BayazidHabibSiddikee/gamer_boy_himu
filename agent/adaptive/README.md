# GGA generalist comparisons

[Competition plan](../../docs/GGA_FIRST_PLACE_PLAN.md) · [Dataset inventory](../../docs/gga-collection.csv)

| File | Purpose |
|---|---|
| [Qwen Game Gym V1](qwen_gym/gga-qwen-game-gym-v1.ipynb) | Compare V6 with Quick Start V3 using actual Qwen decisions on eight Game Gym games. |
| [Sample check](samples/gga-sample-check-v1.ipynb) | Play the four published games for ten minutes each on Kaggle CPU with the same dispatcher as the competition notebook. |
| [Motion prediction](../../training/lead/README.md) | Train and evaluate a separate moving-target predictor on Kaggle. |
| [Open Jam calibration](jam_audit/calibrate.py) | Recheck the five initially unresolved games. [All 23 results](../../docs/gga-jam-calibration.csv) are from Kaggle CPU. |
| [Open Jam holdout](jam/gga-open-jam-holdout-v3.ipynb) | Compare the frozen V6 and V3 agents across those 23 games. Save the panel for an independent evaluation after development. |
| [Quick Start Endurance V3](quick_sustain/gga-quick-start-endurance-v3.ipynb) | Compare V6 and Quick Start over 600 seconds on eight games with seeds 3671 and 3967. Allow 5 hours 20 minutes of gameplay plus startup and browser overhead. |
| [Quick Start V3](quick_entry/gga-quick-start-v3.ipynb) | Private competition candidate. Four sample solvers and the Quick Start wrapper around V6 Qwen for other games. Saved without execution. |
| [Gym Handoff](gym/gga-gym-handoff-v1.ipynb) | Compare the opening policies with one scripted Game Gym player on Kaggle CPU. |
| [Number Start](number/gga-number-start-v1.ipynb) | Check the first automatic input and the player's first action on Paddle Duel. |
| [Opening comparison V3](handoff/gga-opening-comparison-v3.ipynb) | Compare V6 and [QuickStartAgent](quick_start.py) across 14 games with seeds 2741 and 3187. Both use the V6 QwenAgent. Budget 70 minutes of gameplay plus startup. |
| [Practice notebook](practice/gga-paired-practice-lab-v2.ipynb) | Run paired comparisons on Kaggle. Review `summary.json`, `paired.csv` and `episodes.json` in Output. |
| [Sustain check](sustain/gga-paired-sustain-check-v1.ipynb) | Follow up the short confirmation with 600-second episodes on the same eight games and fresh seeds. This is a durability check, not an independent holdout. |
| [Submission notebook](submission/gga-adaptive-generalist-v2.ipynb) | Offline agent for a Kaggle competition rerun. |
| [decision.py](decision.py) | Action handling and feedback to the vision-language model. |
| [settings.py](settings.py) | Game selection, random seeds and time limits. |
| [practice.py](practice.py) and [report.py](report.py) | Matched gameplay collection and per-game comparisons. |

Each notebook's `kernel-metadata.json` describes its inputs. Use offline Kaggle RTX PRO 6000 sessions for the Qwen notebooks. Both endurance checks use about 5 hours 20 minutes of game time each, plus startup and browser overhead. To rebuild from the tracked V6 notebook, run `python3 agent/adaptive/build.py` at the repository root. This command assembles JSON only.

[Quick Start Endurance version 4](https://www.kaggle.com/code/bayazidhs/gga-quick-start-endurance-v3/versions/4)
uses the [original practice pack](https://www.kaggle.com/datasets/teddybrown414/gga-practice-pack).
Kaggle dropped the earlier fixed pack from the inputs when saving a new
version. The builder now checks each selected reader against the game files
before launching the Qwen server. The older completed runs still refer to
their own source versions. Rebuilding a notebook does not rerun it.

## Qwen evaluation on Game Gym

[Version 2](https://www.kaggle.com/code/bayazidhs/gga-qwen-game-gym-v1/versions/2)
plays 32 two-minute rounds. Both arms use the same Qwen actor and background
planner. Only the opening wrapper differs. Each of eight games starts with
seeds 6407 and 6551, alternating the order of play. Browser randomness uses
the requested seed. Generation and delivery times can vary. The opening
metric records the first step in Qwen's decision loop. The replies field
counts completed, nonempty actor responses separately from planner calls.

The recorder strips identifiers, keeps scores out of the observations and
exports paired.csv, episodes.json and summary.json. Check raw differences
within each game. Some normalized scores reach the practice cap even when
raw points differ. A missing raw reading leaves the pair unresolved.
An episode failure excludes both players in that pair. Keep recordings
private. The separate [sample check](https://www.kaggle.com/code/bayazidhs/gga-sample-check-v1)
tests the public solver path without loading Qwen. The first run expected the
competition's score readers. The participant kit omits those readers, so
its score fields cannot be used. The updated benchmark captures screens.
Use `python3 agent/adaptive/build_samples.py --calibration` to package the
short [display check](https://www.kaggle.com/code/bayazidhs/gga-sample-display-v1)
in /dev/shm.

Rebuild with `python3 agent/adaptive/build_qwen_gym.py` and
`python3 agent/adaptive/build_samples.py`. Run
`python3 agent/adaptive/test_comparisons.py` for reporting and code checks.
These commands only handle source text and synthetic report records.

## Independent Open Jam comparison

The [inventory](../../docs/gga-collection.csv) reserves the scored games in
[Alex Chilton's Open Jam pack](https://www.kaggle.com/datasets/alexchilton/gga-open-jam-games-test-set)
after excluding trivial games, Off-Line and Radius Raid. The 23 game keys
matched the current registry. These games stay out of training. Keep their
recordings private and check the individual game licenses before sharing.

The [first CPU run](https://www.kaggle.com/code/bayazidhs/gga-open-jam-calibration-v1/versions/1)
played two minutes per game with no input and with the pack's random player.
Both used browser seed 5101 and the random player used input seed 0.
The [first report](../../docs/gga-jam-calibration-v1.json) includes all
attempts and serial retries. Its source is in commit `ca2e206`. Eighteen
games returned two valid raw scores. The [second run](https://www.kaggle.com/code/bayazidhs/gga-open-jam-calibration-v1/versions/2)
repeated both policies on each of the five unresolved games, one browser
at a time with a 1,200-second wall limit. All ten [recheck episodes](../../docs/gga-jam-calibration-v2.json)
finished with no rejected actions, relaunches or timeouts.

The [combined table](../../docs/gga-jam-calibration.csv) retains the first
18 pairs and replaces only the five unresolved pairs. All 46 selected
episodes reached 120 game seconds. Twenty games had two raw readings,
with random input ahead in 17 and tied in three. Captain Katamov, Lazer Car
and Sopwith Back stayed on the menu when idle and earned a normalized zero
without a raw score. Seven random runs reached or exceeded the pack's
reference. Idle play scored 0 versus the published 1 on Glitched 15 and
4 versus 7 on Hyperspace. These observations check the scoring process.
Neither Qwen policy has played this panel.

The two private GPU notebooks use [seed 5501](https://www.kaggle.com/code/bayazidhs/gga-open-jam-holdout-v3/versions/3)
and [seed 5801](https://www.kaggle.com/code/bayazidhs/gga-open-jam-holdout-v3-seed-5801/versions/1).
Both are quick saves. All 16 code cells and inputs in each matched the
downloaded copy. They reverse play order across seeds. Each notebook runs
46 episodes totaling 92 minutes of game time. The [per-game allowances](jam_plan.py)
use the slower final measurement from the first calibration, extrapolated
to two minutes, plus 30% and 140 seconds rounded up to whole minutes.
They total 6.6 hours per notebook before model startup and notebook overhead.
This is a budget, not a prediction of GPU performance.

Build the second seed with `python3 agent/adaptive/build.py --second-seed-dir /dev/shm/gga-jam-seed-5801`.
After both GPU runs, use `python3 agent/adaptive/jam_plan.py seed5501/episodes.json seed5801/episodes.json --output combined`.
The merger checks the game, policy, seed and duration of the 92 records.
Only the combined report has `both_seeds` set to true.

The player's inputs exclude game identity
and score readings. Compare raw points within a game and count one outcome
per game based on its mean paired difference. Review both seeds separately.
Missing raw readings stay unresolved. When the reader records menu time,
no play, no runtime failure and a valid normalized zero, the report marks
that episode `menu_only`. It retains the zero in the normalized comparison
and leaves the raw difference blank. An unexplained missing reading or
reader failure prevents a normalized comparison too. Inspect `complete`
and `normalized_complete` separately. Normalized results are secondary
because the references are weak and different scores can both reach 1.
The full ten-minute comparison measures sustained play separately.

## Long key holds

The [Kaggle sequence audit](https://www.kaggle.com/code/bayazidhs/gga-sequence-timing-v1/versions/2)
exports sequence counts and a compressed archive of commands. To verify the
[combined report](../../docs/gga-sequence-timing.json) from the repository root,
place `sequence-timing.json` and `commands.jsonl.gz` in the same directory and run

```sh
python3 agent/adaptive/sequences/replay.py PATH_TO_DIRECTORY --check docs/gga-sequence-timing.json
```

The verifier recomputes the Kaggle counts before adding `holds` and
`reminder_opportunities`. These fields estimate key activity from simple
1.6-second commands. The recordings lack a full history of physical key events.
Five of 32 episodes contained repeated requests spanning at least 20 seconds.
On Zero Volt X seed 2369, V6 reached 190 points at 33 seconds. Repeated Z requests
spanned 132.2 to 599.8 seconds. That timing cannot explain the initial stall.

[Key Hold Comparison V4](https://www.kaggle.com/code/bayazidhs/gga-key-hold-comparison-v4)
is a private GPU draft. It compares V6 and V4 on Zero Volt X and Bounce Back
over three fresh seeds, totaling two hours of game time. V4 checks the live held
keys and current input program. It reminds the planner after 20 seconds and
at most once per minute thereafter during the same hold. Check `reminder_times`
in `episodes.json` before attributing a score change to this intervention.
The two games were selected from earlier results and require broader follow-up.

## Sustain result

The [Kaggle sustain run](https://www.kaggle.com/code/bayazidhs/gga-paired-sustain-check-v1)
completed 32 ten-minute episodes without errors. On the same eight games and
two seeds, Adaptive V2 averaged 0.260 and V6 averaged 0.298. The mean paired
delta was -0.0380. Large V2 losses on Zero Volt X and Pulsegrid outweighed its
gains on Canvas TD. Keep V6 as the fallback. The score table is
[`paired.csv`](../../docs/gga-sustain-v1-paired.csv).

### When the lead changed

The [Kaggle timing analysis](https://www.kaggle.com/code/bayazidhs/gga-sustain-timing-v1/versions/2)
read the same 32 ten-minute recordings at five time points. The
[report](../../docs/gga-sustain-timing-v1.json) covers V2 and V6 only.

| Elapsed | Mean V2 minus V6 | Same winner as at 600 s | Opposite winner | Tied at either time |
|---|---:|---:|---:|---:|
| 75 s | +0.0266 | 5 | 6 | 5 |
| 150 s | +0.0150 | 8 | 6 | 2 |
| 300 s | +0.0139 | 11 | 3 | 2 |
| 450 s | −0.0638 | 12 | 2 | 2 |
| 600 s | −0.0380 | 15 | 0 | 1 |

The [analysis script](horizons/timing.py) counts a score reading only once
the next observation has arrived. At 75 seconds all recordings had readings
and the most recent observation used was at most 0.4 seconds earlier.
Final scores come from the harness. All 32 matched the saved paired CSV.
These are overlapping portions of the same games. A separate 75-second
run can behave differently because the model sees the time remaining.

V6 sent 315 automatic inputs after the player took control. Of these, 301
occurred after 75 seconds across seven episodes. Some could help restart a
game. The V3 comparison needs full rounds to measure the net effect of
removing them. Inspect `timing.json` alongside `paired.csv` and
`summary.json`. Both V3 notebooks on Kaggle are quick saves. A Completed
label on a quick save does not demonstrate successful gameplay or serving.

## Opening comparison

The [trace audit](../../docs/gga-opening-audit.csv) covers 80 episodes from
Paired Practice Lab versions 1 to 3. Versions 1 and 2 repeat the same games
and seeds. The first step outside `opening_or_keep` marks the handoff.
Only non-skip actions in that mode count as automatic inputs. The wait
column adds time from each `turn-wait` to the following observation.

In 32 episodes the model waited 10.2 seconds while the wrapper sent 25
inputs. In all eight Radius Raid episodes the handoff followed the sixth
click at 2.8 seconds. V3 keeps the center click when the opening sequence
starts with clicks, and gives key sequences up to three attempts. Once Qwen
takes over it handles future menus. This could slow down restarts on some games.

Use the paired raw scores and first gain alongside timing in `paired.csv`.
The new traces include time to model control, initial inputs and later
automatic inputs. The practice and sustain notebooks on GitHub include this
instrumentation for future runs. Earlier Kaggle versions used the original
recorder. Use commit `e47c77e` for the exact sustain V1 source.

### Scripted player results

[Gym Handoff](https://www.kaggle.com/code/bayazidhs/gga-gym-handoff-v1)
completed 32 twenty-second episodes on Kaggle CPU. Within each pair both
wrappers used the same Game Gym player, game and requested seed. The
order alternated. All runs reached 20 seconds without rejected actions.
V3 won **10** pairs, tied **5** and lost **1**.

| Metric | V6 | V3 |
|---|---:|---:|
| Median time to first player decision | 10.2 s | 1.6 s |
| Automatic inputs before the player took control | 302 | 38 |
| Automatic inputs after the player took control | 55 | 0 |
| Episodes with a positive reading | 12/16 | 15/16 |

The [paired results](../../docs/gga-gym-handoff-v1-summary.json) and
[per-episode records](../../docs/gga-gym-handoff-v1-episodes.json) use
each game's own score units. Bullet Storm, Falling Blocks, Fair Mines and
Bubble Merge improved on both seeds. Paddle Duel tied once and improved
by one point once. Brick Breaker gained 240 points on seed 2741 and lost
330 on seed 3187. Vector Rocks and Sunset Racer tied twice each.

The scripted player knows the game and has no background coach. An
8.6-second difference takes up a large share of these short rounds. The
next step is the longer V6 versus V3 comparison with Qwen on the practice
pack. Keep the agent and inputs fixed between runs.

In the [number-key follow-up](https://www.kaggle.com/code/bayazidhs/gga-number-start-v1),
the experimental wrapper recognized “Press 1 to start” and sent 1 in place
of Space at 0.4 seconds. In both arms the scripted player pressed 1 at 1.6
seconds and then sent held inputs. All [three pairs](../../docs/gga-number-start-v1.json)
scored zero. Keep this change separate from the Qwen comparison.

Run `python3 agent/adaptive/build_gym.py` after building the opening
notebook to assemble these two private CPU notebooks. The program writes
JSON only. They use the [Game Gym](https://www.kaggle.com/datasets/abishek9324/gga-game-gym)
input and the competition harness on Kaggle.

## Source notices

The notebooks adapt [Ertuğrul Özer's GGA Agent 0.429+](https://www.kaggle.com/code/ozertuu/gga-agent-0-429) via [our saved baseline](../kaggle-strong-generalist-v1). The inherited code includes the [QwenFN planner and actor](https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent), [Tong Hui Kang's public solvers](https://www.kaggle.com/code/huikang/gga-public-solver) and dfranzen's model serving setup. Full credits and historical notes appear in each notebook. See the [Apache 2.0 license text for upstream notebook code](UPSTREAM-APACHE-2.0.txt).

This adaptation changes control parsing, action validation, timing, pointer handling, loop detection and error reporting. It adds a separate evaluation notebook using [the fixed practice pack](https://www.kaggle.com/datasets/dabblingfrancis/gga-practice-pack-fixed). Model weights, the competition harness and the games are external inputs with their own terms. They are omitted from this directory.
