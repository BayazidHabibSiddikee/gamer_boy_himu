# GGA generalist comparisons

[Competition plan](../../docs/GGA_FIRST_PLACE_PLAN.md) · [Dataset inventory](../../docs/gga-collection.csv)

| File | Purpose |
|---|---|
| [Open Jam calibration](jam_audit/calibrate.py) | Check the score readers on the 23 reserved games with idle and random inputs on Kaggle CPU. |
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

Use [Quick Start Endurance version 2](https://www.kaggle.com/code/bayazidhs/gga-quick-start-endurance-v3/versions/2)
or later. Version 1 omitted the collector's `Counter` import. The builder now
checks for missing global names in notebook code and separately in each
Python file it writes. This static check cannot verify runtime inputs or GPU
behavior. All 17 code cells in the second quick save matched the local source.

## Independent Open Jam comparison

The [inventory](../../docs/gga-collection.csv) reserves the scored games in
[Alex Chilton's Open Jam pack](https://www.kaggle.com/datasets/alexchilton/gga-open-jam-games-test-set)
after excluding trivial games, Off-Line and Radius Raid. The 23 game keys
matched the current registry. These games stay out of training. Keep their
recordings private and check the individual game licenses before sharing.

The [CPU calibration](https://www.kaggle.com/code/bayazidhs/gga-open-jam-calibration-v1)
plays two minutes per game with no input and with the pack's random player.
Both use browser seed 5101. Each random player starts with input seed 0.
The job requests two browsers at a time and repeats both runs serially if
either fails. It records all attempts in `calibration.json`. Check for missing
readings, truncated episodes and changes from the published idle score.
A random player can fail to start a game with a working reader.

The [reserved GPU comparison, version 2](https://www.kaggle.com/code/bayazidhs/gga-open-jam-holdout-v3/versions/2)
is a private quick save. All 16 code cells matched the downloaded copy.
It runs 92 episodes on seeds 5501 and 5801, alternating the order of V6
and V3 within pairs. Allow 3 hours 4 minutes of game time, plus model
startup and browser overhead. The player's inputs exclude game identity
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
