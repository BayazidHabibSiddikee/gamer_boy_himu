# GGA Adaptive Generalist V2

[Competition plan](../../docs/GGA_FIRST_PLACE_PLAN.md) · [Dataset inventory](../../docs/gga-collection.csv)

| File | Purpose |
|---|---|
| [Opening comparison V3](handoff/gga-opening-comparison-v3.ipynb) | Compare V6 and [QuickStartAgent](quick_start.py) across 14 games with seeds 2741 and 3187. Both use the V6 QwenAgent. Budget 70 minutes of gameplay plus startup. |
| [Practice notebook](practice/gga-paired-practice-lab-v2.ipynb) | Run paired comparisons on Kaggle. Review `summary.json`, `paired.csv` and `episodes.json` in Output. |
| [Sustain check](sustain/gga-paired-sustain-check-v1.ipynb) | Follow up the short confirmation with 600-second episodes on the same eight games and fresh seeds. This is a durability check, not an independent holdout. |
| [Submission notebook](submission/gga-adaptive-generalist-v2.ipynb) | Offline agent for a Kaggle competition rerun. |
| [decision.py](decision.py) | Action handling and feedback to the vision-language model. |
| [settings.py](settings.py) | Game selection, random seeds and time limits. |
| [practice.py](practice.py) and [report.py](report.py) | Matched gameplay collection and per-game comparisons. |

The notebooks are self-contained. Their corresponding `kernel-metadata.json` files describe the inputs. Use an offline Kaggle RTX PRO 6000 session for the practice and submission notebooks. The sustain check uses about 5 hours 20 minutes of game time, plus startup and browser overhead. To rebuild from the tracked V6 notebook after editing the Python sources, run `python3 agent/adaptive/build.py` at the repository root. This command assembles JSON only and does not train a model.

## Sustain result

The [Kaggle sustain run](https://www.kaggle.com/code/bayazidhs/gga-paired-sustain-check-v1)
completed 32 ten-minute episodes without errors. On the same eight games and
two seeds, Adaptive V2 averaged 0.260 and V6 averaged 0.298. The mean paired
delta was -0.0380. Large V2 losses on Zero Volt X and Pulsegrid outweighed its
gains on Canvas TD. Keep V6 as the fallback. The score table is
[`paired.csv`](../../docs/gga-sustain-v1-paired.csv).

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

## Source notices

The notebooks adapt [Ertuğrul Özer's GGA Agent 0.429+](https://www.kaggle.com/code/ozertuu/gga-agent-0-429) via [our saved baseline](../kaggle-strong-generalist-v1). The inherited code includes the [QwenFN planner and actor](https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent), [Tong Hui Kang's public solvers](https://www.kaggle.com/code/huikang/gga-public-solver) and dfranzen's model serving setup. Full credits and historical notes appear in each notebook. See the [Apache 2.0 license text for upstream notebook code](UPSTREAM-APACHE-2.0.txt).

This adaptation changes control parsing, action validation, timing, pointer handling, loop detection and error reporting. It adds a separate evaluation notebook using [the fixed practice pack](https://www.kaggle.com/datasets/dabblingfrancis/gga-practice-pack-fixed). Model weights, the competition harness and the games are external inputs with their own terms. They are omitted from this directory.
