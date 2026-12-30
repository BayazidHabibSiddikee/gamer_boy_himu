# Learning where to click

The [Kaggle CPU run](https://www.kaggle.com/code/bayazidhs/gga-click-refinement-v1/versions/1)
used 1,069 accepted left clicks from 32 ten-minute practice sessions. Each
example pairs an action with the screenshot taken at that decision. The
recorder excludes automatic opening actions, steps without an image, and
all but three clicks per 12-pixel tile per episode. The recorded coordinates
express the player's choice. They may include mistakes.

The model ranks a 7 by 7 grid of nearby points using local contrast, edge
and symmetry features. It gives each game equal total weight and balances
the original point against its neighbors. Each evaluation excludes one
entire game from training. The weights saved on Kaggle after evaluation
use all eight games.

For each recorded click, we measure how often the model can recover the
original coordinates after adding independent Gaussian offsets with a
standard deviation of 12 pixels per axis. A hit lands within 10 pixels.
We also run it on the exact coordinates to measure damage from unnecessary
corrections. Metrics give each game one vote. The same point can be a good
match to a recording and a poor move in the game.

## V1 decision

Keep this model out of the agent. In the [report](refinement-report.json)
recovery improved from **31.30% to 34.45%**, while the model moved **8.51%**
of exact clicks outside the tolerance. Average distance fell only from
14.76 to 14.57 pixels. The two largest recovery gains came from Klondike
and Bounce Back, with only 29 and 22 clicks respectively. On Pulsegrid
recovery fell. This experiment measures synthetic error recovery only.

## Six-pixel limit

[Version 2](https://www.kaggle.com/code/bayazidhs/gga-click-refinement-v1/versions/2)
repeated the original experiment and added a second set of shifts with a
standard deviation of three pixels per axis. The limited variant moves
toward the same winning point by at most six pixels. It uses the same learned
weights. The [results](limited-report.json) reproduce the original noisy hit
rates and exact-click damage in every game. The games were already used to
design the follow-up, so this is a development comparison.

| Initial error distribution | Hit radius | Unchanged | V1 | Limited |
|---|---:|---:|---:|---:|
| 12 pixels per axis | 10 px | 31.30% | 34.45% | 33.56% |
| 3 pixels per axis | 10 px | 99.38% | 88.33% | 97.64% |
| 3 pixels per axis | 5 px | 76.96% | 63.19% | 70.23% |

The six-pixel limit protects exact clicks at the ten-pixel threshold by
construction. On nearly accurate clicks the average error still grew from
3.70 to 4.17 pixels. Leave pointer behavior unchanged until we have a
reliable way to identify genuine misses and test corrections in live games.
