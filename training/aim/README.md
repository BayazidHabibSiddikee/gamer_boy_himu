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
