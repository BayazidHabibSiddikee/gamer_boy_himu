# Collection Status — 2026-11-29

## Update — 2026-12-18: targeted progress traces

- Collected two 60-second salted runs each for Blarglike and Cavebots using
  the progress-producing agent, with the exact observed frames saved. Visible
  Blarglike HUDs reached Floor 4 / Score 8 and Floor 3 / Score 6. Cavebots
  ended both runs at Stone 12 / Iron 12 / Energy 1; the two visible Cavebots
  layouts appeared the same, so they do not establish map diversity. All four
  episodes completed with zero refused or dropped actions.
- The first hash-matched import had 467 pairs (193 Blarglike, 274 Cavebots)
  and its fine-tune selected epoch 0, leaving holdout metrics unchanged. The
  checkpoint weights are identical to the seed-diverse model. After the
  temporary filesystem was cleared, the source episodes and earlier train and
  holdout shards were re-created or found unavailable. The four source runs
  now persist under `runs/progress-data-v2-seed1` and
  `runs/progress-data-v2-seed2`; their hash-matched import is under the ignored
  `trajectories/progress-traces-v2` directory.
- The persisted import contains 635 pairs (246 Blarglike, 389 Cavebots), with
  zero missing frames, image-hash mismatches, tar errors, or orphan members.
  The old 8,090-example training set and 1,600-example holdout were also
  temporary and have not been recovered. We created a fresh 949-pair
  validation-only set at `trajectories/progress-holdout-v1` and fine-tuned the
  seed-diverse checkpoint on the 635 persisted pairs. Exact tool accuracy
  remained 26.765% (Asteroid 0/248, Blarglike 55/158, Cavebots 51/248,
  OffLine 148/295), while holdout loss fell from 34.1838 to 21.2225. On a
  one-minute same-salt full-agent run, both the fine-tuned candidate and the
  original seed-diverse checkpoint reached $900 in Asteroid Capitalist. On a
  separate salt, candidate reached $930 and reflex-only reached $540; another
  holdout run was $900 versus $530. This validates the fast policy against
  reflex, but does not establish a gain from these additional traces over the
  seed-diverse checkpoint. Keep the fine-tune experimental. Continue collecting
  varied Cavebots survival/build states and new Blarglike maps before another
  update.

## Update — 2026-12-18: visual dungeon navigation

- Added a brief-triggered grid navigator to `agent/agent.py`. It detects the
  yellow player and cyan stairs from the screenshot, estimates walkable cells,
  routes with BFS, and issues one 80 ms arrow press at a time. It waits for
  observed movement and blocks a direction after a stalled move.
- A 30-second local Blarglike harness run reached **Floor 4 / Score 4** and
  showed `MISSION SUCCESS`, versus the previous repeated controller's
  `Score: 1`. It completed 144 observations with zero agent errors, refused
  inputs, dropped inputs, or browser hangs. The harness has no private score
  reader, so this is a visible HUD result rather than a normalized GGA score.
  Artifacts: `/tmp/gga-grid-nav-v1-30s`.
- A second 30-second run using the harness salt option also reached Floor 4 /
  Score 4 with zero agent errors or refused inputs. Its visible dungeon layout
  matched the first run, so count this as a repeatability check, not evidence
  of performance on a different map. Artifacts:
  `/tmp/gga-grid-nav-v1-seed2-30s`.
- Only one visible map layout has been measured; evaluate a genuinely different
  map before promoting. The generalist submission notebook's embedded agent
  source has been synchronized with `agent/agent.py`.
- A matched-duration 30-second public-game run with the optional
  `gga-four-game-seed-diverse-v1.pt` enabled showed Asteroid `$530`, Blarglike
  `Score: 4`, Cavebots `Stone: 1`, and OffLine `Score: 30`. On a companion
  30-second run with the optional CNN disabled, the visible readings were
  `$420 / Score: 4 / Stone: 0 / Score: 30`. Both runs completed all four games
  with zero agent errors or refused inputs. Asteroid rendered at 0.998 versus
  0.874 speed; Cavebots at 0.847 versus 0.802. The model-facing readings
  improved, but these are short raw HUD comparisons on the same default
  layouts, not normalized scores or a multi-seed promotion result. The CNN
  remains opt-in. Artifacts: `/tmp/gga-grid-nav-fourgame-30s` and
  `/tmp/gga-grid-nav-seeddiverse-30s`.

## Update — 2026-12-18: Cavebots targeted exploration

- A frame-captured diagnostic showed the current Cavebots fallback spending
  actions on arrow keys that only scroll the camera. In 30 seconds it ended at
  Stone 0 / Iron 0. The brief says left-clicking a block beside open ground
  digs, so a controlled mouse sweep along the visible cave edge was tried.
- The sweep exposed contextual tooltips, including `Iron resource (4)` and
  `Hard terrain, can build here`, and ended at Stone 6 / Iron 0 in the first
  probe. A follow-up screenshot-grounded reflex now sweeps the same edge at
  spaced intervals without camera scrolling.
- Two 30-second runs of the reflex ended at **Stone 11 / Iron 2** (default
  seed) and **Stone 11 / Iron 5** (salted seed). Both episodes completed with
  zero refused or dropped actions. The harness has no Cavebots score reader;
  resource HUDs are observable progress signals, not normalized scores or
  proof of longer Core survival.
- This creates a better source policy for targeted Cavebots exploration. The
  fixed normalized sweep remains the active Cavebots reflex. A screenshot-based
  corridor/terrain selector was also tried on the default and salted layouts;
  it reached Stone 11 / Iron 1 and Stone 11 / Iron 0, then an optimized version
  reached Stone 8 / Iron 0 on the default layout. Its slowest measured agent
  call was 263 ms before optimization; after optimization the call max was 153 ms,
  but the resource reading regressed. Keep the adaptive selector out of the
  active path until its target ranking improves.
- Artifacts: `/tmp/gga-cavebots-diagnostic-30s`,
  `/tmp/gga-cavebots-click-probe`, `/tmp/gga-cavebots-reflex-v1-30s`, and
  `/tmp/gga-cavebots-reflex-v1-salted`, `/tmp/gga-cavebots-adaptive-v1-default`,
  `/tmp/gga-cavebots-adaptive-v1-seed2`, and `/tmp/gga-cavebots-adaptive-v2-default`.

## Update — 2026-12-18

- External-data scouting found a small, potentially useful 24-game action corpus:
  [Shofo's gameplay sample](https://huggingface.co/datasets/Shofo/shofo-gameplay-24-games)
  advertises two hours of frame-aligned keyboard/mouse data and MIT training
  terms, but requires a signed-in user to review and accept access conditions.
  It lacks GGA goal/progress labels, so it is only a candidate for generic
  pretraining; see `docs/DATA_EXPANSION.md` for the license screen and gates.
- Larger alternatives were not adopted: NitroGen is marked CC BY-NC 4.0;
  GameDojo states non-commercial research terms for its code/environments;
  GameHorizon says the recordings are research-use; Datoric requires a
  commercial license. Publicly visible does not mean appropriate for this
  prize submission or the later app.
- A short four-game A/B exposed a brittle OffLine perception error: the old
  detector mistook blue health pickups for the purple player and downsampled
  away the thin path. The revised 256px nearest-neighbor detector finds the
  compact purple player and the path. With the trained CNN enabled, a reflex
  gated by the brief's "stay on the green line" objective reached HUD score 32
  in 30 simulated seconds; the earlier CNN-only run reached 3. On the same
  combined run, other visible HUDs were Asteroid `$490`, Blarglike `Score: 1`,
  and Cavebots `Stone: 1` / `Iron: 0`. All four episodes had zero agent errors
  and zero refused inputs. The participant harness reports `score=null`; these
  are raw visual HUD readings from one short default-seed run, not normalized
  competition scores. Run artifacts: `/tmp/gga-eval-fourgame-routed-v1`.
- Fixed the same detector in the trajectory collector and gathered 600 new
  `vision_linefix_v2` samples (166 Asteroid Capitalist, 182 Blarglike, 124
  Cavebots, 128 OffLine). Integrity audit: 600 complete image/JSON pairs, zero
  errors/orphans/unbacked manifest rows. Warm-starting from the current model
  and training on the original 4,000 plus these 600 reduced fresh-holdout loss
  from 0.7987 to 0.7179, while tool accuracy stayed 93.25% (1,492/1,600).
  The experimental repo checkpoint
  `training/outputs/gga-four-game-linefix-v3.pt` was not promoted: one 30-second
  run showed HUD values `$460 / 1 / Stone 1 / OffLine 30`, slightly below the
  prior model-plus-reflex run `$490 / 1 / Stone 1 / OffLine 32`. Keep
  `gga-four-game-v2.pt` as the current model pending repeated score evaluation.
- The local main corpus has **4,091,776 manifest rows** in 3,996 shards, but an
  archive audit found only **1,396,099 complete image/JSON pairs** (34.1%); three
  shards have truncated tails. Its collection policy is `random`, so it is not
  suitable for direct screenshot-to-action cloning even after salvaging intact
  pairs. Keep it for visual/action-effect pretraining if useful.
- The three larger burst folders contain 91,552 unique manifest rows, but only
  **29,849 complete tar pairs** survive the archive audit; seven shards have
  truncated tails. Worker and merged manifests duplicate the same rows.
- The small curated train and held-out datasets are intact: 1,159 and 233
  complete pairs respectively.
- The curated four-game traces contain 1,159 training samples and 233 samples
  from separate held-out runs. The current validated checkpoint reached 87.98%
  held-out tool accuracy overall, with Cavebots at 55.9%; this is an action-label
  metric, not a game score.
- A filtered retraining run on the same small curated set scored 63.95% overall
  and 0% on Asteroid Capitalist, so it is not promoted. The trainer now excludes
  `random` policy labels by default and supports game/policy filters.
- The 2026-12-18 4,000-row vision collection under `/tmp/gga-public4-expanded`
  was invalid: only 738 image/action members remained in its tar shards because
  partial shards were truncated at episode restart. Do not train from that run.
- The harvester now repairs the unfinished tar tail and appends across episode
  restarts. A two-episode collection check produced 14 manifest rows and 14
  complete tar pairs. The first full retry exposed the missing end-marker case
  and was discarded. The clean retry at `/tmp/gga-public4-verified` finished
  with 4,000 manifest rows and 4,000 intact pairs (zero orphan files/errors):
  asteroid_capitalist 1,022, blarglike 949, cavebots 1,092, off_line 937.
- A warm-start, game-balanced fine-tune on the verified set plus the original
  curated traces trained on 5,159 pairs. Selecting the best epoch gave 88.41%
  held-out tool accuracy (206/233) versus 87.98% (205/233) for the existing
  checkpoint; Cavebots was 57.6% (34/59) versus 55.9% (33/59). This one-sample
  margin is provisional; a separate fresh holdout is being collected before
  promoting `/tmp/gga-public4-vision-best.pt`.
- Training has now been authorized for the four public games first. Broader
  game coverage follows after the four-game policy has been measured.
- A separate fresh holdout at `/tmp/gga-public4-holdout` contains 1,600 intact
  pairs: Asteroid 436, Blarglike 250, Cavebots 321, OffLine 593. On it, the
  warm-start baseline scored 72.50% overall and the four-game fine-tune scored
  93.25% (1,492/1,600). Per-game candidate tool accuracy: 99.1%, 100%, 67.6%,
  and 100%, respectively. These are action imitation metrics, not game scores.
- The sequence decoder and heads are now part of `FastPolicy`. A sequence-head
  audit showed 80.6% sequence-tool accuracy and 100% first-button accuracy, but
  only 50.2% first-key accuracy on correctly predicted sequences. The checkpoint
  is a usable development artifact, not a competition-ready policy; key control
  and actual gameplay score remain to be improved/evaluated. Current artifact:
  `/tmp/gga-sequence-v2-keyfix.pt`.
- The first live four-game run exposed that the learned policy acted before
  starting games. The agent now sends explicit opening actions before planner
  or CNN control: click Play for Asteroid/Cavebots and press Space for OffLine.
  With that fix, all four games ran for 30 simulated seconds with zero agent
  errors and zero refused inputs (Asteroid 145 decisions, Blarglike 88,
  Cavebots 111, OffLine 149). The participant harness returned `score=None`;
  visible game HUDs showed Asteroid `$490`, Blarglike `Score: 1`, Cavebots
  `Stone: 1` / `Iron: 0`, and OffLine `Score: 3`. This short single-seed run
  confirms the games start and inputs execute, but the low Blarglike/Cavebots
  progress shows the policy still needs improvement. Artifacts:
  `/tmp/gga-eval-fourgame-v2-final`.
- The 32 GB main harvest is available locally. Its 1.396M intact pairs are
  random-policy frames, so they remain excluded from action imitation. Added
  `training/pretrain_visual.py` to use those frames for label-free VICReg
  encoder pretraining, with the curated four-game traces reserved for action
  fine-tuning and the 1,600-pair holdout reserved for evaluation. This is a
  proposed training path; it has not yet been run or shown to improve gameplay.
- A generic all-game Kaggle inference notebook is prepared at
  `agent/gga_generalist_submission.ipynb`. It uses the audited Qwen3.8
  SGLang path and the local async planner for every game, with no public-game
  solver routing and no model-generated Python execution. Notebook JSON/code
  and the embedded agent modules parse, but the notebook has not run on Kaggle.
  The Intel model and MTP drafter use Qwen Community License 1.0; the attached
  serving bundle and dependencies still need a complete license inventory
  before public release.

## Update — 2026-12-18: four-game data expansion

- Image-only VICReg pretraining on 2,048 intact frames from five audited
  random-corpus shards was tested before broadening beyond the four practice
  games. Fine-tuning the resulting checkpoint as a full model discarded its
  random-initialized action heads over the useful trained heads and scored
  79.69% on the separate 1,600-pair holdout, including 0% Cavebots (0/321).
  This candidate was rejected. A corrected transfer kept the
  seed-diverse action heads and replaced only the visual encoder; fine-tuning
  on the same 8,090 curated four-game pairs returned 93.25% accuracy but had
  0.7695 holdout loss versus 0.5787 for the seed-diverse checkpoint. Its
  per-game accuracies matched the existing candidate, and no gameplay gain was
  established. Neither VICReg candidate is promoted; the seed-diverse
  checkpoint remains preferred. The four-game stage continues before
  expanding to other games.

- Collected 2,400 additional `vision_more_v1` samples from the four public
  practice games: Asteroid 597, Blarglike 684, Cavebots 558, and OffLine 561.
- Integrity audit passed: all 2,400 manifest rows have complete image/action
  pairs, with no missing pairs, orphan files, or shard errors. The collection
  is stored locally at `/tmp/gga-public4-vision-more-v1`.
- Fine-tuned a separate candidate on 7,000 four-game training pairs (4,000
  verified + 600 line-fix + 2,400 new), retaining the separate 1,600-pair
  holdout. Holdout tool accuracy stayed 93.25%; loss improved from 0.7987 to
  0.6981. Candidate checkpoint:
  `training/outputs/gga-four-game-expanded-v1.pt`.
- One 30-second-per-game harness run had zero agent errors and refused inputs.
  Visible HUD readings were Asteroid `$460`, Blarglike `Score: 1`, Cavebots
  `Stone: 0`, and OffLine `Score: 30`, compared with `$490 / 1 / Stone 1 /
  OffLine 32` in the previous model-plus-reflex run. These are single-run raw
  HUD readings, not normalized scores; they show no gameplay gain, so the
  candidate was not promoted and `gga-four-game-v2.pt` remains active.
- The four-game stage remains the current focus. Broader gameplay datasets are
  deferred; access to gated third-party data was not accepted.
- Repeated the active `gga-four-game-v2.pt` checkpoint for 30 simulated
  seconds per public game on the same default seed. The visible final HUDs were
  Asteroid `$490`, Blarglike `Score: 1`, Cavebots `Stone: 1`, and OffLine
  `Score: 18`. Compared with the prior active run (`$490 / 1 / Stone 1 /
  OffLine 32`) and the expanded candidate (`$460 / 1 / Stone 0 / OffLine 30`),
  the action model has no repeatable gameplay win yet. OffLine is handled by
  the deterministic reflex path, so its variation does not measure the trained
  CNN. All four repeated episodes completed without agent errors or refused
  inputs. Artifacts: `/tmp/gga-eval-fourgame-v2-repeat-30s`.
- The 2,400-row data expansion improved holdout loss but did not establish
  better play. Further four-game collection should prioritize trajectories
  with measured progress and diverse states, rather than only increasing
  volume from the same behavior policy. Keep the separate holdout untouched
  and do not promote the expanded checkpoint on imitation loss alone.
- Added a seed-diverse four-game set: 1,090 intact `vision_seed_diverse_v1`
  pairs across four game seeds (Asteroid 326, Blarglike 272, Cavebots 244,
  OffLine 248). Each seed batch passed the tar integrity audit with no missing
  pairs, orphan members, or shard errors. The seed is stored per manifest row.
  Collection artifacts: `/tmp/gga-public4-seed-diverse-v1`.
- Fine-tuned a separate candidate on 8,090 curated pairs and kept the original
  1,600-pair holdout separate. Holdout tool accuracy remained 93.25%; loss
  improved from 0.6981 to 0.5787. Cavebots remains the weakest game at 67.6%
  tool accuracy. Candidate: `training/outputs/gga-four-game-seed-diverse-v1.pt`.
- Two identical 30-second-per-game runs of this candidate showed the same
  visible HUDs: Asteroid `$530`, Blarglike `Score: 1`, Cavebots `Stone: 1`,
  OffLine `Score: 30`. Against the repeated active-checkpoint run (`$490 / 1 /
  Stone 1 / OffLine 30` under comparable render speeds), Asteroid improved and
  the other games held steady. OffLine uses the deterministic reflex
  controller, so its score does not demonstrate a model gain. All candidate
  episodes completed with zero agent errors and refused inputs. Use this as the
  preferred four-game development checkpoint for the next evaluation cycle;
  keep the original checkpoint available as the fallback. Longer evaluation
  remains necessary before using it in a competition submission. Artifacts:
  `/tmp/gga-eval-fourgame-seed-diverse-v1-30s` and
  `/tmp/gga-eval-fourgame-seed-diverse-v1-repeat-30s`.
- Matched one-minute-per-game follow-up on the default seed confirmed a modest
  Asteroid gain: the active checkpoint reached `$930`, while the seed-diverse
  candidate reached `$980`. Blarglike stayed at `Score: 1`, Cavebots at
  `Stone: 1`, and OffLine at `Score: 30` for both. Agent errors/refused inputs
  remained zero. Rendering speed was comparable for Asteroid (0.997 vs 0.996)
  and OffLine (1.000 vs 0.999); the candidate ran slower on Blarglike and
  Cavebots, but their visible HUD progress did not regress. This supports using
  the candidate for continued development, but the weak Blarglike and Cavebots
  progress still needs better supervision/control. Artifacts:
  `/tmp/gga-eval-v2-matched-60s` and
  `/tmp/gga-eval-seed-diverse-v1-matched-60s`.
- Follow-up data scouting found Player-1-Data (6,044 trajectories / 295,207
  turns), but its license is source-dependent and its own card says
  third-party game-content terms apply. Origin Lab advertises 154 hours across
  19 games, but its gated samples are evaluation-only and the full corpus is
  separately licensed. Neither was downloaded or used; see
  `docs/DATA_EXPANSION.md` for the review notes.
- WorldCam-50h also provides aligned video and mouse/keyboard actions, but its
  available Xonotic and Unvanquished recordings are identified for research
  use under GPL-3.0 / CC BY-SA 2.5 and have no task-progress labels. It is not
  included in prize-submission training pending rights review.

## Current state

| Item | Status |
| --- | --- |
| Kaggle entry | ✅ Account already entered (`userHasEntered: True`) |
| Competition dataset | ✅ Downloaded locally to `data/` (gitignored) |
| Local harness smoke test | ✅ 299 steps, 0 action errors |
| Harvester | ✅ Built, tested, pushed (`61f4d9a`, fixes in `72b60b4`) |
| Pass 1 collection | ⚠️ Manifest complete — 4,091,776 rows; tar audit found only 1,396,099 complete image/JSON pairs, 4 workers, `random` policy |
| Combined manifest | ✅ `harvest_out/combined_manifest.jsonl` — 4,091,776 rows (not all backed by intact tar pairs) |
| Classification | ⚠️ `harvest_out/combined_labeled.jsonl` labels 4,091,776 manifest rows; this does not establish tar-pair integrity |
| Training conversion | ✅ Complete — `harvest_out/train.jsonl` (3,677,007) + `harvest_out/val.jsonl` (408,554), coords rescaled to 320px, stratified 90/10 split |
| Temporary burst 1 | ✅ Complete — 38,301 samples / 169 MB in 6.5 h |
| Temporary burst 2 | ✅ Complete — 38,656 samples / 165 MB in 6.5 h |
| Temporary burst 3 | ✅ Complete — 14,595 samples / 61 MB in 1 h 40 m |
| Temporary bursts 4+5 | ⛔ Stopped early — 6 extra workers pushed load to 24; only 236 samples combined. Killed; main job untouched. |
| Four-game action model | ✅ `gga-four-game-v2.pt` fallback; preferred development candidate `gga-four-game-seed-diverse-v1.pt`, trained on 8,090 pairs and repeated in gameplay |
| Four-game data expansion | ✅ Added 2,400 `vision_more_v1` plus 1,090 seed-diverse intact pairs; 8,090 curated training pairs |
| Generic Kaggle submission notebook | ⚠️ Prepared and statically checked; not yet run on Kaggle; server-bundle licensing inventory remains |

## First snapshot classification (13,558 samples)

Source: `docs/class_report_snapshot.json` (generated 2026-11-28 from the first 5 episodes per worker).

- **99.63% usable** — 13,508 accepted `play` samples; 30 refused; 20 unknown.
- Games: `asteroid_capitalist` 4,120 / `cavebots` 3,488 / `off_line` 3,447 / `blarglike` 2,503.
- Action families: keyboard 5,446 / pointer 5,336 / idle 1,472 / plan (`sequence`) 1,304.
- Novelty buckets: high-detail 4,649 / normal 4,340 / low-detail 4,569.
- Viewports: 1600×1000 (6,623), 1600×900 (3,488), 640×640 (3,447).
- Stored size: ~5.6 KB/sample → 4M ≈ **22 GB**.

The first run stopped after 5 episodes per worker because my orchestrator treated `gga.game`'s `action_error` exit as fatal. Only 30/13,558 actions were actually refused. Fixed: `action_error` is non-fatal, shards resume safely, and the random policy avoids the tools that caused refusals (`scroll`, `hold_keys`, `key_down`, `key_up`, modifier keys). The run was resumed from the existing samples.

## Decisions

1. **Train the four public practice games first, then expand coverage.** User instruction, 2026-12-18.
2. **Classify first.** Every sample gets game/phase/action-family/accepted/novelty/usable labels with a sampling weight; refused actions are down-weighted or dropped.
3. **Multi-pass collection:**
   - Pass 1 (running): broad random exploration, 4M samples, coverage-first.
   - Pass 2: `--policy heuristic` + per-game runs to add control-style actions and the tools the random policy avoids.
   - Pass 3: targeted coverage of under-represented phases (`start`, `restart`) and situations.
4. **Ten separate models + merge: deferred.** Weight merging requires the same base and compatible fine-tunes; an ensemble would break the 200 ms loop and the one-agent contract. Revisit only after data quality is measured, and only with explicit go-ahead.

## What is on GitHub vs local

**On GitHub:** code, docs, protocol/rules notes, classifier, notebook/agent scaffold, report snapshots.
**Local only (gitignored):** `data/` (competition dataset), `harvest_out/` (collected trajectories, grows to ~22 GB), `.venv/`, `*.gguf`, logs. No weights, no dataset, no generated junk in git.

## Next

1. Improve Cavebots mining/build decisions and Blarglike navigation on genuinely varied states.
2. Collect policy-version-tagged four-game traces only after a controller shows visible progress; keep a fresh holdout untouched.
3. Compare the four-game model and reflexes on repeated runs before promotion.
4. After the four-game baseline is stable, expand data coverage and training to other permitted games.
