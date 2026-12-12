# Collection Status — 2026-11-29

## Current state

| Item | Status |
| --- | --- |
| Kaggle entry | ✅ Account already entered (`userHasEntered: True`) |
| Competition dataset | ✅ Downloaded locally to `data/` (gitignored) |
| Local harness smoke test | ✅ 299 steps, 0 action errors |
| Harvester | ✅ Built, tested, pushed (`61f4d9a`, fixes in `72b60b4`) |
| Pass 1 collection | ✅ Complete — 4,000,000 samples / ~10 GiB tar shards, 4 workers, `random` policy, 10-min episodes |
| Combined manifest | ✅ `harvest_out/combined_manifest.jsonl` — 4,091,776 samples |
| Classification | ✅ Complete — `harvest_out/combined_labeled.jsonl` + `docs/class_report_final.json` — 4,091,776 samples labeled, 99.85% usable |
| Training conversion | 🔄 Running in background — `harvest/convert_training.py` → `harvest_out/train.jsonl` + `harvest_out/val.jsonl` (rescaled coords, stratified split) |
| Temporary burst 1 | ✅ Complete — 38,301 samples / 169 MB in 6.5 h |
| Temporary burst 2 | ✅ Complete — 38,656 samples / 165 MB in 6.5 h |
| Temporary burst 3 | ✅ Complete — 14,595 samples / 61 MB in 1 h 40 m |
| Temporary bursts 4+5 | ⛔ Stopped early — 6 extra workers pushed load to 24; only 236 samples combined. Killed; main job untouched. |
| Fine-tuning / model building | ⛔ Explicitly **not** happening — data first, by user decision |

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

1. **No fine-tuning or new model until the dataset is good.** User instruction, 2026-11-29.
2. **Classify first.** Every sample gets game/phase/action-family/accepted/novelty/usable labels with a sampling weight; refused actions are down-weighted or dropped.
3. **Multi-pass collection:**
   - Pass 1 (running): broad random exploration, 4M samples, coverage-first.
   - Pass 2: `--policy heuristic` + per-game runs to add control-style actions and the tools the random policy avoids.
   - Pass 3: targeted coverage of under-represented phases (`start`, `restart`) and situations.
4. **Ten separate models + merge: deferred.** Weight merging requires the same base and compatible fine-tunes; an ensemble would break the 200 ms loop and the one-agent contract. Revisit only after data quality is measured, and only with explicit go-ahead.

## What is on GitHub vs local

**On GitHub:** code, docs, protocol/rules notes, classifier, notebook/agent scaffold, report snapshots.
**Local only (gitignored):** `data/` (competition dataset), `harvest_out/` (collected trajectories, grows to ~22 GB), `.venv/`, `*.gguf`, logs. No weights, no dataset, no generated junk in git.

## Next (only after Pass 1 completes)

1. Run `classify.py` on the full manifest; check usable rate and per-game balance.
2. Launch Pass 2 with the heuristic policy.
3. Only if explicitly requested: build manifest → training-format conversion and a training script. No model work is scheduled.
