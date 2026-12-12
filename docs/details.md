# GGA Pass 1 — Full Project Details

**Repo:** `BayazidHabibSiddikee/gamer_boy_himu`
**Standalone directory:** `/home/bayazid/Documents/android/gamer_boy_himu/`
**Date completed:** 2026-12-12
**Competition:** Kaggle "Generalist Gaming Agent" (GARC) — https://www.kaggle.com/competitions/generalist-gaming-agent
**Status:** Data pipeline complete (harvest → classify → train/val conversion). No model training or fine-tuning was performed, per user instruction.

---

## 1. What we built

An external agent for Kaggle's Generalist Gaming Agent competition that plays 32 real-time browser games by reading screenshots and sending mouse/keyboard events. The agent never sees game code, memory, internal state, or APIs — only pixels, a short text brief, and its own action history. Games keep running at 20 fps (decision point every 200 ms) while the agent thinks.

## 2. What was checked first (no code written)

Before building anything, the competition was researched end-to-end:

- **Overview/Data/Rules/Code tabs** read and verified (started Nov 23, 2026; entry/merger deadline Feb 22, 2027; final submission Mar 1, 2027; $50k prizes).
- **Task:** one offline agent plays 32 browser games across 10 genres, 10 min each; 4 sample games public, 28 hidden until evaluation; raw screen frames in, mouse/keyboard actions out; game never pauses.
- **Observation contract:** `obs.image` (JPEG, pixels = action coordinates), `obs.info` dict (`description`, `controls`, `remaining_s`, `width`, `height`, `fps`, `grid_frames`), `obs.elapsed_s` (resets per game), `obs.last_action`, `obs.held`, `obs.program`, `obs.history` (up to 8 frames).
- **Action space:** 11 tools — `click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`, `key_up`, `wait`, `sequence` (≤200 steps), `skip`.
- **Timing:** 200 ms grid points, 90 s per-decision limit, 15 min startup, 9 h notebook runtime, RTX Pro 6000 96 GB GPU, internet disabled.
- **Submission:** notebook-only; `Agent.__init__` / `step(obs, tools) -> Action`; `GGAInferenceServer().run()`; scoring ~6 h per rerun; up to 2 final submissions, better private score wins.
- **Rules:** OSI license for submission code; no hand-labeling of test data; no private code sharing; no internet at inference; pretrained-model license exemptions documented.

**Models checked against the task:**
- `liltii-v0.2-q4_0` (Qwen2.5-0.5B, text-only) → ❌ wrong modality, wrong output contract
- `liltii-v0.3-q4_k_m` + `mmproj` (Qwen3.5-0.8B multimodal, ~718 MB) → ✅ primary candidate
- `Lilti_gemma4_E2B_pruned_v0.1` (~3.5 GB, native `<|tool_call>` template, non-OSI `gemma` license) → ⚠️ A/B challenger only; benchmark card (94.2% visual grounding) contradicted by own `benchmark_results.json` (50.0%)
- **Conclusion:** v0.3 primary brain; Gemma4-pruned documented as alternative; neither fine-tuned yet

## 3. Data pipeline built (all in this repo)

### Phase 1 — Trajectory harvesting (`harvest/`)

**Goal:** collect `(frame + brief + held state) → validated tool call` pairs from the 4 public sample games. This is the only legal training data — the 28 hidden games are unavailable, and hand-labeling test data is forbidden.

**Harvester design:**
- `harvest_agent.py` — loads into `gga.game` as the agent; every decision writes a downscaled JPEG (320 px, quality 45) + JSON metadata into WebDataset-style tar shards (`<key>.jpg` + `<key>.json`)
- `policy.py` — random and controls-guided action generation; every action checked with `gga.protocol.validate` before emission
- `run_harvest.py` — parallel episode runner across all 4 games, round-robin; resume-safe shards (continues from existing manifest line count)
- Pixel-diff gate (32×32 grayscale, threshold 3) drops near-static frames; every 5th step kept regardless for temporal coverage

**Local validation (before scale):**
- Smoke test: 1 minute, `off_line`, `skip` agent → 299 steps, 1,196 frames, 0 action errors
- Pilot harvest: 500 frames → verified valid schema, no crashes

**Production run:**
- 4 workers, 10-minute episodes, targeting 4M samples
- Server restarts killed the job 6 times total; resume-safe design meant zero data loss — always restarted from existing manifest line count
- Two 6.5-hour bursts (2+3 workers each) and one 1h40m burst (4 workers) added extra samples; a 10-worker burst was stopped early (load hit 24/8 cores, 11 GB RAM, only 236 samples combined — counterproductive)

**Result:** exactly 4,000,000 samples harvested, all `status=ok`, ~10 GiB tar shards

### Phase 2 — Classification (`harvest/classify.py`)

**Goal:** label every sample with metadata so training data can be filtered/weighted.

Labels per sample:
- `game_id`, `title`, `genre`, `viewport` — provenance; original viewport vs stored 320px image
- `phase` — `start` (<3 s), `restart` (elapsed dropped), `play`
- `action_family` — pointer / keyboard / plan (`sequence`) / idle
- `accepted` — whether the harness actually played the action (from next observation's `last_action_ok`)
- `novelty` — compressed-size tertile within each game (scene-complexity proxy)
- `usable` / `sample_weight` — accepted `play` = 1.0; refused = 0.4; unknown = 0.2

**Streaming rewrite:** first version loaded 4M JSON rows into memory → OOM-killed (exit 137). Rewritten as a two-pass streaming pipeline: pass 1 collects per-game image-size percentile cuts; pass 2 labels and writes row-by-row. Never holds more than one row in memory.

**Final report (`docs/class_report_final.json`):**
- Total: 4,091,776 samples
- Usable: 4,085,561 (**99.85%**); refused: 30; unknown: 6,185
- By game: asteroid_capitalist 1,294,647 / cavebots 1,049,610 / off_line 985,503 / blarglike 762,016
- By action family: pointer 2,039,589 / plan 713,684 / idle 674,975 / keyboard 663,528
- By viewport: 1600×1000 / 1600×900 / 640×640

### Phase 3 — Training-format conversion (`harvest/convert_training.py`)

**Goal:** produce model-ready train/val splits from classified data.

Per-sample output record:
```json
{
  "image_key": "...",
  "image_file": "<key>.jpg",
  "shard": ".../wX_XXXXXX.tar",
  "text_input": "game: ...\\nbrief: ...\\ncontrols: ...\\nviewport: ...\\nelapsed_s: ...\\nframe: ...\\nheld_keys: ...\\nheld_buttons: ...\\npointer: ...\\nprogram_left_s: ...\\naction:",
  "action": {"tool": "...", "params": {...}},
  "img_size": 320,
  "metadata": {
    "game_id": ..., "title": ..., "genre": ...,
    "phase": ..., "sample_weight": ..., "accepted": ...,
    "novelty": ..., "viewport": [w, h],
    "elapsed_s": ..., "frame": ..., "policy": ...
  }
}
```

Key transformations:
- Filters to `usable=True` only
- Rescales `x`/`y`/`x2`/`y2` from original viewport to stored 320px image space
- `text_input` is a natural-language prompt (game name, brief, controls, viewport, time, frame, held keys/buttons/pointer, program state, then `action:`)
- Stratified 90/10 train/val split by game

**Final output (`harvest_out/training/`):**
- `train.jsonl` — 3,677,007 samples (4.1 GB)
- `val.jsonl` — 408,554 samples (457 MB)
- `summary.json` — counts: total_input 4,091,776; kept_usable 4,085,561; train 3,677,007; val 408,554; img_size 320
- By game in train: asteroid_capitalist 1,293,089 / blarglike 760,466 / cavebots 1,048,056 / off_line 983,950

### Phase 4 — Documentation

| File | Contents |
|---|---|
| `README.md` | Mission charter, rules of engagement, phase checklist, model/data policy, verified local setup commands |
| `docs/GGA_COMPETITION_REPORT.md` | Full feasibility report: competition facts, asset audit, gap analysis, hybrid architecture, 6-phase work breakdown, risks, Gemma4 comparison |
| `docs/RULES_AND_LIMITS.md` | Model-size ceilings, platform limits, all competition rules (technical + legal, all 18 sections), red lines |
| `docs/PROTOCOL_NOTES.md` | Observation/action/timing/scoring/submission contract, verified against `gga/protocol.py` v1.3 |
| `docs/COLLECTION_STATUS.md` | Phase-by-phase status, decisions, risks, what's on GitHub vs local |
| `docs/class_report_snapshot.json` | First-pass classification (13,558 samples) |
| `docs/class_report_final.json` | Final full-dataset classification (4,091,776 samples) |
| `docs/details.md` | This file |

## 4. Repository contents

```
gamer_boy_himu/
├── README.md                      # Mission charter + status
├── .gitignore                     # Ignores data/, .venv/, *.gguf, harvest_burst*/
├── agent/                         # Competition agent scaffold
│   ├── agent.py                   # Safe skip-only scaffold (GGA-01, scores ~0)
│   └── submission_template.ipynb  # Kaggle notebook skeleton
├── harvest/                       # Data pipeline
│   ├── README.md                  # Harvester + classifier usage
│   ├── agent.py                   # Harvesting agent (loads into gga.game)
│   ├── policy.py                  # Random + heuristic action policies (validated)
│   ├── run_harvest.py             # Parallel episode runner
│   ├── classify.py                # Streaming classifier (streaming two-pass, no OOM)
│   ├── convert_training.py        # Training-format converter (rescaled coords, stratified split)
│   └── merge_manifests.py         # Multi-run manifest merger with namespaced IDs
├── docs/
│   ├── GGA_COMPETITION_REPORT.md  # Full feasibility report
│   ├── RULES_AND_LIMITS.md        # Model size ceilings + all competition rules
│   ├── PROTOCOL_NOTES.md          # Observation/action/timing/submission facts
│   ├── COLLECTION_STATUS.md       # Phase status + decisions
│   ├── class_report_snapshot.json # First-pass classification (13,558 samples)
│   ├── class_report_final.json    # Final classification (4,091,776 samples)
│   └── details.md                 # This file
├── harvest_out/                   # LOCAL ONLY (gitignored) — data, not committed
│   ├── combined_manifest.jsonl    # 4,091,776 raw samples
│   ├── combined_labeled.jsonl     # 4,091,776 labeled samples
│   ├── combined_labeled.jsonl     # 4,091,776 labeled samples
│   ├── training/
│   │   ├── train.jsonl            # 3,677,007 train samples (4.1 GB)
│   │   ├── val.jsonl              # 408,554 val samples (457 MB)
│   │   └── summary.json           # Conversion summary
│   ├── *.tar                      # WebDataset tar shards (~10 GiB)
│   └── manifest_w*.jsonl          # Per-worker intermediate manifests
├── harvest_burst*/                # LOCAL ONLY (gitignored) — burst run outputs
├── harvest.log / harvest_*.log    # LOCAL ONLY (gitignored) — run logs
└── .venv/                         # LOCAL ONLY (gitignored) — isolated Python env
```

## 5. Key decisions

| Decision | Rationale |
|---|---|
| Data first, no model | User instruction; 4M samples collected before any training |
| v0.3 primary slow brain | Correct modality (multimodal), right speed (~48 tok/s), small enough (~718 MB) |
| Gemma4-pruned as challenger only | Native tool-call template, but 3.5 GB, slower, non-OSI license, benchmark card unreliable |
| No emotion tags / `[mode:]` | Competition output contract is tool calls, not emotion-tagged chat |
| `skip` as safe fallback | Harness plays `skip` on any unusable reply; never drops decisions |
| `sequence` for multi-step plans | Runs while model thinks; matches competition's stated goal (fast action + deeper planning) |
| Stratified train/val by game | Prevents game-specific overfitting; all 4 games represented in both splits |
| Deterministic seeds (42) | Run-to-run drift is 0.001–0.01; fixed seeds for comparable measurements |

## 6. What was NOT done (by user decision)

- ❌ No fine-tuning or model training
- ❌ No model merging (ten-model ensemble deferred — same-base requirement, 200 ms loop)
- ❌ No Pass 2 heuristic collection (available if needed)
- ❌ No Kaggle submission yet (entry accepted, but no agent submitted)
- ❌ No model weights committed to git (attach to Kaggle notebook at submission time)

## 7. Files NOT in GitHub (local only, gitignored)

- `harvest_out/` — dataset and tar shards (~10 GiB)
- `harvest_burst*/` — burst run outputs
- `*.gguf` — model weights (stay in `CupCake_VM`)
- `.venv/` — isolated Python environment
- `*.log` — run logs

These are too large for GitHub and/or contain user data. Only code, docs, and reports are on GitHub.

## 8. Next steps (when user gives go-ahead)

1. **Review training data** — inspect `train.jsonl`/`val.jsonl` samples
2. **Pass 2 (optional)** — heuristic policy collection for control-style actions and tools the random policy avoided (`scroll`, `hold_keys`, `key_down`/`key_up`)
3. **Training pipeline** — LoRA on Qwen3.5-0.8B + mmproj, or Gemma4-pruned A/B test
4. **Kaggle submission** — attach GGUF weights to notebook, write `agent.py`, start `GGAInferenceServer`, submit before Feb 22/Mar 1, 2027 deadlines

---

**Generated:** 2026-12-12
**All code committed and pushed** to `https://github.com/BayazidHabibSiddikee/gamer_boy_himu` (commit `2d11a0c` + subsequent)
