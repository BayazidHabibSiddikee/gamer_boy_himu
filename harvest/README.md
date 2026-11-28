# Trajectory harvester

Collects `(frame, brief, input state) → validated tool call` pairs from the **4 public sample games** using the real `gga.game` harness. This is training data for an action model — not a competition agent.

## Why not the old YouTube scraper

`CupCake_VM/training/streamer_scraping/youtube_streamer_scraper.py` extracts **subtitles/text** and formats Banglish emotion-tagged *commentary*. It contains no gameplay frames and no mouse/keyboard events, so it cannot produce action trajectories. It is not used here. Public gameplay videos (if added later) would also lack input labels; only self-play through the harness yields `(image → action)` supervision.

## Files

| File | Role |
| --- | --- |
| `policy.py` | Random and control-text-guided action generation; every action is checked with `gga.protocol.validate` |
| `harvest_agent.py` | Agent loaded by `gga.game`; writes downscaled JPEG + JSON into WebDataset-style tar shards and a JSONL manifest |
| `run_harvest.py` | Parallel episode runner / orchestrator |

## Sample schema

Each tar shard contains pairs `<key>.jpg` + `<key>.json`. The manifest (`manifest.jsonl`) has one line per sample:

| Field | Meaning |
| --- | --- |
| `key`, `worker`, `shard` | Sample id and provenance |
| `game_id`, `title`, `genre` | Public game identity (`null` for hidden games, which we never see) |
| `image_bytes`, `img_size` | Stored JPEG size and max dimension (default 320 px, quality 45) |
| `elapsed_s`, `frame` | Episode time / frame index |
| `description`, `controls` | The text brief given to the agent |
| `width`, `height` | **Original** viewport — action coordinates are in this space; remember to rescale if the model predicts in the downscaled space |
| `held`, `program_left_s`, `last_action_ok` | Input state and previous reply outcome |
| `tool`, `params` | The validated action taken |
| `policy`, `diff`, `force_every` | Collection settings |

A pixel-diff gate (32×32 grayscale, threshold 3) drops near-static frames; every 5th step is kept regardless to preserve temporal coverage.

## Usage

Pilot (1 minute, 1 worker):

```bash
python3 harvest/run_harvest.py \
  --harness /path/to/competition/gga/data \
  --python  /path/to/.venv/bin/python \
  --out /tmp/gga_pilot --minutes 1 --workers 1 \
  --target-frames 500 --policy random
```

Full run (4M samples, 4 workers, 10-minute episodes):

```bash
python3 harvest/run_harvest.py \
  --harness /path/to/competition/gga/data \
  --python  /path/to/.venv/bin/python \
  --out harvest_out --minutes 10 --workers 4 \
  --target-frames 4000000 --policy random
```

Useful flags: `--games off_line,blarglike`, `--policy heuristic`, `--img-size`, `--quality`, `--diff`, `--force-every`, `--shard-size`, `--seed`, `--max-episodes` (debug cap), `--verbose`.

## Measured throughput (2026-11-28, 1 worker, 8-core/15 GB box)

- Baseline `skip` agent: ~80 s wall per 1 game-minute (browser load + real-time play).
- Harvesting agent: ~144 s wall per 1 game-minute, ~60–100 kept samples per episode.
- Stored size: ~5.6 KB/sample → **4M samples ≈ 22 GB**, 5M ≈ 28 GB.
- With 4 workers: expect roughly **1–2 samples/s**, i.e. **4M in ~1–2 weeks** of continuous running.

Quality note: random exploration gives broad coverage but mostly *unsuccessful* actions. After the first batch, filter/weight samples by game progress (`reading`, score deltas) or replace `random` with an improved heuristic/bc policy. Diversity across all 4 games matters more than raw count for the 28 hidden games.

## Rules compliance

- Only the 4 public games are used; no hidden-game data, no game-state access beyond what the harness gives.
- No hand-labeling of validation/test data — all labels are the agent's own executed tool calls.
- Public external data (e.g. gameplay videos) is allowed by the rules but is not needed for this action dataset.
