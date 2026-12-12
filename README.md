# gamer_boy_himu 🎮

**Repository purpose: Kaggle Generalist Gaming Agent competition ONLY.**

This is NOT the CupCake companion app. It does not do commentary, emotions, ESP32, Android UI, chat, or snacks. It is a standalone, dedicated home for the Kaggle "Generalist Gaming Agent" competition agent — a bot that plays 32 unfamiliar browser games by reading screenshots and sending mouse/keyboard events.

The existing `CupCake_VM` repo and its models (Liltii v0.2 / v0.3, Gemma4-pruned) stay exactly where they are — we reference them, we don't move or modify them.

**Two separate projects:**
- **`CupCake_VM`** → Android + computer AI companion app with real commentary, emotions, ESP32, chat, snacks, mini-games.
- **`gamer_boy_himu`** → Kaggle competition agent that plays 32 unseen browser games via screen reading; commentary is NOT part of this competition.

## What we are building

An **external bot** that plays 32 unfamiliar browser games by reading screenshots and sending mouse/keyboard events through the harness. It never sees game code, memory, internal state, APIs or DOM — only pixels, a short text brief and its own action history. Games keep running in real time (20 fps, decision every 200 ms). One agent handles all games, including 28 hidden ones.

## Docs

| File | Contents |
| --- | --- |
| [`docs/GGA_COMPETITION_REPORT.md`](docs/GGA_COMPETITION_REPORT.md) | Full feasibility report, asset audit, architecture, risks, Gemma4 comparison |
| [`docs/PROTOCOL_NOTES.md`](docs/PROTOCOL_NOTES.md) | Observation/action/timing/submission contract, verified against `gga/protocol.py` v1.3 |
| [`docs/RULES_AND_LIMITS.md`](docs/RULES_AND_LIMITS.md) | Model-size ceilings, platform limits, all competition rules (technical + legal) |
| [`agent/agent.py`](agent/agent.py) | Safe `skip`-only scaffold — validates submission mechanics, scores ~0 |
| [`agent/submission_template.ipynb`](agent/submission_template.ipynb) | Kaggle notebook skeleton (attach weights → llama-server → write agent.py → serve) |

## Model policy

- Primary slow brain: `liltii-v0.3-q4_k_m.gguf` + `liltii-v0.3-mmproj.gguf` (~718 MB, Qwen3.5-0.8B multimodal).
- Challenger: `Lilti_gemma4_E2B_pruned_v0.1` (~3.5 GB, native tool-call template, non-OSI `gemma` license).
- Weights are **never committed**. Attach them to the Kaggle notebook at submission time.
- Audio capability in either model is unused — the harness exposes no audio channel.

## Data policy (important)

- The only game environment we can interact with directly is the **4 public sample games** shipped with the competition dataset.
- The **28 hidden games are unavailable** until evaluation; no labels, replays or state for them exist for us.
- Publicly available external data (gameplay videos, trajectories, pretrained models) is allowed by the rules, **but** hand-labeling or human prediction of validation/test data is forbidden.
- Realistic training target is **thousands to low millions of action trajectories**, not billions — constrained by disk, time (3 months), and the 9 h notebook runtime. Quality and diversity beat raw volume.

## Getting the harness locally

```bash
kaggle competitions download -c generalist-gaming-agent -p data --unzip
python3 -m venv --system-site-packages .venv
.venv/bin/pip install playwright==1.60.0
find data/kit/browsers -type f \( -name 'chrome' -o -name 'chrome-headless-shell' -o -name 'ffmpeg-linux' \) -exec chmod +x {} +
cd data && PLAYWRIGHT_BROWSERS_PATH=$PWD/kit/browsers GGA_HEADLESS=1 \
  ../.venv/bin/python -m gga.game --game off_line --agent ../agent/agent.py --minutes 1
```

## Status

- 2026-11-28: repo created; account already entered; harness smoke-tested (299 steps, 0 action errors).
- 2026-12-12: **Pass 1 complete** — 4,000,000 samples / ~10 GiB tar shards harvested from the 4 public sample games. Combined manifest: 4,091,776 samples.
- Classification complete — `harvest_out/combined_labeled.jsonl` + `docs/class_report_final.json`: 99.85% usable rate, balanced across all 4 games and action families.
- Training conversion complete — `harvest_out/train.jsonl` (3,677,007) + `harvest_out/val.jsonl` (408,554), coords rescaled to 320px, stratified 90/10 split per game.
- **No fine-tuning or model building** — data collection and classification come first (user decision).
- Full details: [`docs/COLLECTION_STATUS.md`](docs/COLLECTION_STATUS.md).

## House rules

- Commit and push every session.
- No model weights, no generated junk, no competition dataset in git (see `.gitignore`).
- Deterministic settings for scored comparisons.
- Do not modify `gga/` harness semantics when testing locally.
