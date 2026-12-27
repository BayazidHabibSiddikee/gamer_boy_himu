# Gameplay data expansion

## Decision

Keep the current four practice games as the first supervised target. Add a
small, diverse external action corpus as a separate pretraining source, then
fine-tune and select on GGA practice-game runs. Never blend external game IDs
into the four-game validation split, and never use random-policy GGA actions as
good-play labels.

The strongest candidate found so far is
[Shofo Gameplay Sample: 24 PC games, 5 minutes each](https://huggingface.co/datasets/Shofo/shofo-gameplay-24-games).
Its card describes two hours across 24 games, frame-aligned keyboard/mouse
inputs, per-session key bindings, and MIT terms that permit training. The files
are gated: the page asks a signed-in user to review and accept access
conditions. Its action logs are useful for generic visual/motor pretraining,
but they do not include GGA's goal brief or progress score, and raw mouse
movement can mean either cursor motion or camera turning. They must not be
treated as direct demonstrations for the four GGA games.

## Data we should not use for a prize submission without new permission

- [NitroGen dataset](https://huggingface.co/datasets/llla2486/NitroGen): the
  dataset card states CC BY-NC 4.0. The non-commercial restriction makes it a
  poor fit for a prize competition and the future app.
- [GameDojo](https://huggingface.co/datasets/THUSI-Lab/GameDojo): the project
  states a non-commercial scientific research license for its environments,
  training, and evaluation code. Confirm the separate trajectory-data terms
  before any use; do not assume the repository's public availability grants
  commercial rights.
- [GameHorizon-Data](https://huggingface.co/datasets/TencentARC/GameHorizon-Data):
  its card says Apache-2.0, while also stating that gameplay recordings are
  released for research use and game content remains publisher-owned. Treat
  the data-content restriction as controlling until clarified by its owners.
- [Datoric action-conditioned gameplay](https://huggingface.co/datasets/DatoricAI/action-conditioned-gameplay-10000h):
  the listing describes a commercial dataset delivered under a separate
  license, not a freely downloadable public corpus.
- [Player-1-Data](https://huggingface.co/datasets/yyyang/Player-1-Data):
  6,044 trajectories / 295,207 screenshot-action turns (26.3 GB), but the
  dataset declares `source-dependent` licensing and combines five upstream
  sources. Its card also says third-party game-content terms apply. Do not
  treat the aggregate as a single permissively licensed corpus; a usable
  source-specific subset needs its own rights review first.
- [Origin Lab Game Recordings v0.4.0](https://huggingface.co/datasets/originlab/game-recordings-v4):
  the card advertises 154 hours across 19 titles, but the roughly 5 TB corpus
  is separately licensed. The gated sample terms prohibit deploying or
  commercially using models trained on samples. Do not request or train on
  those sample files for this competition; a separate full-corpus agreement
  would need to authorize competition use and derived weights.
- [WorldCam-50h](https://github.com/cvlab-kaist/WorldCam):
  publicly downloadable gameplay video and relative mouse / held-key logs are
  available for Xonotic (GPL-3.0) and Unvanquished (CC BY-SA 2.5). The project
  describes the recordings as for research use. The logs lack task goals and
  progress labels, and their mouse deltas do not map directly to GGA's
  absolute pointer tools. Keep it out of prize-submission training until the
  research-use and derivative-weight terms are confirmed; at most, consider
  it later for separate action-effect research.

## Integration gates

1. Review the access terms and dataset license for the selected subset; retain
   its license, source, checksums, and attribution with the training artifact.
2. Inspect the actual schema and sample sessions before a full download. Verify
   frame/action timestamp alignment, key names, pointer convention, and actual
   usable hours.
3. Resample human input to the GGA 200 ms decision cadence. Normalize key
   states and mouse actions, but mark camera-relative mouse deltas separately
   from absolute cursor positions. Exclude transitions with ambiguous control
   semantics rather than inventing labels.
4. Use external clips only for broad visual/action representation learning or
   action-effect pretraining. Preserve a source/game split for diagnostics.
5. Fine-tune on the four GGA games using successful, policy-version-tagged
   episodes. Select checkpoints by repeatable GGA progress on fresh seeds, not
   by external action accuracy or screenshot-to-action accuracy alone.
6. Only after this four-game gate, add other permitted games/data and evaluate
   transfer on game families held out from training.

The current compact CNN has a fixed four-game tool/key vocabulary and no text
brief input. It cannot consume the external corpus as a drop-in supervised
dataset. Any importer/model change must preserve the GGA holdout and be
evaluated against the current checkpoint before promotion. The all-game VLM
submission remains the generalization candidate; the external corpus is not a
replacement for it.

## Research notes (checked 2026-12-18)

- Shofo dataset card: two hours, 24 sessions, 24 games, frame-aligned inputs,
  keybindings, gated access, and stated MIT training terms.
- NitroGen dataset card: CC BY-NC 4.0.
- GameDojo dataset card: non-commercial scientific-research license for its
  code and environments; verify data-specific terms separately.
- GameHorizon dataset card: Apache-2.0 metadata with gameplay recordings
  limited to research use.
- Datoric listing: request/review package and commercial license required.
- Player-1-Data card and `SOURCES.md`: 6,044 trajectories from GameHorizon
  Suite, D2E, Gaming500, Pixel2Play, and VPT; source-dependent license and
  third-party content terms.
- Origin Lab v0.4.0 card: 154 hours, 19 licensed games, ≈5 TB; gated sample
  terms limit use to internal evaluation, with full corpus licensing separate.
- WorldCam repository: video and held-key / relative-mouse logs for Xonotic
  (GPL-3.0) and Unvanquished (CC BY-SA 2.5), described as for research use;
  there are no GGA objective or progress labels.

## Follow-up source review (checked 2026-12-19)

- [X-EGO-CS](https://huggingface.co/datasets/wangyz1999/X-EGO-CS) now lists
  279.4 hours across 101 Counter-Strike 2 matches, with 64 Hz state/action
  logs and measured video alignment. Its stated MIT license covers the
  annotations, manifests, and pipeline code; the gameplay videos and demo
  files come from FACEIT-hosted matches and remain subject to FACEIT/Valve
  terms. The full video corpus is approximately 451 GB (the metadata/action
  subset is approximately 5 GB), mouse deltas are device counts without
  player sensitivity, and the records include pseudonymous Steam IDs. Do not
  train on the footage for the prize submission based only on the MIT label.
  Its shooter domain could be considered later only after the underlying
  footage rights and privacy requirements are cleared.
- [GamingDatasets' 25-hour pilot](https://huggingface.co/datasets/GamingDatasets/25hr-gameplay-with-actions)
  advertises 24.93 hours across 18 games with frame-aligned keyboard, mouse,
  and gamepad actions. The dataset card says GamingDatasets owns the
  recordings and commercial training/sublicensing require a written license;
  that license does not include rights to the games themselves. It is not
  adopted for competition training without both rights being cleared.
- Shofo remains the best-sized candidate for a later generic pretraining
  experiment: its card states MIT terms and 2 hours across 24 games, but a
  signed-in user must review and accept the access conditions before the
  files can be accessed. Do not download it or accept those conditions on the
  user's behalf. Its current importer is ready at
  `training/import_shofo.py`; run it only after the access gate is completed
  and the input terms have been reviewed.

## Next stage: external-game coverage (2026-12-18)

The four-game stage now has a seed-diverse candidate trained on 8,090 curated
examples and a separate 1,600-example holdout. Keep that holdout frozen. The
next data stage should first add a small, auditable multi-game source and
measure transfer before scaling up.

The best first acquisition remains [Shofo Gameplay Sample](https://huggingface.co/datasets/Shofo/shofo-gameplay-24-games):
24 five-minute sessions (two hours), frame-aligned controls, and an explicit
MIT grant that permits commercial training. Its data files are gated: a signed
in user must review and accept the access conditions. Do not attempt to bypass
that gate or accept terms on the user's behalf. After access is granted,
download only this small sample, verify its published checksums, audit a few
sessions, then run `training/import_shofo.py` to sample frames at the GGA 200 ms
cadence. The importer preserves raw controls, source timestamps, session
keybindings, and per-file SHA-256 values in the audit artifacts. Its output is
explicitly marked `external_shofo_image_pretrain`; controls are not mapped to
GGA tool labels. Use it for image representation pretraining; do not treat it
as a direct GGA policy demonstration.

After access is granted, convert the sessions with the project environment:

```bash
/home/bayazid/Documents/android/Auto_Battle_CupCake/competition/gga/.venv/bin/python \
  training/import_shofo.py \
  --source /path/to/accepted/shofo-sessions \
  --out /tmp/gga-shofo-24games
```

Then attach the generated tar shards as a pretraining input and pass them to
`training/pretrain_visual.py` with `--shards '/path/to/input/*.tar'`. The local
machine currently has no NVIDIA device, so the full corpus pretraining belongs
on the competition GPU runtime; do not run the full job on CPU.

An additional scale candidate is [Open Pixel2Play full dataset](https://huggingface.co/datasets/elefantai/p2p-full-data),
which advertises 8,300+ hours across 40+ games with frame-level actions and
instructions. Its Modified MIT license expressly leaves underlying game
content subject to publisher EULAs and puts rights review on the user. Treat
that as a separate rights review, not as automatically cleared for this prize
competition or the companion app. Do not download or train on its recordings
until the underlying-content terms are cleared.

Promotion gates for the expanded model:

1. Preserve the current four-game checkpoint and its 1,600-example holdout.
2. Record source version, license/access terms, checksums, and per-game counts.
3. Compare the four-game baseline against the same model after external
   representation pretraining and four-game fine-tuning.
4. Evaluate on fresh GGA seeds and report per-game gameplay progress; promote
   only on repeatable gains. External action accuracy alone is not a promotion
   metric.
