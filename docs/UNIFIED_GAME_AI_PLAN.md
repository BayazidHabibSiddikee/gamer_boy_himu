# Unified Game AI Plan

This project has two related products, but they must not share one runtime:

1. **GGA competition agent** — an offline Kaggle submission that receives
   screenshots and structured controls, then emits validated mouse/keyboard
   actions.
2. **Mobile game companion** — an Android app that can observe a supported game,
   propose or execute actions when the user enables it, and generate commentary
   in parallel.

## Shared model contract

Both products should use the same conceptual pipeline:

```text
observe frame + controls + time + input state
        ↓
perceive screen facts (player, targets, HUD, hazards, phase)
        ↓
decide intent (move, aim, fire, loot, heal, wait, comment)
        ↓
compile intent into platform actions
        ↓
execute with a safety/latency budget
        ↓
emit commentary from the same event, asynchronously
```

The competition adapter translates the decision into GGA `Action` objects.
The Android adapter translates it into the device's permitted input mechanism.
The commentary path never blocks action execution.

## Competition track: win the leaderboard

The current 4.09M-sample dataset is useful for visual/action grounding, but it
was collected with random exploration. It is not a winning policy dataset by
itself. The build order is therefore:

1. Add a deterministic reflex baseline and run it against every public game.
2. Collect a second pass using control-aware and progress-aware policies.
3. Train a multimodal action model on curated transitions, with validation split
   by episode rather than adjacent frames.
4. Constrain output to the GGA tool schema and measure valid-action rate,
   decision latency, and public-game score separately.
5. Use a hybrid runtime: reflex actions continue while the vision model is
   thinking; the model emits short cached `sequence` programs for planning.

The competition model must optimize action quality and latency. Commentary is
out of scope for its scored runtime.

## Mobile track: play plus commentary

The Android app already has a local language model, game dialogue router, tone
guard, persistence, and TTS. The missing product layer is a real external-game
observation/action bridge. It should be built in this order:

1. Observation-only mode: screen capture, frame throttling, privacy indicator,
   and game-session lifecycle.
2. Commentary mode: detect coarse events and send them to the existing local
   `GameLLMRouter`; TTS is asynchronous and rate-limited.
3. Suggestion mode: display proposed actions without executing them.
4. Opt-in control mode: execute only validated actions through a platform-safe
   adapter, with an immediate stop control and a visible status indicator.

The mobile app should not silently automate a game or depend on a cloud model.
The competition model can be downloaded/updated separately from the companion
chat model because their training objectives and output contracts differ.

## Model roles

| Role | Input | Output | Runtime |
|---|---|---|---|
| Reflex controller | structured facts + recent frame features | immediate intent/action | every decision tick |
| Vision action model | frame(s) + controls + history | tool call or short plan | slower, cached |
| Commentary model | event + compact state + recent comments | short spoken line | asynchronous |

The existing LilTii chat models belong in the commentary role. They are not the
competition action model.

## Definition of done for the first milestone

- Competition agent returns valid non-`skip` actions on public games.
- Public-game evaluation records score, action validity, and p95 latency.
- Training pipeline can read the local tar shards without loading all 32 GB into
  memory.
- Android has a typed observation/action/commentary contract that adapters can
  implement without coupling to the competition harness.
- Commentary generation cannot delay or crash the action loop.
