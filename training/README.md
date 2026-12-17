# GGA action-model training

`action_model.py` is the first trainable baseline for the competition track.
It is intentionally smaller than the eventual multimodal Qwen/Gemma model so
we can verify data loading, labels, losses, and metrics locally first.

## What it learns

The model has four heads:

- tool: one of the 11 GGA tools;
- pointer: normalized `x,y` for pointer actions;
- key: a small common-key vocabulary;
- duration: normalized hold/duration value.

The tar reader streams `<key>.jpg` + `<key>.json` pairs and uses
`torch.utils.data.get_worker_info()` to assign shards to distinct workers. It
does not read the 4 GB JSONL file or the full 32 GB local dataset into memory.

## Smoke run

```bash
python3 training/train_action_model.py \
  --train-shards harvest_out/w0_000023.tar \
  --max-samples 32 \
  --epochs 1 \
  --batch-size 8 \
  --device cpu \
  --save /tmp/gga-action-baseline.pt
```

## Full local run

Pass one or more shard files/directories. Use a CUDA device only after checking
that the model's tool accuracy and public-game score beat the reflex baseline;
random-policy behavior cloning is a grounding baseline, not evidence of a
winning policy.

```bash
python3 training/train_action_model.py \
  --train-shards harvest_out \
  --val-shards harvest_out \
  --epochs 1 \
  --batch-size 128 \
  --workers 4 \
  --device cuda \
  --save training/outputs/action-cnn.pt
```

The next training iteration should replace random-policy labels with
progress-aware trajectories and then adapt the same targets to a multimodal
LLM fine-tune.
