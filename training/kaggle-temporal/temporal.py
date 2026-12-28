"""Train on Kaggle only. Fixed epoch count, then one evaluation on a separate run."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TemporalPolicy(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = []
        channels = 6
        for out in (16, 32, 48, 64):
            layers.extend([nn.Conv2d(channels, out, 3, 2, 1), nn.GroupNorm(4, out), nn.SiLU()])
            channels = out
        self.features = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * 4 * 6, 128),
                                      nn.SiLU(), nn.Dropout(0.2))
        self.action = nn.Linear(128, classes)
        self.point = nn.Linear(128, 2)
        self.duration = nn.Linear(128, 1)

    def forward(self, frames):
        now, before = frames.float().permute(0, 3, 1, 2).div(255).chunk(2, dim=1)
        h = self.features(torch.cat((now - 0.5, now - before), dim=1))
        return self.action(h), self.point(h).sigmoid(), self.duration(h).sigmoid().flatten()


def records(path):
    with np.load(path, allow_pickle=False) as d:
        labels = [json.loads(line) for line in d["actions"]]
        return (torch.from_numpy(d["frames"]), d["games"].tolist(), set(d["hashes"]),
                [(tool, key, button or ("left" if tool == "click" else ""))
                 for tool, key, x, y, ms, button in labels],
                torch.tensor([[r[2], r[3]] for r in labels], dtype=torch.float32),
                torch.tensor([r[4] for r in labels], dtype=torch.float32))


def metrics(games, actions, points, predictions, predicted_points):
    report = {}
    for game in sorted(set(games)) + ["all"]:
        ids = [i for i, g in enumerate(games) if game == "all" or g == game]
        active = [i for i in ids if actions[i][0] not in ("skip", "wait")]
        keys = [i for i in active if actions[i][1]]
        targets = [i for i in active if points[i, 0] >= 0]
        def rate(indices, fn):
            return round(sum(bool(fn(i)) for i in indices) / len(indices), 5) if indices else None
        def matched(i):
            return actions[i] == predictions[i] and (points[i, 0] < 0 or
                    torch.dist(points[i], predicted_points[i]) <= 0.08)
        report[game] = dict(samples=len(ids), active=len(active),
                            tool_accuracy=rate(ids, lambda i: actions[i][0] == predictions[i][0]),
                            active_match=rate(active, matched), key_match=rate(keys, matched),
                            target_match=rate(targets, matched))
    return report


def main():
    if not Path("/kaggle/working").is_dir() or not Path("/kaggle/input").is_dir():
        raise SystemExit("Run this training script on Kaggle only")
    torch.set_num_threads(2)
    torch.manual_seed(37)
    train_file, = Path("/kaggle/input").rglob("gga-temporal-traces-v1/train.npz")
    images, games, hashes, actions, points, ms = records(train_file)
    vocab = sorted(set(actions))
    targets = torch.tensor([vocab.index(a) for a in actions])
    print("training examples", Counter(games), "commands", Counter(actions), flush=True)
    model = TemporalPolicy(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    weights = targets.bincount().float().rsqrt()
    weights /= weights.mean()
    for epoch in range(1, 17):
        total = 0
        for ids in torch.randperm(len(images)).split(64):
            logits, xy, duration = model(images[ids])
            loss = F.cross_entropy(logits, targets[ids], weight=weights)
            pointer = points[ids, 0] >= 0
            if pointer.any():
                loss = loss + 3 * F.smooth_l1_loss(xy[pointer], points[ids][pointer], beta=0.05)
            timed = ms[ids] > 0
            if timed.any():
                loss = loss + F.mse_loss(duration[timed], (ms[ids][timed] / 1000).clamp(max=1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        print(f"epoch={epoch} training_loss={total / len(images):.5f}", flush=True)
    val, game_ids, held, truth, xy, _ = records(train_file.with_name("holdout.npz"))
    if hashes & held or len(val) != 949 or set(game_ids) != set(games):
        raise ValueError("Overlapping or incomplete holdout")
    model.eval()
    with torch.inference_mode():
        outputs = [model(batch) for batch in val.split(64)]
        guesses = [vocab[i] for i in torch.cat([r[0] for r in outputs]).argmax(1).tolist()]
        locations = torch.cat([r[1] for r in outputs])
    # Compare to a policy that knows the game and always uses its most frequent command.
    modes, active_modes, centers = {}, {}, {}
    for g in set(games):
        ids = [i for i, game in enumerate(games) if game == g]
        modes[g] = Counter(actions[i] for i in ids).most_common(1)[0][0]
        active_modes[g] = Counter(actions[i] for i in ids if actions[i][0] not in ("skip", "wait")).most_common(1)[0][0]
        aimed = [i for i in ids if points[i, 0] >= 0]
        centers[g] = points[aimed].median(0).values if aimed else torch.zeros(2)
    report = {
        "train": dict(Counter(games)),
        "game_mode": metrics(game_ids, truth, xy, [modes[g] for g in game_ids],
                             torch.stack([centers[g] for g in game_ids])),
        "active_mode": metrics(game_ids, truth, xy, [active_modes[g] for g in game_ids],
                               torch.stack([centers[g] for g in game_ids])),
        "temporal": metrics(game_ids, truth, xy, guesses, locations),
    }
    output = Path("/kaggle/working")
    torch.save({"model": model.state_dict(), "vocabulary": vocab, "size": (96, 64),
                "duration_scale_ms": 1000}, output / "temporal-v1.pt")
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
