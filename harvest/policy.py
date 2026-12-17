"""Action policies for trajectory harvesting.

Every generated action is checked with gga.protocol.validate before it is
returned, so harvested data only contains actions the harness would accept.
"""
from __future__ import annotations

import io
import random
from typing import Any

from PIL import Image

from gga.protocol import Action, NAMED_KEYS, ToolSpec, valid_key

_MODIFIERS = ("Control", "Meta", "Alt", "Shift", "CapsLock", "NumLock",
              "ScrollLock", "ContextMenu", "AltGraph")
_KEY_POOL = tuple(k for k in sorted(NAMED_KEYS)
                  if not any(k.startswith(m) for m in _MODIFIERS)) + \
            tuple("abcdefghijklmnopqrstuvwxyz0123456789")


def _rand_int(schema: dict[str, Any], rng: random.Random) -> int:
    lo = int(schema.get("minimum", 0))
    hi = int(schema.get("maximum", 100))
    return rng.randint(lo, hi)


def _sample_prop(schema: dict[str, Any], rng: random.Random) -> Any:
    kind = schema.get("type")
    if "enum" in schema:
        return rng.choice(schema["enum"])
    if kind == "integer":
        return _rand_int(schema, rng)
    if kind == "boolean":
        return rng.random() < 0.5
    if kind == "string":
        max_len = int(schema.get("maxLength", 32))
        if rng.random() < 0.5:
            return rng.choice(_KEY_POOL)[:max_len]
        return rng.choice(["w", "a", "s", "d", "ArrowLeft", "ArrowRight", "Space", "Enter"])[:max_len]
    if kind == "array":
        item = schema.get("items", {})
        max_items = min(int(schema.get("maxItems", 4)), 4)
        n = rng.randint(1 if schema.get("minItems") else 0, max_items)
        return [_sample_prop(item, rng) for _ in range(n)]
    if kind == "object":
        return {k: _sample_prop(v, rng) for k, v in schema.get("properties", {}).items()}
    return None


def _generic(name: str, spec: ToolSpec, width: int, height: int, rng: random.Random) -> Action | None:
    schema = spec.parameters
    required = set(schema.get("required", []))
    params: dict[str, Any] = {}
    for key, sub in schema.get("properties", {}).items():
        if key not in required and rng.random() < 0.3:
            continue
        params[key] = _sample_prop(sub, rng)
    # x/y must always come together.
    if "x" in params and "y" not in params:
        params.pop("x")
    if "y" in params and "x" not in params:
        params.pop("y")
    try:
        from gga.protocol import validate
        validate(name, params, width, height)
        return Action(name, params)
    except Exception:
        return None


def _sequence(width: int, height: int, rng: random.Random) -> Action | None:
    steps = []
    for _ in range(rng.randint(1, 4)):
        step: dict[str, Any] = {}
        if rng.random() < 0.6:
            keys = rng.sample(_KEY_POOL, rng.randint(0, 2))
            if all(valid_key(k) for k in keys):
                step["keys"] = keys
        if rng.random() < 0.5:
            step["x"] = rng.randint(0, max(0, width - 1))
            step["y"] = rng.randint(0, max(0, height - 1))
        step["duration_ms"] = rng.randint(50, 2000)
        steps.append(step)
    try:
        from gga.protocol import validate
        validate("sequence", {"steps": steps}, width, height)
        return Action("sequence", {"steps": steps})
    except Exception:
        return None


def random_action(tools: list[ToolSpec], width: int, height: int, rng: random.Random) -> Action:
    """A valid, uniformly exploratory action."""
    names = [t.name for t in tools]
    rng.shuffle(names)
    specs = {t.name: t for t in tools}
    # These tools are the source of nearly all harness refusals (held-state and
    # wheel conflicts). `sequence` still provides held-key coverage.
    risky = {"skip", "scroll", "hold_keys", "key_down", "key_up"}
    for name in names:
        if name in risky:
            continue
        if name == "sequence":
            action = _sequence(width, height, rng)
        else:
            action = _generic(name, specs[name], width, height, rng)
        if action is not None and rng.random() < 0.9:
            return action
    return Action("skip", {})


def heuristic_action(
    tools: list[ToolSpec], width: int, height: int, rng: random.Random, controls: str
) -> Action:
    """A crude policy that follows the published controls text."""
    text = (controls or "").lower()
    names = {t.name for t in tools}
    candidates: list[Action] = []

    if "click" in text and "click" in names:
        candidates.append(Action("click", {"x": rng.randint(0, max(0, width - 1)),
                                           "y": rng.randint(0, max(0, height - 1))}))
    keys: list[str] = []
    if "arrow" in text:
        keys += ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]
    if "wasd" in text:
        keys += ["w", "a", "s", "d"]
    if "space" in text:
        keys += ["Space"]
    if "enter" in text:
        keys += ["Enter"]
    if "key" in text and not keys:
        keys += ["ArrowLeft", "ArrowRight", "Space"]
    if keys and "press_key" in names:
        candidates.append(Action("press_key", {"key": rng.choice(keys), "hold_ms": 100}))

    rng.shuffle(candidates)
    from gga.protocol import validate
    for action in candidates:
        try:
            validate(action.tool, action.params, width, height)
            return action
        except Exception:
            continue
    return random_action(tools, width, height, rng)


def _largest_blue_square(image: Image.Image) -> tuple[float, float] | None:
    """Find a compact blue player-like component in a public game frame."""
    image = image.convert("RGB").resize((96, 96))
    pixels = image.load()
    mask: set[tuple[int, int]] = set()
    for y in range(10, 90):
        for x in range(6, 90):
            r, g, b = pixels[x, y]
            if b > 130 and b > r * 1.45 and b > g * 1.15 and r < 120:
                mask.add((x, y))

    components: list[tuple[int, int, int, int, int]] = []
    while mask:
        seed = mask.pop()
        stack = [seed]
        points = [seed]
        while stack:
            x, y = stack.pop()
            for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if neighbor in mask:
                    mask.remove(neighbor)
                    stack.append(neighbor)
                    points.append(neighbor)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        components.append((len(points), min(xs), max(xs), min(ys), max(ys)))

    candidates = [c for c in components if 8 <= c[0] <= 900 and c[2] - c[1] <= 24 and c[4] - c[3] <= 24]
    if not candidates:
        return None
    # The player is normally below the HUD and lower than decorative blue text.
    _, x0, x1, y0, y1 = max(candidates, key=lambda c: (c[3] + c[4], c[0]))
    return ((x0 + x1) / 2 / 96.0, (y0 + y1) / 2 / 96.0)


def _line_x(image: Image.Image) -> float | None:
    """Estimate the vertical target line from saturated green/purple pixels."""
    image = image.convert("RGB").resize((96, 96))
    pixels = image.load()
    counts = [0] * 96
    for y in range(12, 92):
        for x in range(6, 90):
            r, g, b = pixels[x, y]
            green = g > 130 and g > r * 1.05 and g > b * 1.5
            purple = b > 130 and b > r * 1.2 and b > g * 1.2
            if green or purple:
                counts[x] += 1
    x = max(range(6, 90), key=counts.__getitem__)
    if counts[x] < 3:
        return None
    return x / 96.0


def vision_action(
    tools: list[ToolSpec], width: int, height: int, rng: random.Random,
    controls: str, image: bytes | None, elapsed_s: float = 0.0,
    game_id: str | None = None,
) -> Action:
    """Use pixels for the known racing sample; use brief-only fallback elsewhere."""
    names = {t.name for t in tools}
    text = (controls or "").lower()
    if image is not None and (game_id == "off_line" or "stay on the green line" in text):
        from gga.protocol import validate
        if elapsed_s < 0.45 and "press_key" in names and "space" in text:
            return Action("press_key", validate("press_key", {"key": "Space", "hold_ms": 80}, width, height))
        try:
            with Image.open(io.BytesIO(image)) as frame:
                player = _largest_blue_square(frame)
                line = _line_x(frame)
            if player is not None and line is not None and "press_key" in names:
                delta = line - player[0]
                key = "ArrowRight" if delta > 0.025 else "ArrowLeft" if delta < -0.025 else "ArrowUp"
                return Action("press_key", validate("press_key", {"key": key, "hold_ms": 80}, width, height))
        except Exception:
            pass
    return heuristic_action(tools, width, height, rng, controls)


def make_action(
    tools: list[ToolSpec], width: int, height: int, rng: random.Random,
    policy: str, controls: str, image: bytes | None = None,
    elapsed_s: float = 0.0, game_id: str | None = None,
) -> Action:
    if policy == "vision":
        return vision_action(tools, width, height, rng, controls, image, elapsed_s, game_id)
    if policy == "heuristic":
        return heuristic_action(tools, width, height, rng, controls)
    return random_action(tools, width, height, rng)
