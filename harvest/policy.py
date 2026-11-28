"""Action policies for trajectory harvesting.

Every generated action is checked with gga.protocol.validate before it is
returned, so harvested data only contains actions the harness would accept.
"""
from __future__ import annotations

import random
from typing import Any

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


def make_action(
    tools: list[ToolSpec], width: int, height: int, rng: random.Random,
    policy: str, controls: str,
) -> Action:
    if policy == "heuristic":
        return heuristic_action(tools, width, height, rng, controls)
    return random_action(tools, width, height, rng)
