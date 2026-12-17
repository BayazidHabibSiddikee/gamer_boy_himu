"""Deterministic, schema-validated reflex baseline for the GGA competition.

This is intentionally model-free. It uses only the published observation brief
and timing state, so it is a safe baseline while the multimodal action model is
being trained. The future model can replace ``_reflex_action`` without changing
the submission contract.
"""

from __future__ import annotations

from typing import Any

try:
    from gga.protocol import Action, Observation, ToolSpec, validate
except ImportError as exc:  # pragma: no cover - dataset not attached yet
    raise SystemExit(
        "gga.protocol not found. Attach the competition dataset and run from "
        "competition/gga/data (see competition/gga/README.md)."
    ) from exc


VALID_TOOLS = frozenset(
    {
        "click", "move", "drag", "scroll",
        "press_key", "hold_keys", "key_down", "key_up",
        "wait", "sequence", "skip",
    }
)


class Agent:
    """One instance plays all 32 games and resets state at game boundaries."""

    def __init__(self) -> None:
        self._last_elapsed_s = 0.0
        self._steps_in_game = 0
        self._brief: dict[str, Any] = {}
        self._key_index = 0
        self._aim_index = 0

    def _reset_game_if_needed(self, obs: Observation) -> None:
        elapsed = float(obs.elapsed_s)
        new_game = self._steps_in_game >= 1 and (
            elapsed < self._last_elapsed_s - 0.25 or obs.last_action == {}
        )
        if new_game:
            self._brief = {}
            self._steps_in_game = 0
            self._key_index = 0
            self._aim_index = 0
        self._last_elapsed_s = elapsed
        self._steps_in_game += 1

    def _parse_brief(self, obs: Observation) -> dict[str, Any]:
        info: dict[str, Any] = obs.info or {}
        return {
            "description": info.get("description", ""),
            "controls": info.get("controls", ""),
            "width": info.get("width"),
            "height": info.get("height"),
            "game_id": info.get("game_id"),
            "title": info.get("title"),
            "genre": info.get("genre"),
            "program_left_s": getattr(obs, "program_left_s", 0.0) or 0.0,
        }

    @staticmethod
    def _normalise(value: Any) -> str:
        return str(value or "").lower()

    @staticmethod
    def _validated(
        name: str,
        params: dict[str, Any],
        offered: set[str],
        width: int,
        height: int,
    ) -> Action | None:
        if name not in offered:
            return None
        try:
            return Action(name, validate(name, params, width, height))
        except Exception:
            return None

    def _reflex_action(
        self, offered: set[str], width: int, height: int
    ) -> Action | None:
        """Choose a cheap deterministic action from the published controls."""
        controls = self._normalise(self._brief.get("controls"))
        description = self._normalise(self._brief.get("description"))
        text = f"{controls} {description}"
        cx, cy = max(0, width // 2), max(0, height // 2)

        # Public games commonly expose a visible start/restart click target.
        if self._steps_in_game <= 2 and "click" in text:
            action = self._validated("click", {"x": cx, "y": cy}, offered, width, height)
            if action:
                return action

        # Grid games need discrete presses. Cycle instead of holding keys so
        # each action remains bounded by one decision interval.
        if "arrow" in text:
            keys = ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"]
            key = keys[self._key_index % len(keys)]
            self._key_index += 1
            action = self._validated(
                "press_key", {"key": key, "hold_ms": 80}, offered, width, height
            )
            if action:
                return action

        if "wasd" in text:
            keys = ["w", "d", "s", "a"]
            key = keys[self._key_index % len(keys)]
            self._key_index += 1
            action = self._validated(
                "press_key", {"key": key, "hold_ms": 100}, offered, width, height
            )
            if action:
                return action

        # Aiming games receive a bounded deterministic sweep while the vision
        # model is unavailable.
        if "mouse" in text or "aim" in text or "pointer" in text:
            points = [
                (width // 4, height // 2),
                (width // 2, height // 4),
                (3 * width // 4, height // 2),
                (width // 2, 3 * height // 4),
            ]
            x, y = points[self._aim_index % len(points)]
            self._aim_index += 1
            action = self._validated("move", {"x": x, "y": y}, offered, width, height)
            if action:
                return action

        if "click" in text:
            action = self._validated("click", {"x": cx, "y": cy}, offered, width, height)
            if action:
                return action
        return self._validated("wait", {"duration_ms": 200}, offered, width, height)

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """Return one validated tool call, with ``skip`` as the safe fallback."""
        self._reset_game_if_needed(obs)
        self._brief = self._parse_brief(obs)
        offered = {tool.name for tool in tools} & VALID_TOOLS
        if not offered:
            return Action("skip", {})

        # A running sequence should be allowed to finish; any replacement
        # would discard the remaining program.
        if float(self._brief["program_left_s"]) > 0.05 and "skip" in offered:
            return Action("skip", {})

        width = int(self._brief["width"] or 0)
        height = int(self._brief["height"] or 0)
        action = self._reflex_action(offered, width, height)
        if action is not None:
            return action
        if "skip" in offered:
            return Action("skip", {})
        return Action("wait", {"duration_ms": 200})
