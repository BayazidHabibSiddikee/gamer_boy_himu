"""Schema-validated GGA agent with an optional local VLM planner.

Set ``GGA_PLANNER_URL=http://127.0.0.1:8001`` when a local
OpenAI-compatible multimodal server is available. Any timeout or malformed model answer falls
back to the deterministic visual reflex policy.
"""

from __future__ import annotations

import io
import math
from collections import deque
from typing import Any

try:
    from PIL import Image
except ImportError:  # pragma: no cover - harness images still allow text reflexes
    Image = None  # type: ignore[assignment]

try:
    from gga.protocol import Action, Observation, ToolSpec, validate
except ImportError as exc:  # pragma: no cover - dataset not attached yet
    raise SystemExit(
        "gga.protocol not found. Attach the competition dataset and run from "
        "competition/gga/data (see competition/gga/README.md)."
    ) from exc

from vlm_planner import AsyncLocalVLMPlanner
from fast_policy import FastPolicy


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
        self._image: bytes | None = None
        self._previous_image: bytes | None = None
        self._screen_change = 0.0
        self._key_index = 0
        self._aim_index = 0
        self._feedback: list[dict[str, Any]] = []
        self._game_epoch = 0
        self._commands = deque(maxlen=4)
        self._last_plan_s = -100.0
        self._grid_origin: tuple[float, float] | None = None
        self._grid_cell_size = 0.0
        self._grid_pending: dict[str, Any] | None = None
        self._grid_blocked: set[tuple[tuple[int, int], str]] = set()
        self._cavebots_mine_index = 0
        self._planner = AsyncLocalVLMPlanner()
        self._fast_policy = FastPolicy.from_env()

    def _reset_game_if_needed(self, obs: Observation) -> None:
        elapsed = float(obs.elapsed_s)
        new_game = self._steps_in_game >= 1 and (
            elapsed < self._last_elapsed_s - 0.25 or obs.last_action == {}
        )
        if new_game:
            self._game_epoch += 1
            self._commands.clear()
            self._last_plan_s = -100.0
            self._brief = {}
            self._steps_in_game = 0
            self._key_index = 0
            self._aim_index = 0
            self._previous_image = None
            self._screen_change = 0.0
            self._feedback = []
            self._grid_origin = None
            self._grid_cell_size = 0.0
            self._grid_pending = None
            self._grid_blocked.clear()
            self._cavebots_mine_index = 0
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

    @staticmethod
    def _offline_direction(image: bytes | None) -> str | None:
        """Follow the line, watching for the player changing color as health falls."""
        if not image or Image is None:
            return None
        import numpy as np
        with Image.open(io.BytesIO(image)) as source:
            rgb = np.asarray(source.convert("RGB").resize((320, 320)), dtype=np.int16)
        r, g, b = rgb.transpose(2, 0, 1)
        blue = (b > 155) & (b > r + 65) & (b > g + 35)
        # Large blue title lettering is visible only on the start/restart panel.
        if blue[40:85, 48:272].sum() > 900:
            return "Space"
        green = (g > 125) & (g > r + 15) & (g > b + 50)
        purple = (b > 115) & (b > r + 30) & (b > g + 30) & (g < 135)
        columns = (green | purple)[35:285, 32:288].sum(axis=0)
        if columns.max() < 40:
            return "skip"
        line_x = int(columns.argmax()) + 32
        # A player spans a 16px square. Pickups are 8px and the path is 2-3px.
        player = blue | purple | (rgb.max(axis=2) < 60)
        area = np.pad(player.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        mass = area[16:, 16:] - area[:-16, 16:] - area[16:, :-16] + area[:-16, :-16]
        region = mass[36:272, 32:273]
        if region.max() < 125:
            return "skip"
        y, x = np.unravel_index(region.argmax(), region.shape)
        x, y = int(x) + 40, int(y) + 44
        orange = (r > 195) & (g < 195) & (b < 90)
        ahead = orange[max(32, y - 62):y - 7]
        if ahead[:, x-9:x+10].sum() > 38:
            left = ahead[:, max(32, x-32):x].sum()
            right = ahead[:, x:min(288, x+32)].sum()
            if x < 60 or (x < 260 and right < left):
                return "ArrowRight"
            return "ArrowLeft"
        if abs(x - line_x) > 6:
            return "ArrowRight" if x < line_x else "ArrowLeft"
        return "ArrowDown" if y < 222 else "skip"

    def _grid_navigation_action(
        self, offered: set[str], width: int, height: int, elapsed_s: float
    ) -> Action | None:
        """Route toward visible stairs using only the rendered screenshot."""
        if self._image is None or Image is None:
            return None
        try:
            import numpy as np

            with Image.open(io.BytesIO(self._image)) as source:
                original_width, original_height = source.size
                if original_width <= 0 or original_height <= 0:
                    return None
                if "press 'r' to restart" in self._normalise(self._brief.get("controls")):
                    # Keep the thin banner text at native resolution.
                    box = (round(original_width * 0.0475), round(original_height * 0.672),
                           round(original_width * 0.3325), round(original_height * 0.704))
                    banner = np.asarray(source.crop(box).convert("RGB"))
                    if (banner.min(axis=2) > 200).any(axis=0).mean() > 0.46:
                        self._grid_origin = self._grid_pending = None
                        self._grid_blocked.clear()
                        return self._validated("press_key", {"key": "r", "hold_ms": 80},
                                               offered, width, height)
                small_width = 400
                small_height = max(1, round(original_height * small_width / original_width))
                frame = np.asarray(
                    source.convert("RGB").resize(
                        (small_width, small_height), Image.Resampling.NEAREST
                    ),
                    dtype=np.uint8,
                )

            red, green, blue = frame.transpose(2, 0, 1)
            player_mask = ((red > 200) & (green > 160) & (blue < 170)
                           & (red > green * 0.95))
            ys, xs = np.where(player_mask)
            remaining = set(zip(xs.tolist(), ys.tolist()))
            player_components: list[list[tuple[int, int]]] = []
            while remaining:
                seed = remaining.pop()
                stack = [seed]
                component = [seed]
                while stack:
                    px, py = stack.pop()
                    neighbors = [
                        (px + dx, py + dy)
                        for dy in range(-2, 3)
                        for dx in range(-2, 3)
                        if (dx or dy) and (px + dx, py + dy) in remaining
                    ]
                    for point in neighbors:
                        remaining.remove(point)
                        stack.append(point)
                        component.append(point)
                if len(component) >= 8:
                    player_components.append(component)

            candidates = []
            for component in player_components:
                pxs = [point[0] for point in component]
                pys = [point[1] for point in component]
                box_width = max(pxs) - min(pxs) + 1
                box_height = max(pys) - min(pys) + 1
                aspect = box_width / max(1, box_height)
                if (4 <= box_width <= 20 and 4 <= box_height <= 20
                        and 0.45 <= aspect <= 2.2):
                    candidates.append(component)
            if not candidates:
                if self._steps_in_game <= 2 and "press_key" in offered:
                    return self._validated(
                        "press_key", {"key": "ArrowUp", "hold_ms": 80},
                        offered, width, height,
                    )
                return self._validated("wait", {"duration_ms": 200},
                                       offered, width, height)

            player = max(candidates, key=len)
            player_x = sum(point[0] for point in player) / len(player)
            player_y = sum(point[1] for point in player) / len(player)
            cell_size = small_width * (45.0 / 1600.0)
            if self._grid_origin is None or abs(cell_size - self._grid_cell_size) > 0.5:
                self._grid_origin = (player_x, player_y)
                self._grid_cell_size = cell_size
                self._grid_pending = None
                self._grid_blocked.clear()
            origin_x, origin_y = self._grid_origin
            size = self._grid_cell_size

            def grid_index(value: float) -> int:
                return math.floor(value + 0.5)

            current = (
                grid_index((player_x - origin_x) / size),
                grid_index((player_y - origin_y) / size),
            )
            if self._grid_pending is not None:
                pending = self._grid_pending
                if current == pending["target"]:
                    self._grid_pending = None
                elif current == pending["start"]:
                    if elapsed_s - pending["elapsed_s"] < 0.5:
                        return self._validated("skip", {}, offered, width, height)
                    self._grid_blocked.add((current, pending["direction"]))
                    self._grid_pending = None
                else:
                    self._grid_pending = None

            floor_mask = ((red < 40) & (green < 60) & (blue < 90))
            stairs_mask = ((red > 145) & (green > 175) & (blue > 205)
                           & (blue > green * 1.08) & (green > red * 1.08))
            sample_radius = max(2, round(size * 0.4))
            grid: dict[tuple[int, int], bool] = {}
            stair_counts: dict[tuple[int, int], int] = {}
            max_x = math.ceil(small_width / size) + 2
            max_y = math.ceil(small_height / size) + 2
            for gy in range(-max_y, max_y + 1):
                cy = round(origin_y + gy * size)
                y0, y1 = cy - sample_radius, cy + sample_radius + 1
                if y0 < 0 or y1 > small_height:
                    continue
                for gx in range(-max_x, max_x + 1):
                    cx = round(origin_x + gx * size)
                    x0, x1 = cx - sample_radius, cx + sample_radius + 1
                    if x0 < 0 or x1 > small_width:
                        continue
                    region = np.s_[y0:y1, x0:x1]
                    grid[(gx, gy)] = bool(floor_mask[region].mean() > 0.58)
                    count = int(stairs_mask[region].sum())
                    if count:
                        stair_counts[(gx, gy)] = count

            min_stair_pixels = max(8, round(size * size * 0.08))
            goals = [(count, cell) for cell, count in stair_counts.items()
                     if count >= min_stair_pixels]
            if not goals:
                return self._validated("wait", {"duration_ms": 200},
                                       offered, width, height)
            _, goal = max(goals)
            grid[current] = True
            grid[goal] = True

            queue = deque([current])
            previous: dict[tuple[int, int], tuple[int, int] | None] = {current: None}
            direction_data = (
                ((0, -1), "ArrowUp"), ((1, 0), "ArrowRight"),
                ((0, 1), "ArrowDown"), ((-1, 0), "ArrowLeft"),
            )
            while queue:
                cell = queue.popleft()
                if cell == goal:
                    break
                for (dx, dy), key in direction_data:
                    neighbor = (cell[0] + dx, cell[1] + dy)
                    if (neighbor in previous or not grid.get(neighbor, False)
                            or ((cell, key) in self._grid_blocked)):
                        continue
                    previous[neighbor] = cell
                    queue.append(neighbor)
            if goal not in previous or goal == current:
                return self._validated("wait", {"duration_ms": 200},
                                       offered, width, height)

            cursor = goal
            while previous[cursor] != current:
                parent = previous[cursor]
                if parent is None:
                    return None
                cursor = parent
            dx, dy = cursor[0] - current[0], cursor[1] - current[1]
            key = next(key for (step_x, step_y), key in direction_data
                       if (step_x, step_y) == (dx, dy))
            action = self._validated(
                "press_key", {"key": key, "hold_ms": 80}, offered, width, height
            )
            if action is not None:
                self._grid_pending = {
                    "start": current,
                    "target": cursor,
                    "direction": key,
                    "elapsed_s": elapsed_s,
                }
            return action
        except Exception:
            return None

    @staticmethod
    def _asteroid_target(image: bytes | None) -> tuple[float, float] | None:
        """Return the centroid of visible red enemy pixels, normalized to 96px."""
        if image is None or Image is None:
            return None
        try:
            with Image.open(io.BytesIO(image)) as source:
                frame = source.convert("RGB").resize((160, 90))
            pixels = frame.load()
            points: list[tuple[int, int]] = []
            for y in range(9, 84):
                for x in range(160):
                    r, g, b = pixels[x, y]
                    if r > 145 and g < 90 and b < 100 and r > g * 1.65:
                        points.append((x, y))
            if len(points) < 8:
                return None
            # Ignore tiny red HUD fragments by taking the spatial median of the
            # target pixels; multiple nearby enemies still produce a useful aim.
            xs = sorted(p[0] for p in points)
            ys = sorted(p[1] for p in points)
            return xs[len(xs) // 2] / 160.0, ys[len(ys) // 2] / 90.0
        except Exception:
            return None

    def _cavebots_action(
        self, offered: set[str], width: int, height: int
    ) -> Action | None:
        """Mine visible terrain beside an open cave instead of scrolling."""
        if self._brief.get("game_id") != "cavebots":
            return None
        controls = self._normalise(self._brief.get("controls"))
        if "left-click a block next to open ground to dig" not in controls:
            return None
        if "click" not in offered:
            return None

        if self._steps_in_game < 5 or self._steps_in_game % 5 != 0:
            return self._validated("skip", {}, offered, width, height)

        # Sweep the blocks bordering the starting tunnel. Coordinates are
        # normalized to the viewport and spaced across both sides of the open
        # passage; the sequence is deliberately slow enough for each dig order
        # to resolve before the next click.
        index = self._cavebots_mine_index
        self._cavebots_mine_index += 1
        column = index % 6
        row = (index // 6) % 2
        x = round(width * (0.278 + column * 0.034))
        y = round(height * (0.465 if row == 0 else 0.587))
        return self._validated(
            "click", {"x": x, "y": y, "button": "left"},
            offered, width, height,
        )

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
            game_id = self._brief.get("game_id")
            start_y = (
                int(height * 0.625) if game_id == "asteroid_capitalist"
                else int(height * 0.37) if game_id == "cavebots"
                else cy
            )
            action = self._validated("click", {"x": cx, "y": start_y}, offered, width, height)
            if action:
                return action

        # Racing games explicitly require Space before arrow input is useful.
        # Do this before the generic arrow branch so the first frame actually
        # enters play instead of steering the menu.
        if self._steps_in_game <= 2 and "space" in text:
            action = self._validated(
                "press_key", {"key": "Space", "hold_ms": 80}, offered, width, height
            )
            if action:
                return action

        if ("stay on the green line" in text or self._brief.get("game_id") == "off_line"):
            key = self._offline_direction(self._image)
            if key == "skip":
                return self._validated("skip", {}, offered, width, height)
            if key is not None:
                action = self._validated(
                    "press_key", {"key": key, "hold_ms": 80}, offered, width, height
                )
                if action:
                    return action

        if self._brief.get("game_id") == "asteroid_capitalist":
            target = self._asteroid_target(self._image)
            if target is not None and "click" in offered:
                action = self._validated(
                    "click", {"x": int(target[0] * width), "y": int(target[1] * height)},
                    offered, width, height,
                )
                if action:
                    return action
            if "move" in offered:
                action = self._validated(
                    "move", {"x": width // 2, "y": height // 2}, offered, width, height
                )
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

    def _opening_action(self, offered: set[str], width: int, height: int) -> Action | None:
        """Start the practice games before learned policies see a play state."""
        if self._steps_in_game > 2:
            return None
        game_id = self._brief.get("game_id")
        if game_id == "asteroid_capitalist" and "click" in offered:
            return self._validated(
                "click", {"x": width // 2, "y": int(height * 0.625)},
                offered, width, height,
            )
        if game_id == "cavebots" and "click" in offered:
            return self._validated(
                "click", {"x": width // 2, "y": int(height * 0.37)},
                offered, width, height,
            )
        if game_id == "off_line" and "press_key" in offered:
            return self._validated(
                "press_key", {"key": "Space", "hold_ms": 100},
                offered, width, height,
            )
        return None

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """Return one validated tool call, with ``skip`` as the safe fallback."""
        self._reset_game_if_needed(obs)
        self._brief = self._parse_brief(obs)
        self._brief["game_epoch"] = self._game_epoch
        last = getattr(obs, "last_action", {}) or {}
        if last:
            self._feedback.append({
                "tool": last.get("tool"),
                "ok": last.get("ok"),
                "error": last.get("error"),
                "replaced": (last.get("replaced") or {}).get("tool"),
                "dropped": [item.get("code") for item in (last.get("dropped") or [])],
                "latency_s": last.get("wall_latency_s"),
            })
            self._feedback = self._feedback[-6:]
        self._brief["recent_feedback"] = self._feedback[-2:]
        self._brief["recent_model_commands_in_pixels"] = list(self._commands)
        self._brief["held"] = getattr(obs, "held", {})
        self._brief["elapsed_s"] = round(float(obs.elapsed_s), 2)
        self._image = obs.image
        if self._previous_image is not None and self._image is not None:
            self._screen_change = self._pixel_change(self._previous_image, self._image)
        self._brief["screen_change"] = round(self._screen_change, 4)
        self._previous_image = self._image
        width = int(self._brief["width"] or 0)
        height = int(self._brief["height"] or 0)
        offered = {tool.name for tool in tools} & VALID_TOOLS
        if not offered:
            return Action("skip", {})

        opening = self._opening_action(offered, width, height)
        if opening is not None:
            return opening

        # A running sequence should be allowed to finish; any replacement
        # would discard the remaining program.
        if float(self._brief["program_left_s"]) > 0.05 and "skip" in offered:
            return Action("skip", {})

        # A reliable visual reflex now outperforms the compact action model on
        # this explicit task type (line-following). Keep this semantic gate
        # based on the brief so the same controller can help an unfamiliar
        # game that describes the same objective.
        task_text = " ".join((
            self._normalise(self._brief.get("description")),
            self._normalise(self._brief.get("controls")),
        ))
        if "stay on the green line" in task_text:
            action = self._reflex_action(offered, width, height)
            if action is not None:
                return action

        grid_task = any(phrase in task_text for phrase in (
            "one grid step per press",
            "turn-based dungeon",
            "grid-based dungeon",
            "presses made while a step is still animating",
        ))
        if grid_task:
            action = self._grid_navigation_action(
                offered, width, height, float(self._brief.get("elapsed_s") or 0.0)
            )
            if action is not None:
                return action

        cavebots_action = self._cavebots_action(offered, width, height)
        if cavebots_action is not None:
            return cavebots_action

        if self._planner.enabled:
            planned = self._planner.tick(
                self._image, getattr(obs, "history", None), self._brief,
                tools, width, height,
            )
            if planned is not None:
                self._last_plan_s = float(obs.elapsed_s)
                self._commands.append({"tool": planned.tool, "params": planned.params})
                return planned
            # Avoid undoing a deliberate click or grid move with the fallback key cycle.
            if (float(obs.elapsed_s) - self._last_plan_s < 1.0 and "skip" in offered):
                return Action("skip", {}, {"source": "settling"})
        if self._fast_policy is not None:
            try:
                predicted = self._fast_policy.action(
                    self._image, offered, width, height, self._brief.get("game_id")
                )
            except Exception:
                predicted = None
            if predicted is not None:
                action = self._validated(
                    predicted["tool"], predicted["params"], offered, width, height
                )
                if action is not None:
                    return action
        action = self._reflex_action(offered, width, height)
        if action is not None:
            return action
        if "skip" in offered:
            return Action("skip", {})
        return Action("wait", {"duration_ms": 200})

    @staticmethod
    def _pixel_change(previous: bytes, current: bytes) -> float:
        """Cheap normalized screen-change signal for the coach and ledger."""
        if Image is None:
            return 0.0
        try:
            with Image.open(io.BytesIO(previous)) as old, Image.open(io.BytesIO(current)) as new:
                left = old.convert("L").resize((32, 32))
                right = new.convert("L").resize((32, 32))
                values = [abs(a - b) for a, b in zip(left.tobytes(), right.tobytes())]
            return sum(values) / max(1, len(values)) / 255.0
        except Exception:
            return 0.0
