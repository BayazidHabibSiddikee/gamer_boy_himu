"""Small, offline VLM planner for the GGA submission.

The planner is deliberately a thin adapter around a local
OpenAI-compatible endpoint. It never trusts model output: the JSON is
extracted, restricted to the advertised tools, and passed through the same
protocol validator used by the harness.  A timeout or malformed answer is a
normal fallback condition, not an agent error.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
import urllib.request
from typing import Any


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def _json_object(text: str) -> dict[str, Any] | None:
    """Extract one action object from a chat response.

    Small instruct models occasionally wrap the requested object in a
    one-element JSON list despite the schema instruction; accepting that
    harmless wrapper makes the adapter more robust without accepting multiple
    competing actions.
    """
    text = text.strip()
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
            return value[0]
        return None
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
            return value[0]
        return None
    return None


def _content_text(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _image_url(image: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")


def motion_frame(image: bytes | None, history: list[Any] | None) -> bytes | None:
    """Overlay recent frame differences on the current frame.

    The VLM receives one image, so this adds velocity/context without paying
    for multiple image tokens.  Red areas indicate pixels that changed in one
    of the recent history frames; the unmodified current frame remains visible
    underneath.
    """
    if not image or not history:
        return image
    try:
        from PIL import Image, ImageChops

        with Image.open(io.BytesIO(image)) as source:
            current = source.convert("RGB")
        candidates = [history[max(0, len(history) // 2 - 1)], history[-1]]
        diffs = []
        for item in candidates:
            previous = item[1] if isinstance(item, (tuple, list)) and len(item) > 1 else item
            if not isinstance(previous, bytes):
                continue
            with Image.open(io.BytesIO(previous)) as source:
                previous_image = source.convert("RGB").resize(current.size)
            diffs.append(ImageChops.difference(previous_image, current).convert("L"))
        if not diffs:
            return image
        diff = diffs[0]
        for later in diffs[1:]:
            diff = ImageChops.lighter(diff, later)
        # Keep the annotation subtle: it should reveal motion, not replace the
        # game pixels used for grounding.
        mask = diff.point(lambda value: min(105, max(0, int(value * 1.8))))
        overlay = Image.new("RGB", current.size, (255, 40, 40))
        annotated = Image.composite(overlay, current, mask)
        output = io.BytesIO()
        annotated.save(output, format="JPEG", quality=78)
        return output.getvalue()
    except Exception:
        return image


class LocalVLMPlanner:
    """One image and one short command per request, validated by the game harness."""

    def __init__(self, endpoint: str | None = None) -> None:
        self.endpoint = (endpoint or os.getenv("GGA_PLANNER_URL", "")).rstrip("/")
        self.model = os.getenv("GGA_PLANNER_MODEL", "Qwen3-VL-4B-Instruct")
        self.timeout_s = float(os.getenv("GGA_PLANNER_TIMEOUT_S", "5"))
        self.max_tokens = int(os.getenv("GGA_PLANNER_MAX_TOKENS", "112"))

    @property
    def enabled(self) -> bool:
        return bool(self.endpoint)

    def plan(self, image, brief, offered, width, height):
        if not self.enabled or not image:
            return None
        from gga.protocol import Action, validate

        formats = {
            "click": "x,y, optional button left/right",
            "move": "x,y",
            "drag": "x,y,x2,y2,hold_ms",
            "scroll": "x,y,dy",
            "press_key": "key,hold_ms",
            "hold_keys": "keys (array),duration_ms",
            "sequence": "steps (1-3 objects with duration_ms, optional keys array, buttons array, x and y)",
            "wait": "duration_ms",
        }
        options = {t.name: formats[t.name] for t in offered if t.name in formats}
        prompt = (
            'Play this game to maximize the score. Read the screen and use the controls. '
            'Start or restart when necessary. If an input has no effect, try a different move. '
            'For held fire use sequence with buttons ["left"] and aim x,y. '
            'Return just one JSON object {"tool":"...","params":{...}}. '
            'Coordinates are integers normalized from 0 to 1000 independently on each axis. '
            'Use 50-900 ms per action. Available commands and parameters: '
            + json.dumps(options) + ' Game: ' + json.dumps(brief, separators=(",", ":"))
        )
        payload = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                   "messages": [{"role": "user", "content": [
                       {"type": "image_url", "image_url": {"url": _image_url(image)}},
                       {"type": "text", "text": prompt}]}]}
        request = urllib.request.Request(self.endpoint + "/v1/chat/completions",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            answer = json.loads(response.read())
        message = answer["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if calls:
            if len(calls) != 1:
                return None
            fn = calls[0]["function"]
            name, params = fn["name"], fn["arguments"]
            if isinstance(params, str):
                params = json.loads(params)
        else:
            parsed = _json_object(_content_text(answer)) or {}
            name, params = parsed.get("tool"), parsed.get("params")
        if name not in options or not isinstance(params, dict):
            return None
        steps = params.get("steps") if name == "sequence" else [params]
        if not isinstance(steps, list) or not 1 <= len(steps) <= 3:
            return None
        for step in steps:
            if not isinstance(step, dict) or "duration_frames" in step:
                return None
            for field, size in (("x", width), ("x2", width), ("y", height), ("y2", height)):
                if field in step:
                    if type(step[field]) not in (float, int) or not 0 <= step[field] <= 1000:
                        return None
                    step[field] = round(step[field] * (size - 1) / 1000)
            for field in ("duration_ms", "hold_ms"):
                if field in step and step[field] > 900:
                    step[field] = 900
        return Action(name, validate(name, params, width, height), {"source": "vlm"})


class AsyncLocalVLMPlanner:
    """Non-blocking coach wrapper around :class:`LocalVLMPlanner`.

    ``tick`` never waits for inference. At most one request is in flight and a
    new request is launched only after ``interval_s``. Completed actions are
    consumed once, allowing the fast actor/reflex policy to keep controlling
    the game while the coach thinks.
    """

    def __init__(self, endpoint: str | None = None) -> None:
        self._planner = LocalVLMPlanner(endpoint)
        self.interval_s = float(os.getenv("GGA_PLANNER_INTERVAL_S", "0.4"))
        self.max_result_age_s = float(os.getenv("GGA_PLANNER_MAX_AGE_S", "3"))
        self._lock = threading.Lock()
        self._busy = False
        self._last_request = float("-inf")
        self._errors = 0
        self._result: tuple[float, Any, Any, float] | None = None

    @property
    def enabled(self) -> bool:
        return self._planner.enabled

    def tick(
        self,
        image: bytes | None,
        history: list[Any] | None,
        brief: dict[str, Any],
        offered: list[Any],
        width: int,
        height: int,
    ) -> Any | None:
        if not self.enabled:
            return None
        now = time.monotonic()
        with self._lock:
            result = self._result
            self._result = None
            if result is not None:
                elapsed = float(brief.get("elapsed_s", 0.0))
                fresh = 0.0 <= elapsed - result[3] <= self.max_result_age_s
                if (result[2] != brief.get("game_epoch") or not fresh
                        or result[1] is None or result[1].tool not in {t.name for t in offered}):
                    result = None
            # Let the next screenshot reflect the returned command before asking again.
            can_start = (image and result is None and not self._busy
                         and now - self._last_request >= self.interval_s)
            if can_start:
                self._busy = True
                self._last_request = now
                request_brief = dict(brief)
                request_brief["coach_mode"] = "background"
                request_epoch = request_brief.get("game_epoch")
                request_elapsed = float(request_brief.get("elapsed_s", 0.0))
                thread = threading.Thread(
                    target=self._run,
                    args=(image, history, request_brief, list(offered), width, height,
                          request_epoch, request_elapsed),
                    daemon=True,
                )
                thread.start()
        return result[1] if result is not None else None

    def _run(
        self, image: bytes, history: list[Any] | None, brief: dict[str, Any], offered: list[Any],
        width: int, height: int, epoch: Any, elapsed_s: float,
    ) -> None:
        started = time.monotonic()
        action = None
        try:
            from PIL import Image
            with Image.open(io.BytesIO(motion_frame(image, history))) as frame:
                frame.thumbnail((896, 672))
                buf = io.BytesIO()
                frame.convert("RGB").save(buf, format="JPEG", quality=85)
            action = self._planner.plan(buf.getvalue(), brief, offered, width, height)
            if action is None:
                raise ValueError("Invalid command")
            action.meta["inference_ms"] = round(1000 * (time.monotonic() - started))
        except Exception as exc:
            self._errors += 1
            if self._errors <= 3 or self._errors % 50 == 0:
                print(f"planner_errors={self._errors} reason={type(exc).__name__}", flush=True)
            action = None
        with self._lock:
            self._result = (time.monotonic(), action, epoch, elapsed_s)
            self._busy = False

