"""Final Kaggle cell. The setup cells provide the offline server and harness."""
import os
import json
import subprocess
import sys
import time
from pathlib import Path

os.environ.pop("GGA_FAST_POLICY_PATH", None)
os.environ.update(GGA_PLANNER_URL=FLASH_URL, GGA_PLANNER_MODEL=SERVED_MODEL_NAME,
                  GGA_PLANNER_TIMEOUT_S="6", GGA_PLANNER_INTERVAL_S="0.4",
                  GGA_PLANNER_MAX_AGE_S="3")

deadline = NOTEBOOK_START_TIME + SERVE_AT_S
while time.time() < deadline and not _flash_healthy(timeout=2):
    if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
        print(f"SGLang exited with {FLASH_PROC.returncode}", flush=True)
        break
    time.sleep(2)
ready = _flash_healthy(timeout=2)
print(f"model_ready={ready} elapsed_s={time.time() - NOTEBOOK_START_TIME:.1f}", flush=True)


def public_play():
    # Only the unscored notebook commit has access to the sample games here.
    # Exercise exactly the agent staged for scoring, using the public runner.
    out = Path("/kaggle/working/play")
    env = dict(os.environ, GGA_HEADLESS="1", PYTHONPATH=str(harness) + os.pathsep +
               os.environ.get("PYTHONPATH", ""))
    env.pop("GGA_SEED", None)
    command = [sys.executable, "-m", "gga.runner", "--games", "public", "--agent",
               "/kaggle/working/agent.py", "--minutes", "0.75", "--salt", "temporal-a",
               "--out", str(out)]
    result = subprocess.run(command, cwd=harness, env=env, timeout=900)
    report = {}
    for file in sorted(out.glob("*/episode.json")):
        episode = json.loads(file.read_text())
        if episode.get("game") != file.parent.name:
            continue
        steps = file.with_name("steps.jsonl")
        rows = [json.loads(line) for line in steps.read_text().splitlines()] if steps.exists() else []
        decisions = [r for r in rows if r["ok"] and r["meta"].get("source") == "vlm"]
        latency = [r["meta"]["inference_ms"] for r in decisions]
        summary = {name: episode.get(name, 0) for name in
                   ("status", "steps", "agent_errors", "action_errors", "decision_timeouts", "dropped")}
        summary.update(vlm_accepted=len(decisions), vlm_active=sum(
            r["tool"] not in ("wait", "skip") for r in decisions),
            median_model_ms=float(np.median(latency)) if latency else None)
        report[file.parent.name] = summary
        print(file.parent.name, summary, flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    if result.returncode or len(report) != 4 or any(
        r["status"] != "ok" or not r["steps"] or r["agent_errors"] or r["action_errors"]
        or r["decision_timeouts"] for r in report.values()
    ):
        raise RuntimeError("Public gameplay failed. Inspect play/metrics.json and play/agent.log")
    if not any(r["vlm_active"] for r in report.values()):
        raise RuntimeError("No model-generated input reached the games. Inspect play/agent.log")


if not RERUN:
    if not ready:
        show_log_tail()
        raise RuntimeError("The model failed to start in the commit. Check serve.log")
    public_play()

from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
GGAInferenceServer().run()
