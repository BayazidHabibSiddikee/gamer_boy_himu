# Local VLM planner and Kaggle submission

The generic all-game submission candidate is
[`agent/gga_generalist_submission.ipynb`](../agent/gga_generalist_submission.ipynb).
It starts the offline Qwen3.8-Flash-Next SGLang server, stages the current
agent modules, warms the multimodal endpoint, and serves all games through the
official `GGAInferenceServer`. Required model/wheelhouse inputs and third-party
attribution are documented in the notebook. The local VLM path does not run
model-generated Python controllers.

This notebook has only been statically reviewed. It has not been run on
Kaggle, and the public 0.429 score belongs to its source notebook, not this
generic-agent candidate.

Third-party attribution and a copy of the Apache license are recorded in
[`agent/THIRD_PARTY_NOTICES.md`](../agent/THIRD_PARTY_NOTICES.md) and embedded
in the notebook. The model and drafter licenses remain separate from the
notebook code.

## Static review notes

- The reference notebook is `GGA Agent 0.429+` by Ertuğrul Özer, SHA-256
  `98ad710001edd27abb6e090bd9018c4d396350ed639f8ec9923ce270d771ad87`;
  its Kaggle page labels it Apache 2.0. The submission notebook names the
  source and upstream server-code credits.
- The [Intel W4A16 model card](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound/blob/main/README.md)
  says the quantized model follows the original Qwen Community License 1.0.
  Keep the model weights under that license and retain its notice; do not label
  the weights MIT. The [separate MTP drafter](https://www.kaggle.com/models/dfranzen/albucino-qwen3-8-flash-next-drafter)
  is also identified as subject to the Qwen Community License 1.0. The competition's winning
  code license has an exception for incompatible pretrained models, but the
  attached server bundle and every included dependency still need their own
  license inventory before a winning-source release.
- Only the offline model-server setup cells were adapted. Practice-game solver
  code and the coach's generated-Python controller were left out; the local
  agent validates actions against the GGA protocol.
- The copied setup installs from attached wheelhouse files and reads attached
  model files. Its HTTP health checks and inference use `127.0.0.1:8001`; the
  notebook contains no remote inference call. Dataset paths are passed as
  argument arrays for the copied archive extraction and browser setup.
- Setup copies browser/model runtime files into `/tmp`, installs the attached
  browser `.deb` packages, and writes the agent and logs under
  `/kaggle/working`. No model weights or corpus is uploaded by this notebook.

`agent/agent.py` remains runnable without a model server. For local
development, point it at any local OpenAI-compatible multimodal server:

```bash
export GGA_PLANNER_URL=http://127.0.0.1:8001
export GGA_PLANNER_MODEL=local
export GGA_PLANNER_TIMEOUT_S=1.25
```

The agent sends one JPEG plus the current game brief and tool schemas to
`/v1/chat/completions`. The model must return a JSON object with `tool` and
`params`; malformed JSON, unavailable tools, invalid coordinates, invalid key
names, and request timeouts all fall back to the visual reflex controller.

The notebook submission must attach both `agent/agent.py` and
`agent/vlm_planner.py` (or copy the planner module beside the submission
agent). The local server should be started before the final
`GGAInferenceServer().run()` cell. Keep temperature at zero for deterministic
comparison runs.

Run the observable local evaluation with:

```bash
python tools/evaluate_public.py \
  --data /path/to/competition/gga/data \
  --agent "$PWD/agent/agent.py" \
  --games asteroid_capitalist,blarglike,cavebots,off_line \
  --minutes 0.1 \
  --out /tmp/gga-public-eval
```

The participant harness has no public score reader, so the report may show
`score: null`. It still records protocol errors, agent exceptions, skipped or
dropped decisions, cadence, and render speed. Those metrics are the gate for
latency and reliability before a Kaggle submission.

## Optional fast checkpoint

The small CNN checkpoint can be loaded by the same agent with
`GGA_FAST_POLICY_PATH=/kaggle/input/<weights>/action-cnn.pt`. It is disabled by
default because behavior cloning random trajectories is not expected to win;
enable it only after comparing its public-game metrics against the reflex
baseline. The VLM planner has priority, then the fast checkpoint, then reflex.
