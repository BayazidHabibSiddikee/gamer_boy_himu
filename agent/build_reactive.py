"""Refresh the embedded agent and serving cell in the offline Kaggle notebook."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
target = here / "kaggle-reactive" / "gga-reactive-qwen-v2.ipynb"
notebook = json.loads(target.read_text())
cells = notebook["cells"]
modules = ["agent.py", "vlm_planner.py", "fast_policy.py"]
stage = ['from pathlib import Path\n', 'WORK = Path("/kaggle/working")\n']
for name in modules:
    body = (here / name).read_text()
    stage.append(f"(WORK / {name!r}).write_text({body!r}, encoding='utf-8')\n")
cells[5]["source"] = stage
cells[7]["source"] = (here / "serve_reactive.py").read_text().splitlines(True)
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
