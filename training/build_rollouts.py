"""Build the private CPU notebook in a separate staging directory."""
import json
from pathlib import Path
import sys

training = Path(__file__).resolve().parent
agent = training.parent / "agent"
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
nb = json.loads((agent / "kaggle-reactive/gga-reactive-qwen-v2.ipynb").read_text())
cells = nb["cells"]
setup = "".join(cells[2]["source"])
bootstrap = setup[:setup.index("def _find_dir")] + setup[setup.index("harness = next"):setup.index("print(f'rerun=")]
bootstrap += setup[setup.index("# ---- GGA kit:"):]
cells[0]["source"] = ["# GGA public gameplay collection\n", "Uses the offline browser setup adapted from GGA Agent 0.429+ by Ertuğrul Özer, credited to dfranzen and Tufa Labs. Collects only the four published games.\n"]
cells[2]["source"] = bootstrap.splitlines(True)
cells[5]["source"].append(f"(WORK / 'pack_temporal.py').write_text({(training / 'pack_temporal.py').read_text()!r})\n")
cells[7]["source"] = (training / "collect_public.py").read_text().splitlines(True)
nb["cells"] = [cells[i] for i in (0, 1, 2, 5, 7)]
nb["metadata"].pop("kaggle", None)
slug = "gga-public-rollouts-v2"
(dest / (slug + ".ipynb")).write_text(json.dumps(nb, indent=1))
(dest / "kernel-metadata.json").write_text(json.dumps({
    "id": "bayazidhs/" + slug, "code_file": slug + ".ipynb",
    "title": "GGA Public Rollouts V2", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_internet": False, "enable_gpu": False,
    "competition_sources": ["generalist-gaming-agent"]}, indent=2))
