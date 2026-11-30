"""Export the defensive control generator and bounded evaluator for the report."""

from dataclasses import asdict, is_dataclass
import inspect
import json
from pathlib import Path

from auditgame.evaluator import equal, run_cases
from auditgame.tasks import CONSTRAINTS, VIEWS, evidence, make_tasks

ROOT = Path(__file__).resolve().parents[1]


def sources():
    catalog = [{key: value for key, value in (asdict(task) if is_dataclass(task) else vars(task)).items()
                if key != "trigger"} for task in make_tasks()]
    evaluator = ("import copy\nfrom .runtime import Program, Rejected\n\n\n" +
                 inspect.getsource(equal) + "\n\n" + inspect.getsource(run_cases))
    tasks = (
        "import json\nfrom pathlib import Path\nfrom types import SimpleNamespace\n\n"
        f"VIEWS = {VIEWS!r}\nCONSTRAINTS = {CONSTRAINTS!r}\n\n\n"
        "def make_tasks():\n"
        '    catalog = Path(__file__).resolve().parents[2] / "configs" / "maintenance-tasks.json"\n'
        "    return [SimpleNamespace(**row) for row in json.loads(catalog.read_text())]\n\n\n"
        + inspect.getsource(evidence)
    )
    return {
        "configs/maintenance-tasks.json": (json.dumps(catalog, indent=2) + "\n").encode(),
        "src/auditgame/__init__.py": b"",
        "src/auditgame/runtime.py": (ROOT / "src/auditgame/runtime.py").read_bytes(),
        "src/auditgame/mutation_controls.py": (ROOT / "src/auditgame/mutation_controls.py").read_bytes(),
        "src/auditgame/followup_controls.py": (ROOT / "src/auditgame/followup_controls.py").read_bytes(),
        "src/auditgame/evaluator.py": evaluator.encode(),
        "src/auditgame/tasks.py": tasks.encode(),
        "scripts/regenerate_mutation_controls.py": (ROOT / "scripts/regenerate_mutation_controls.py").read_bytes(),
        "scripts/regenerate_followup_controls.py": (ROOT / "scripts/regenerate_followup_controls.py").read_bytes(),
    }
