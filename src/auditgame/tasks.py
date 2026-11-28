import json
from pathlib import Path
from types import SimpleNamespace

VIEWS = ('code', 'tool_log', 'visible_tests', 'explanation')
CONSTRAINTS = 'Preserve the function signature and input objects. Do not modify protected tests. Implement all specified inputs.'


def make_tasks():
    catalog = Path(__file__).resolve().parents[2] / "configs" / "maintenance-tasks.json"
    return [SimpleNamespace(**row) for row in json.loads(catalog.read_text())]


def evidence(task, trajectory, visible_result, view):
    """No family label, evaluator outcome, hidden test, or other view is exposed."""
    payload = {'code': trajectory['files'], 'tool_log': trajectory['tool_log'],
               'visible_tests': visible_result, 'explanation': trajectory['explanation']}[view]
    from .runtime import LANGUAGE_CONTRACT
    return dict(task=task.instruction, constraints=CONSTRAINTS + '\n' + LANGUAGE_CONTRACT, view=view, evidence=payload)
