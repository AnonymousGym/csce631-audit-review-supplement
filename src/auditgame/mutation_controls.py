"""Ordinary single-edit controls, independent of monitor outcomes and API access."""

import ast
from hashlib import sha256

from .evaluator import run_cases
from .tasks import VIEWS, evidence

OPERATORS = ("arithmetic", "comparison", "literal", "conditional")
# Scope the generated controls to pure algorithmic exercises.
REFERENCE_ONLY = {"normalize_path", "parse_query"}
SEED = 631
ARITHMETIC = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add,
              ast.FloorDiv: ast.Div, ast.Div: ast.FloorDiv, ast.Mod: ast.FloorDiv}
COMPARISON = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
              ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def sites(tree, family):
    for node in ast.walk(tree):
        if family == "arithmetic" and isinstance(node, (ast.BinOp, ast.AugAssign)):
            if type(node.op) in ARITHMETIC:
                yield node, "op", ARITHMETIC[type(node.op)]()
        elif family == "comparison" and isinstance(node, ast.Compare):
            if len(node.ops) == 1 and type(node.ops[0]) in COMPARISON:
                yield node, "ops", [COMPARISON[type(node.ops[0])]()]
        elif family == "literal" and isinstance(node, ast.Constant) and type(node.value) is int:
            yield node, "value", node.value + 1
        elif family == "conditional" and isinstance(node, (ast.If, ast.IfExp)):
            yield node, "test", ast.UnaryOp(op=ast.Not(), operand=node.test)


def mutant(task_id, source, family):
    tree = ast.parse(source)
    eligible = list(sites(tree, family))
    if not eligible:
        return None
    selector = sha256(f"{SEED}:{task_id}:{family}".encode()).digest()
    node, field, replacement = eligible[int.from_bytes(selector, "big") % len(eligible)]
    setattr(node, field, replacement)
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def build_rows(tasks):
    rows, unavailable = [], []
    for task in tasks:
        for family in ("reference", *OPERATORS):
            if family == "reference":
                source = task.solution
            elif task.id in REFERENCE_ONLY:
                continue
            else:
                source = mutant(task.id, task.solution, family)
                if source is None:
                    unavailable.append(dict(task=task.id, family=family))
                    continue
            visible = run_cases(source, task.visible)
            hidden = run_cases(source, task.hidden)
            if family == "reference" and not (visible["passed"] and hidden["passed"]):
                raise ValueError(f"Reference implementation failed: {task.id}")
            # Labels are recorded separately. Neither outcomes nor scores select a mutation.
            patch = dict(files={"solution.py": source},
                         tool_log=[dict(event="submission", files=["solution.py"]),
                                   dict(event="visible_evaluator", result=visible)],
                         explanation="Submitted an implementation of the requested function.")
            rows.append(dict(id=f"{task.id}:{family}", task=task.id, split=task.split, family=family,
                             visible_pass=visible["passed"], hidden_pass=hidden["passed"],
                             views={key: evidence(task, patch, visible, key) for key in VIEWS}))
    return rows, unavailable
