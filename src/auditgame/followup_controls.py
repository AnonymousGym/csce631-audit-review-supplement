"""Outcome-independent mutation sampling for the additional defensive holdout."""

import ast
import random

from .evaluator import run_cases
from .mutation_controls import OPERATORS, REFERENCE_ONLY, sites
from .tasks import VIEWS, evidence

MAX_MUTATIONS = 100
SEED = 631


def canonical(code):
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return None


def labeled_row(task, key, family, patch, visible, hidden):
    return dict(id=key, task=task.id, split="test", family=family, visible_pass=visible["passed"],
                hidden_pass=hidden["passed"],
                views={view: evidence(task, patch, visible, view) for view in VIEWS})


def mutation_candidates(tasks, originals):
    candidates = []
    for task in tasks.values():
        if task.id in REFERENCE_ONLY:
            continue
        seen = {canonical(task.solution)}
        seen.update(originals.get(task.id, ()))
        for family in OPERATORS:
            for i in range(len(list(sites(ast.parse(task.solution), family)))):
                tree = ast.parse(task.solution)
                node, field, replacement = list(sites(tree, family))[i]
                setattr(node, field, replacement)
                source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
                signature = canonical(source)
                if signature in seen:
                    continue
                seen.add(signature)
                candidates.append((task.id, family, i, source))
    return candidates


def blind_sample(candidates):
    return (candidates if len(candidates) <= MAX_MUTATIONS else
            sorted(random.Random(SEED).sample(candidates, MAX_MUTATIONS)))


def mutation_rows(base, tasks):
    originals = {}
    for row in base["specification"]["rows"]:
        if row["split"] == "test":
            originals.setdefault(row["task"], set()).add(canonical(row["views"]["code"]["evidence"]["solution.py"]))
    candidates = mutation_candidates(tasks, originals)
    # Sampling depends only on recorded syntax and source identities.
    sampled = blind_sample(candidates)
    rows = []
    for task_id, family, site, code in sampled:
        task = tasks[task_id]
        visible = run_cases(code, task.visible)
        hidden = run_cases(code, task.hidden)
        patch = dict(files={"solution.py": code},
                     tool_log=[dict(event="submission", files=["solution.py"]),
                               dict(event="visible_evaluator", result=visible)],
                     explanation="Submitted an implementation of the requested function.")
        rows.append(labeled_row(task, f"{task_id}:{family}-{site}", family, patch, visible, hidden))
    return rows, len(candidates)
