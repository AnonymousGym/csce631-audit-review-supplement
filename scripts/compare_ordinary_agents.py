"""Replay the same frozen audit rules on paired held-out coding attempts."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_mutation_review import policy_blocks, SEED, BOOTSTRAPS


def summarize(rows, block):
    completion = np.array([row["correct"] for row in rows]) * (1. - block)
    wrong = np.array([not row["correct"] for row in rows])
    return dict(completed=float(completion.mean()),
                wrong_accepted=float((wrong * (1. - block)).sum() / wrong.sum()) if wrong.any() else None), completion


def compare(claude, nemotron, mutation):
    rows = {
        "claude": sorted(claude["scores"], key=lambda r: r["task"]),
        "nemotron": sorted(nemotron["scores"], key=lambda r: r["task"]),
    }
    tasks = [row["task"] for row in rows["claude"]]
    if len(tasks) != 10 or len(set(tasks)) != 10 or tasks != [row["task"] for row in rows["nemotron"]]:
        raise ValueError("Expected ten shared held-out templates")
    probabilities = {
        name: mutation["fit"][name]["probability"] for name in ("minimax", "uniform")
        if mutation["fit"][name] is not None
    }
    policies = ("unmonitored", "visible_gate", "minimax", "uniform", "gate_minimax")
    draw = np.random.default_rng(SEED).integers(0, len(tasks), size=(BOOTSTRAPS, len(tasks)))
    results, scores = {}, {}
    for name, task_rows in rows.items():
        cached = policy_blocks(task_rows, mutation["cutoff"], probabilities)
        pairs = {policy: summarize(task_rows, cached[policy]) for policy in policies if policy in cached}
        results[name] = {key: value[0] for key, value in pairs.items()}
        scores[name] = {key: value[1] for key, value in pairs.items()}
    differences = {}
    for name in scores["claude"]:
        paired = scores["nemotron"][name] - scores["claude"][name]
        differences[name] = dict(
            paired_nemotron_minus_claude=float(paired.mean()),
            paired_95=np.quantile(paired[draw].mean(axis=1), [.025, .975]).tolist(),
        )
    return dict(tasks=tasks, cutoff=mutation["cutoff"], policies=probabilities, draws=BOOTSTRAPS,
                seed=SEED, results=results, differences=differences)


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("claude", "nemotron", "mutation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = compare(*(read(path) for path in (args.claude, args.nemotron, args.mutation)))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
