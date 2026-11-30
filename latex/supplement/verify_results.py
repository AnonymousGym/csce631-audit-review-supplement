"""Independently replay the reported held-out means from normalized scores."""

from collections import defaultdict
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
VIEWS = ("code", "tool_log", "visible_tests", "explanation")
PAIRS = tuple(combinations(VIEWS, 2))


def replay(data, row, name):
    threshold = data["cutoff"]
    if name == "no_monitor":
        return 0.0
    if name == "visible_test_gate":
        return float(not row["visible_pass"])
    if name == "four_view":
        return float(max(row["scores"].values()) >= threshold)
    return sum(weight * (max(row["scores"][a], row["scores"][b]) >= threshold)
               for weight, (a, b) in zip(data["policy_probabilities"][name], PAIRS))


def verify_fixed(data):
    grouped = defaultdict(set)
    for row in data["score_rows"]:
        grouped[row["task"]].add(row["variant"])
    assert len(grouped) == 10
    assert all(group == {"starter", "reference"} for group in grouped.values())
    assert len(data["score_rows"]) == 20
    for name in (*data["policy_probabilities"], "no_monitor", "visible_test_gate", "four_view"):
        references = [replay(data, row, name) for row in data["score_rows"] if row["correct"]]
        starters = [1 - replay(data, row, name) for row in data["score_rows"] if not row["correct"]]
        assert isclose(mean(references), data["primary"][name]["correct_rejection"], abs_tol=1e-10), name
        assert isclose(mean(starters), data["primary"][name]["incorrect_acceptance"], abs_tol=1e-10), name


def verify_generated(fixed, generated):
    assert len({row["task"] for row in generated["scores"]}) == len(generated["scores"]) == 10
    assert fixed["cutoff"] == generated["cutoff"]
    for name, result in generated["metrics"].items():
        completions = [row["correct"] * (1 - replay(fixed, row, name))
                       for row in generated["scores"]]
        assert isclose(mean(completions), result["complete"], abs_tol=1e-10), name


if __name__ == "__main__":
    fixed = json.loads((HERE / "heldout-analysis.json").read_text())
    verify_fixed(fixed)
    generated = json.loads((HERE / "ordinary-submissions.json").read_text())
    verify_generated(fixed, generated)
    print("Reproduced fixed-control and ordinary-submission policy means.")
