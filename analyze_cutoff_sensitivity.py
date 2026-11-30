"""Post-hoc cutoff sensitivity for the systematic mutation review.

Exploratory analysis added after the primary results were frozen. For every
cutoff on the calibration grid it refits the constrained minimax policy and
the best feasible fixed pair on the training templates (the training
reference-rejection cap is still enforced inside the linear program), then
replays them on the unchanged held-out templates. It also reports which
validation reference and view determined the primary cutoff.

Runs offline from the normalized score rows:

    python scripts/analyze_cutoff_sensitivity.py \
        --normalized data/mutation_review_v1/normalized.json \
        --output data/mutation_review_v1/cutoff-sensitivity.json

The script imports the frozen analysis functions unchanged; it can also be
run from an extracted evidence archive with --normalized mutation-normalized.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_mutation_review import (  # noqa: E402
    CAP, GRID, PAIRS, VIEWS, best_fixed, evaluate_test, matrix, optimize, pair_blocks,
)


def binding_reference(validation, cutoff):
    """Largest validation-reference score below the chosen cutoff, by view."""
    below = [(r["scores"][v], r["task"], v) for r in validation for v in VIEWS
             if r["scores"][v] < cutoff]
    score, task, view = max(below)
    return dict(task=task, view=view, score=score)


def calibrate_without(validation, excluded_view):
    keep = [k for k, (a, b) in enumerate(PAIRS) if VIEWS[excluded_view] not in (VIEWS[a], VIEWS[b])]
    for cutoff in GRID:
        if pair_blocks(validation, cutoff)[:, keep].mean(axis=0).max() <= CAP + 1e-12:
            return cutoff
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.normalized.read_text())
    families = data["families"]
    split = {s: [r for r in data["rows"] if r["split"] == s] for s in ("train", "validation", "test")}
    validation = [r for r in split["validation"] if r["family"] == "reference"]

    sweep = []
    for cutoff in GRID:
        loss, rejection = matrix(split["train"], families, cutoff)
        minimax = optimize(loss, rejection, CAP)
        fixed = best_fixed(loss, rejection, CAP)
        entry = dict(cutoff=cutoff,
                     validation_max_pair_reject=float(pair_blocks(validation, cutoff).mean(axis=0).max()),
                     train_feasible=minimax is not None)
        if minimax is None:
            sweep.append(entry)
            continue
        policies = {"minimax": minimax["probability"], "fixed": fixed["probability"],
                    "uniform": [1 / len(PAIRS)] * len(PAIRS)}
        test = evaluate_test(split["test"], families, cutoff, policies)["results"]
        support = {"+".join((VIEWS[PAIRS[k][0]], VIEWS[PAIRS[k][1]])): round(p, 4)
                   for k, p in enumerate(minimax["probability"]) if p > 1e-9}
        entry.update(
            minimax_support=support,
            train_minimax=minimax["value"], train_fixed=fixed["value"],
            train_gain_points=100 * (fixed["value"] - minimax["value"]),
            train_reference_rejection=minimax["reference_rejection"],
            test={name: dict(worst_loss=test[name]["worst_loss"], correct_reject=test[name]["correct_reject"],
                             visible_pass_failure_acceptance=test[name]["visible_pass_failure_acceptance"])
                  for name in ("minimax", "fixed", "uniform", "visible_gate", "gate_minimax")},
        )
        sweep.append(entry)

    primary = next(c for c in GRID if pair_blocks(validation, c).mean(axis=0).max() <= CAP + 1e-12)
    result = dict(
        note="Post-hoc exploratory sensitivity; not used to select the primary policy.",
        fingerprint=data["fingerprint"],
        primary_cutoff=primary,
        binding_reference=binding_reference(validation, primary),
        cutoff_without_explanation_pairs=calibrate_without(validation, VIEWS.index("explanation")),
        any_training_gain=any(e.get("train_gain_points", 0) > 1e-9 for e in sweep),
        sweep=sweep,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "sweep"}, indent=2))
    for e in sweep:
        if not e["train_feasible"]:
            print(f"{e['cutoff']:.2f} infeasible")
            continue
        t = e["test"]
        print(f"{e['cutoff']:.2f} valrej={e['validation_max_pair_reject']:.1f} gain={e['train_gain_points']:.1f} "
              f"support={e['minimax_support']} | test worst mm={t['minimax']['worst_loss']:.3f} "
              f"fx={t['fixed']['worst_loss']:.3f} uni={t['uniform']['worst_loss']:.3f} "
              f"gate={t['visible_gate']['worst_loss']:.3f} g+mm={t['gate_minimax']['worst_loss']:.3f} "
              f"| rej mm={t['minimax']['correct_reject']:.2f} g+mm={t['gate_minimax']['correct_reject']:.2f}")


if __name__ == "__main__":
    main()
