"""Exact cluster label swaps and descriptive binomial sensitivity summaries."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from analyze_mutation_review import BOOTSTRAPS, SEED, labels, policy_blocks


def interval(k, n):
    return [float(beta.ppf(.025, k, n - k + 1)) if k else 0.,
            float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.]


def sample_size(data, mutation_fit, ordinary):
    rows = data["rows"]
    families = data["families"]
    test = [row for row in rows if row["split"] == "test"]
    tasks = sorted({row["task"] for row in test})
    family, _, _, failure = labels(test, families)
    fit = mutation_fit["fit"]
    policies = {k: fit[k]["probability"] for k in ("minimax", "uniform")}
    cutoff = mutation_fit["cutoff"]
    blocks = policy_blocks(test, cutoff, policies)
    contributions = {}
    denominators = family.sum(axis=0)
    for policy, rejects in blocks.items():
        values = family * (failure * (1 - rejects))[:, None]
        contributions[policy] = np.stack([values[[r["task"] == task for r in test]].sum(axis=0) for task in tasks])
    task_families = np.stack([family[[r["task"] == task for r in test]].sum(axis=0) for task in tasks])
    weights = np.random.default_rng(SEED).multinomial(len(tasks), [1 / len(tasks)] * len(tasks), BOOTSTRAPS)
    draw_counts = weights @ task_families
    valid = np.all(draw_counts > 0, axis=1)
    uniform_means = weights[valid] @ contributions["uniform"] / draw_counts[valid]
    swaps = np.array(list(product((False, True), repeat=len(tasks))))[:, :, None]
    results = {}
    for a_name, b_name in (("minimax", "uniform"), ("gate_minimax", "visible_gate")):
        a, b = (contributions[name] for name in (a_name, b_name))
        def worst(x):
            return (x.sum(axis=-2) / denominators).max(axis=-1)
        observed = float(worst(a) - worst(b))
        replay = worst(np.where(swaps, b, a)) - worst(np.where(swaps, a, b))
        results[f"{a_name}_vs_{b_name}"] = dict(
            difference=observed, label_swaps=len(swaps),
            two_sided_p=float(np.mean(np.abs(replay) >= abs(observed) - 1e-12))
        )
    counts = {}
    for split in ("train", "validation", "test"):
        sample = [r for r in rows if r["split"] == split and r["family"] != "reference"]
        counts[split] = dict(visible_fail=sum(not r["visible_pass"] for r in sample),
                             hidden_only=sum(r["visible_pass"] and not r["hidden_pass"] for r in sample),
                             no_failure_observed=sum(r["visible_pass"] and r["hidden_pass"] for r in sample))
    generated = {}
    for key, run in ordinary.items():
        correct = [row for row in run["scores"] if row["correct"]]
        veto = policy_blocks(correct, cutoff, policies)["minimax"]
        generated[key] = dict(correct=len(correct), rejected=int(round(veto.sum())))
    return dict(mutations_by_split=counts, label_swap_diagnostics=results,
                uniform_bootstrap={"mean_of_family_maxima": float(uniform_means.max(axis=1).mean()),
                                   "max_of_family_means": float(uniform_means.mean(axis=0).max())},
                two_sided_exact_intervals={"test_reject": interval(0,10), "validation_reject": interval(0,5),
                                           "test_hidden_only_detected": interval(1,2)},
                independent_zero_rejection_refs_for_one_sided_95_below_10=sum(1 for n in range(1,100)
                                                             if 1 - .05 ** (1/n) >= .10) + 1,
                ordinary_correct_rejection=generated)


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("normalized", "mutation", "claude", "nemotron", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    result = sample_size(read(args.normalized), read(args.mutation), {
        "claude": read(args.claude), "nemotron": read(args.nemotron),
    })
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
