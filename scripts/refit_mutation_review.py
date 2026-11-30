"""Resample only development templates and replay on the unchanged test sample."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_mutation_review import CAP, PAIRS, SEED, best_fixed, calibrate, labels, matrix, optimize, policy_blocks

DRAWS = 1000


def group_by_task(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row)
    return [groups[key] for key in sorted(groups)]


def summary(samples):
    return dict(median=float(np.median(samples)),
                percentile_range=np.quantile(samples, [.025, .975]).tolist())


def refit(data):
    groups = {split: [row for row in data["rows"] if row["split"] == split]
              for split in ("train", "validation", "test")}
    training = group_by_task(groups["train"])
    validation = [row for row in groups["validation"] if row["family"] == "reference"]
    if len(training) != 15 or len(validation) != 5:
        raise ValueError("Expected 15 training clusters and five validation references")
    test = groups["test"]
    families = data["families"]
    family, reference, _, failure = labels(test, families)
    denominators = family.sum(axis=0)
    rng = np.random.default_rng(SEED)
    cutoffs, support, exclusions = Counter(), Counter(), Counter()
    worst, rejection, paired, training_gap = [], [], [], []
    for _ in range(DRAWS):
        train = [row for index in rng.integers(0, len(training), len(training)) for row in training[index]]
        val = [validation[index] for index in rng.integers(0, len(validation), len(validation))]
        if {row["family"] for row in train} - {"reference"} != set(families):
            exclusions["missing_family"] += 1
            continue
        cutoff, _, in_grid = calibrate(val)
        if not in_grid:
            exclusions["validation_grid_infeasible"] += 1
            continue
        cutoffs[cutoff] += 1
        loss, reject = matrix(train, families, cutoff)
        optimal = optimize(loss, reject, CAP)
        if optimal is None:
            exclusions["training_cap_infeasible"] += 1
            continue
        fixed = best_fixed(loss, reject, CAP)
        blocks = policy_blocks(test, cutoff, {
            "minimax": optimal["probability"],
            "uniform": [1 / len(PAIRS)] * len(PAIRS),
        })
        def largest_loss(policy):
            return float(max(family.T @ (failure * (1. - blocks[policy])) / denominators))
        minimum_loss = largest_loss("minimax")
        worst.append(minimum_loss)
        rejection.append(float(blocks["minimax"][reference].mean()))
        paired.append(minimum_loss - largest_loss("uniform"))
        support[int(np.count_nonzero(np.array(optimal["probability"]) > 1e-7))] += 1
        if fixed is not None:
            training_gap.append(fixed["value"] - optimal["value"])
    return dict(seed=SEED, draws=DRAWS, excluded=dict(exclusions), valid=len(worst),
                cutoff_counts=dict(sorted(cutoffs.items())), support_sizes=dict(sorted(support.items())),
                test_worst_loss=summary(worst), test_correct_rejection=summary(rejection),
                test_minimax_minus_uniform=summary(paired),
                training_mix_gain_over_fixed=summary(training_gap), fixed_comparable=len(training_gap),
                mix_gain_draws=sum(gap > 1e-7 for gap in training_gap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = refit(json.loads(args.normalized.read_text()))
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
