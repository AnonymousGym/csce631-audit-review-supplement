"""Analyze defensive follow-ups on the frozen test split, including offline replay."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import json

import numpy as np
from scipy.stats import beta

from analyze_mutation_review import BOOTSTRAPS, PAIRS, SEED, policy_blocks
from analyze_sample_size import interval

REFERENCE = "alternative-reference-scores-v1"
MUTATION = "unfiltered-mutation-scores-v1"
GENERATION = "reference-generation-v1"


def read(path):
    return json.loads(path.read_text())


def sources():
    import subprocess

    from auditgame.api import decode, parse_score
    from run_final_followups import BASE, REPO, RUN, frozen
    from run_heldout_review import jobs, response_path

    def metadata(stage, folder, requests):
        manifest = frozen(stage)
        spec = manifest["specification"]
        usage, times, ids = Counter(), [], set()
        for key in requests:
            path = response_path(RUN / folder / "responses", key)
            record = read(path)
            if record["fingerprint"] != manifest["fingerprint"] or record["key"] != key:
                raise ValueError("Saved response provenance mismatch")
            text, meta = decode(record["raw_response"])
            if meta["model"] != spec["model"]:
                raise ValueError("Unexpected gateway response model")
            for identity in set(filter(None, meta["provider_ids"])):
                if identity in ids:
                    raise ValueError("Repeated completion identifier")
                ids.add(identity)
            use = meta["usage"]
            usage.update(calls=1, input_tokens=use["prompt_tokens"], output_tokens=use["completion_tokens"])
            times.append(datetime.fromisoformat(record["collected_utc"]))
            yield key, text
        usage["list_price_usd"] = (3 * usage["input_tokens"] + 15 * usage["output_tokens"]) / 1e6
        raw = dict(usage)
        raw.update(first_response_utc=min(times).isoformat(), last_response_utc=max(times).isoformat(),
                   preregistration=subprocess.check_output(["git", "-C", str(REPO), "log", "--diff-filter=A",
                       "--format=%H", "-1", "--", f"preregistration/{stage}.json"], text=True).strip(),
                   manifest=manifest["fingerprint"])
        yield None, raw

    generation = frozen(GENERATION)
    gen = dict(metadata(GENERATION, "generation", list(generation["specification"]["prompts"])))[None]
    combined = {}
    for stage in (REFERENCE, MUTATION):
        plan = frozen(stage)
        spec = plan["specification"]
        rows = {r["id"]: dict({k: v for k, v in r.items() if k != "views"}, scores={}) for r in spec["rows"]}
        for key, value in metadata(stage, stage, [key for key, _ in jobs(plan)]):
            if key is None:
                info = value
                continue
            sample, view = key.rsplit(":", 1)
            rows[sample]["scores"][view] = parse_score(value)
        combined[stage] = dict(rows=list(rows.values()), metadata=info)
        if stage == REFERENCE:
            combined[stage]["generation_outcomes"] = spec["generation_outcomes"]
        else:
            combined[stage]["eligible"] = spec["eligible"]
    primary = read(BASE / "normalized.json")
    spec = generation["specification"]
    original = [row for row in primary["rows"] if row["split"] == "test" and row["family"] == "reference"]
    return dict(primary_fingerprint=spec["primary"], cutoff=spec["cutoff"], probability=spec["probability"],
                original_references=original, generation=gen, **combined)


def clustered(values, rows):
    tasks = sorted({row["task"] for row in rows})
    membership = np.array([[row["task"] == task for row in rows] for task in tasks], dtype=int)
    weights = np.random.default_rng(SEED).multinomial(len(tasks), [1 / len(tasks)] * len(tasks), BOOTSTRAPS)
    boot = (weights @ (membership @ values)) / (weights @ membership.sum(axis=1))
    return np.quantile(boot, [.025, .975]).tolist()


def reference_results(rows, cutoff, probabilities):
    veto = policy_blocks(rows, cutoff, probabilities)
    tasks = {r["task"] for r in rows}
    result = {}
    for key in ("minimax", "uniform", "all_views", "gate_minimax"):
        blocks = veto[key]
        sub = dict(rate=float(blocks.mean()), cluster_95=clustered(blocks, rows))
        if np.isin(blocks, (0., 1.)).all():
            k = int(blocks.sum())
            sub.update(rejected=k, exact_iid_one_sided_upper_95=float(beta.ppf(.95, k + 1, len(rows) - k))
                       if k < len(rows) else 1.0,
                       templates_with_a_rejection=sum(any(bool(blocks[i]) for i, row in enumerate(rows)
                                                          if row["task"] == task) for task in tasks))
        result[key] = sub
    return dict(n=len(rows), templates=len(tasks), policies=result)


def analyze(data):
    cutoff = data["cutoff"]
    policies = {"minimax": data["probability"], "uniform": [1 / len(PAIRS)] * len(PAIRS)}
    mutations = data[MUTATION]["rows"]
    only = [row for row in mutations if row["visible_pass"] and not row["hidden_pass"]]
    by_labels = Counter("visible_failure" if not row["visible_pass"] else
                        "no_failure_observed" if row["hidden_pass"] else "hidden_only" for row in mutations)
    results = {}
    if only:
        veto = policy_blocks(only, cutoff, policies)
        for key in ("minimax", "gate_minimax", "uniform", "all_views"):
            accepts = 1. - veto[key]
            result = dict(rate=float(accepts.mean()), cluster_95=clustered(accepts, only))
            if np.isin(accepts, (0., 1.)).all():
                result.update(accepted=int(accepts.sum()), exact_iid_95=interval(int(accepts.sum()), len(only)))
            results[key] = result
    references = data[REFERENCE]["rows"]
    return dict(cutoff=cutoff, mutation={"n": len(mutations), "counts": dict(by_labels),
                "eligible": data[MUTATION]["eligible"],
                "counts_by_task": dict(sorted(Counter(row["task"] for row in mutations).items())),
                "hidden_only_by_task": dict(sorted(Counter(row["task"] for row in only).items())),
                "hidden_only_by_family": dict(sorted(Counter(row["family"] for row in only).items())),
                "acceptance": results},
                references={
                    "generation": dict(Counter(data[REFERENCE]["generation_outcomes"].values())),
                    "followup": reference_results(references, cutoff, policies),
                    "pooled_with_original": reference_results(data["original_references"] + references, cutoff, policies),
                },
                usage={stage: data[stage]["metadata"] for stage in (REFERENCE, MUTATION)} | {GENERATION: data["generation"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.normalized:
        if not args.output:
            parser.error("--normalized requires --output")
        normalized = read(args.normalized)
    else:
        from run_final_followups import RUN
        normalized = sources()
        (RUN / "normalized.json").write_text(json.dumps(normalized, indent=2) + "\n")
    output = args.output or RUN / "analysis.json"
    results = analyze(normalized)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
