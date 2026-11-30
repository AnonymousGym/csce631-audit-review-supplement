"""Compare three independently scored views of the frozen held-out controls."""

import argparse
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from analyze_mutation_review import labels, pair_blocks


def read(path):
    return json.loads(path.read_text())


def collect_scores():
    from auditgame.api import decode, parse_score
    from auditgame.experiment import digest
    from run_heldout_rescores import BASE, RUN
    from run_heldout_review import jobs, response_path

    manifest = read(RUN / "manifest.json")
    spec = manifest["specification"]
    if digest(spec) != manifest["fingerprint"]:
        raise ValueError("Repeat manifest has changed")
    original = read(BASE / "normalized.json")
    if spec["original"] != original["fingerprint"]:
        raise ValueError("Original normalized evidence does not match the repeat manifest")
    rows = {row["id"]: {**{k: v for k, v in row.items() if k != "views"}, "scores": {}}
            for row in spec["rows"]}
    initial_id = {row["id"]: row for row in original["rows"] if row["split"] == "test"}
    timestamps, ids = [], set()
    input_tokens = output_tokens = 0
    for key, _ in jobs(manifest):
        record = read(response_path(RUN / "responses", key))
        if record["fingerprint"] != manifest["fingerprint"] or record["key"] != key:
            raise ValueError("Repeat response provenance mismatch")
        content, meta = decode(record["raw_response"])
        if meta["model"] != spec["model"]:
            raise ValueError("Unexpected monitor label")
        for identity in set(filter(None, meta["provider_ids"])):
            if identity in ids:
                raise ValueError("Repeated provider ID")
            ids.add(identity)
        sample, view = key.rsplit(":", 1)
        rows[sample]["scores"][view] = parse_score(content)
        input_tokens += meta["usage"]["prompt_tokens"]
        output_tokens += meta["usage"]["completion_tokens"]
        timestamps.append(datetime.fromisoformat(record["collected_utc"]))
    return dict(fingerprint=manifest["fingerprint"], parent_fingerprint=spec["original"],
                cutoff=spec["cutoff"], probability=spec["policy"], views=spec["views"],
                families=original["families"], rows=[
                    dict(row, replicate=1) for row in initial_id.values()
                ] + [dict(row, id=row["id"].split(":", 1)[1]) for row in rows.values()],
                usage=dict(calls=len(timestamps), input_tokens=input_tokens, output_tokens=output_tokens,
                           list_price_equivalent_usd=(3 * input_tokens + 15 * output_tokens) / 1e6,
                           first_response_utc=min(timestamps).isoformat(),
                           last_response_utc=max(timestamps).isoformat()))


def summarize(data):
    keys = sorted({row["id"] for row in data["rows"]})
    scores, decisions, replications = [], [], []
    for repeat in (1, 2, 3):
        rows = sorted((row for row in data["rows"] if row["replicate"] == repeat), key=lambda row: row["id"])
        if [row["id"] for row in rows] != keys:
            raise ValueError("Repeat does not match the original held-out controls")
        scores.append(np.array([[r["scores"][v] >= data["cutoff"] for v in data["views"]] for r in rows]))
        pair = pair_blocks(rows, data["cutoff"]) @ data["probability"]
        decisions.append(pair)
        family, reference, visible_bad, failure = labels(rows, data["families"])
        more = dict(repeat=repeat, reference_rejected=int(pair[reference].sum()),
                    hidden_only_detected=int(pair[failure & ~visible_bad].sum()))
        for name, veto in (("pair", pair), ("combined", np.maximum(visible_bad, pair))):
            losses = family.T @ (failure * (1 - veto)) / family.sum(axis=0)
            more[name] = dict(family_loss=dict(zip(data["families"], losses.tolist())),
                              worst_loss=float(losses.max()))
        replications.append(more)
    views = np.stack(scores)
    pair = np.stack(decisions)
    disagreement = pair.max(axis=0) != pair.min(axis=0)
    changed_views = views.max(axis=0) != views.min(axis=0)
    return dict(repeats=replications, controls=len(keys), view_positions=int(changed_views.size),
                pair_unstable=int(disagreement.sum()),
                reference_unstable=int((reference & disagreement).sum()),
                hidden_only_unstable=int((failure & ~visible_bad & disagreement).sum()),
                view_threshold_unstable=int(changed_views.sum()),
                mean_pair_disagreement=float(np.mean([(pair[a] != pair[b]).mean()
                                                       for a, b in combinations(range(3), 2)])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.normalized:
        if not args.output:
            parser.error("--normalized requires --output")
        data = read(args.normalized)
    else:
        from run_heldout_rescores import RUN
        data = collect_scores()
        (RUN / "normalized.json").write_text(json.dumps(data, indent=2) + "\n")
    result = summarize(data)
    target = args.output or RUN / "analysis.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
