"""Reproduce the new ordinary mutation monitor payloads without model requests."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from auditgame.followup_controls import MAX_MUTATIONS, SEED, mutation_rows
from auditgame.tasks import make_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=Path("mutation-collection-manifest.json"))
    parser.add_argument("--followup", type=Path, default=Path("final-followups-normalized.json"))
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text())
    followup = json.loads(args.followup.read_text())
    if followup["primary_fingerprint"] != primary["fingerprint"]:
        raise ValueError("Primary fingerprint differs")
    rows, eligible = mutation_rows(primary, {task.id: task for task in make_tasks() if task.split == "test"})
    original = primary["specification"]
    spec = {key: original[key] for key in ("model", "base_url", "temperature", "cap", "views", "prompt")} | {
        "primary": primary["fingerprint"], "cutoff": followup["cutoff"], "probability": followup["probability"],
        "kind": "outcome_independent_ordinary_mutations", "rows": rows,
        "seed": SEED, "eligible": eligible, "sample_cap": MAX_MUTATIONS,
    }
    fingerprint = sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if fingerprint != followup["unfiltered-mutation-scores-v1"]["metadata"]["manifest"]:
        raise ValueError("Additional mutation manifest did not reproduce")
    print(f"Recreated all {len(rows)} additional mutation control payloads offline.")


if __name__ == "__main__":
    main()
