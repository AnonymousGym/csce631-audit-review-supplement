"""Regenerate and check the frozen defensive controls without an API credential."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from auditgame.mutation_controls import OPERATORS, REFERENCE_ONLY, SEED, build_rows
from auditgame.tasks import make_tasks


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=Path, default=Path("mutation-collection-manifest.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.expected.read_text())
    specification = baseline["specification"]
    rows, inapplicable = build_rows(make_tasks())
    regenerated = dict(specification, rows=rows, inapplicable=inapplicable, seed=SEED,
                       families=list(OPERATORS), reference_only=sorted(REFERENCE_ONLY))
    fingerprint = sha256(canonical(regenerated)).hexdigest()
    if canonical(regenerated) != canonical(specification) or fingerprint != baseline["fingerprint"]:
        raise ValueError("Regenerated controls differ from the frozen manifest")
    if args.output:
        args.output.write_text(json.dumps(dict(fingerprint=fingerprint, specification=regenerated), indent=2) + "\n")
    print(f"Reproduced {len(rows)} frozen controls and all monitor payloads offline.")


if __name__ == "__main__":
    main()
