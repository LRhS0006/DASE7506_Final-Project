"""Select two thirds of the screened corpus before model evaluation."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random


def main():
    root = Path(__file__).parent / "processbench"
    source = root / "evaluation.jsonl"
    data = source.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    by_source = defaultdict(set)
    for row in rows:
        by_source[row["source"]].add(row["id"])

    seed = 7506
    rng = random.Random(seed)
    selected = {
        split: sorted(rng.sample(sorted(ids), round(2 * len(ids) / 3)))
        for split, ids in sorted(by_source.items())
    }
    keep = {case_id for ids in selected.values() for case_id in ids}
    output = [row for row in rows if row["id"] in keep]
    (root / "evaluation_two_thirds.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
        encoding="utf-8",
    )
    manifest = {"seed": seed, "source_sha256": hashlib.sha256(data).hexdigest(),
                "sample_ids_by_source": selected}
    (root / "evaluation_two_thirds_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
