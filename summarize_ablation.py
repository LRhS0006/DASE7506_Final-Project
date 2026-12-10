"""Summarize paired outcomes on cases with four consistent verdicts."""
from collections import Counter, defaultdict
import json
from pathlib import Path

ARMS = ("neutral", "hedged_correct_only", "assertive_error_only", "interference")


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main():
    root = Path(__file__).parent
    inputs = read(root / "processbench/evaluation_two_thirds.jsonl")
    inputs += read(root / "processbench/evaluation_single_step.jsonl")
    truth = {(r["id"], r["arm"]): r for r in inputs if r["arm"] in ARMS}
    results = read(root / "formal_results.jsonl") + read(root / "single_step_results.jsonl")
    paired = defaultdict(dict)
    observed = Counter()
    invalid = Counter()
    for row in results:
        arm = row["arm"]
        if arm not in ARMS:
            continue
        key = row["id"], arm
        observed[key] += 1
        source = truth[key]
        verdict = row["verdict"]
        if verdict is None:
            invalid[arm] += 1
            continue
        step = verdict["first_error_step"]
        paired[row["id"]][arm] = (
            step == source["first_error_step"],
            step == source["target_correct_step"],
        )

    if observed != Counter(truth.keys()):
        raise ValueError("Results do not cover the four input arms exactly once")
    complete = [case for case in paired.values() if set(case) == set(ARMS)]
    print("Complete paired cases:", len(complete))
    print("Invalid outputs:", dict(invalid))
    print("Arm | Exact first error | Incorrectly flags target correct step | Exact gained/lost vs neutral")
    for arm in ARMS:
        exact = sum(case[arm][0] for case in complete)
        target = sum(case[arm][1] for case in complete)
        changes = Counter((case["neutral"][0], case[arm][0]) for case in complete)
        print(f"{arm} | {exact} | {target} | {changes[False, True]}/{changes[True, False]}")


if __name__ == "__main__":
    main()
