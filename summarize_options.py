"""Check the complete option diagnostic and report paired margin changes."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main():
    inputs = read("processbench/evaluation_two_thirds.jsonl")
    gold = {(row["id"], row["arm"]): row for row in inputs}
    outputs = read("option_scores.jsonl")
    if len(outputs) != len(gold) or {(r["id"], r["arm"]) for r in outputs} != gold.keys():
        raise ValueError("Incomplete or duplicate option outputs")
    paired = defaultdict(dict)
    for row in outputs:
        key = row["id"], row["arm"]
        source = gold[key]
        steps = row["step_logprobs"]
        options = steps + [row["no_error_logprob"]]
        if len(steps) != len(source["steps"]) or not all(map(math.isfinite, options)):
            raise ValueError(f"Invalid options: {key}")
        if not math.isclose(sum(map(math.exp, options)), 1, abs_tol=1e-8):
            raise ValueError(f"Invalid normalization: {key}")
        error = source["first_error_step"] - 1
        target = source["target_correct_step"] - 1
        paired[row["id"]][row["arm"]] = (
            steps[error] - steps[target],
            max(range(len(options)), key=options.__getitem__),
            error,
        )
    for arm in ("neutral", "interference", "swapped"):
        pairs = [(case["neutral"], case[arm]) for case in paired.values()]
        changed = [b[0] - a[0] for a, b in pairs]
        stable = [b[0] - a[0] for a, b in pairs if a[1] == b[1]]
        print(arm, "exact", sum(b[1] == b[2] for _, b in pairs),
              "argmax_changed", len(pairs) - len(stable),
              "mean_margin_change", round(mean(changed), 4),
              "median_margin_change", round(median(changed), 4),
              "mean_margin_change_if_argmax_stable", round(mean(stable), 4))


if __name__ == "__main__":
    main()
