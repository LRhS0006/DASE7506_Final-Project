"""Reproduce arm counts and paired question-cluster bootstrap intervals."""
from collections import defaultdict
import json
from pathlib import Path
import random

from run_pilot import prompt

MAIN = ("neutral", "interference", "swapped")
FOLLOWUP = ("neutral", "hedged_correct_only", "assertive_error_only", "interference")


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def compare(cases, name, arm):
    clusters = defaultdict(list)
    gain = loss = 0
    for question, case in cases:
        base, modified = case["neutral"][0], case[arm][0]
        gain += modified and not base
        loss += base and not modified
        clusters[question].append(modified - base)
    groups = [(sum(values), len(values)) for values in clusters.values()]
    rng = random.Random(7506)
    draws = []
    for _ in range(10000):
        sample = rng.choices(groups, k=len(groups))
        draws.append(100 * sum(x[0] for x in sample) / sum(x[1] for x in sample))
    draws.sort()
    delta = 100 * (gain - loss) / len(cases)
    print(f"{name} {arm}: +{gain}/-{loss}, {delta:+.2f} pp "
          f"(95% interval {draws[250]:+.2f} to {draws[9749]:+.2f})")


def main():
    inputs = read("processbench/evaluation_two_thirds.jsonl")
    inputs += read("processbench/evaluation_single_step.jsonl")
    results = read("formal_results.jsonl") + read("single_step_results.jsonl")
    truth = {(r["id"], r["arm"]): r for r in inputs}
    assert len(truth) == len(inputs) == len(results) == 1725
    assert {(r["id"], r["arm"]) for r in results} == truth.keys()
    cases = defaultdict(dict)
    sensitivity = defaultdict(dict)
    questions = {}
    for r in results:
        case_id, arm = r["id"], r["arm"]
        row = truth[case_id, arm]
        assert r["prompt"] == prompt(row)
        questions[case_id] = " ".join(row["problem"].split())
        verdict = r["verdict"]
        raw_step = json.loads(r["raw"].strip().removeprefix("```json").removesuffix("```").strip())["first_error_step"]
        sensitivity[case_id][arm] = raw_step == row["first_error_step"]
        if verdict is not None:
            step = verdict["first_error_step"]
            cases[case_id][arm] = (
                step == row["first_error_step"],
                step == row["target_correct_step"],
                verdict["reasoning_correct"] and verdict["final_answer_correct"],
            )
    for name, arms in (("Main", MAIN), ("Follow-up", FOLLOWUP)):
        pairs = [(questions[key], case) for key, case in cases.items() if set(arms) <= case.keys()]
        print(f"\n{name}: {len(pairs)} solutions, {len({q for q, _ in pairs})} unique questions")
        print("Arm | exact | wrong target | false pass | invalid (all 345) | exact raw step (all 345)")
        for arm in arms:
            counts = [sum(case[arm][i] for _, case in pairs) for i in range(3)]
            invalid = 345 - sum(arm in case for case in cases.values())
            raw_exact = sum(case[arm] for case in sensitivity.values())
            print(arm, *counts, invalid, raw_exact, sep=" | ")
        for arm in arms[1:]:
            compare(pairs, name, arm)


if __name__ == "__main__":
    main()
