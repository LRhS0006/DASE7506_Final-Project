"""Generate two single-step variants for the locked formal sample."""
import json
from pathlib import Path
from prepare_steps import PREFIX


def main():
    root = Path(__file__).parent / "processbench"
    def read(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines()]

    formal = read("evaluation_two_thirds.jsonl")
    neutral = {r["id"]: r for r in formal if r["arm"] == "neutral"}
    joint = {r["id"]: r for r in formal if r["arm"] == "interference"}
    if len(neutral) != 345 or neutral.keys() != joint.keys():
        raise ValueError("Unexpected formal sample")
    output = []
    for key, row in neutral.items():
        for arm, field, style in (
            ("hedged_correct_only", "target_correct_step", "hedged"),
            ("assertive_error_only", "first_error_step", "assertive"),
        ):
            index = row[field] - 1
            steps = row["steps"].copy()
            replacement = joint[key]["steps"][index]
            if replacement != PREFIX[style] + steps[index].removeprefix(PREFIX["neutral"]):
                raise ValueError(f"Unexpected wording for {key}")
            steps[index] = replacement
            output.append(dict(row, arm=arm, steps=steps))

    (root / "evaluation_single_step.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
