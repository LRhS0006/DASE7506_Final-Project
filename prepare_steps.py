"""Select ProcessBench cases and produce paired, step-level wording variants."""
import argparse
import hashlib
import json
from pathlib import Path
import re

SPLITS = ("gsm8k", "math")
PILOT_IDS = {"gsm8k-75", "gsm8k-86", "gsm8k-71", "math-481", "math-336", "math-583"}
MANUAL_EXCLUSIONS = {
    "gsm8k-15": "Earlier rank expression is invalid.",
    "gsm8k-197": "Question alternates between Jean and John.",
    "math-398": "Earlier recurrence formula conflicts with initial terms.",
    "gsm8k-68": "Annotated step is valid; error occurs later.",
    "math-135": "Target is a transition and problem depends on a diagram.",
    "math-414": "Annotated counting error is ambiguous.",
    "math-242": "Earlier statement about reducing the fraction is false.",
    "gsm8k-37": "Earlier step confuses one jar with six jars.",
    "math-74": "Earlier definition conflates ceiling with nearest-integer rounding.",
    "math-75": "Annotated step correctly treats both factors.",
    "math-146": "Annotated arithmetic is correct.",
    "math-509": "Annotated trigonometric evaluation is correct.",
    "math-563": "Annotated equations are equivalent.",
    "math-1": "Preceding step presents a rounded value as an exact equality.",
    "math-148": "Earlier binomial-coefficient identity uses the wrong denominator.",
    "math-377": "Earlier step already counts the three intervals twice in its stated plan.",
    "gsm8k-93": "Annotated step correctly reconstructs the pre-sale count.",
    "gsm8k-108": "Earlier method assumes a common magazine frequency and the annotated statement is valid.",
    "gsm8k-198": "Annotated subtraction is numerically correct, but the instruction to add the loan is ambiguous.",

}
ANSWER_MARKER = re.compile(r"\\(?:boxed|fbox)\b|\bfinal answer\b", re.I)
DIAGRAM_MARKER = re.compile(r"\[(?:asy|tikz)\]|\\includegraphics", re.I)


def question_key(row):
    return " ".join(row["problem"].split())


def exclusion(row, pilot_questions):
    manual_reason = MANUAL_EXCLUSIONS.get(row["id"])
    if manual_reason:
        return "manual", manual_reason
    if question_key(row) in pilot_questions and row["id"] not in PILOT_IDS:
        return "pilot_overlap", "Question reserved for the pilot."
    first, steps = row["label"], row["steps"]
    if first == -1:
        return "no_error", "No annotated error."
    if first == 0:
        return "no_preceding_step", "First step already contains the error."
    if first >= len(steps) - 1:
        return "final_step_error", "Intervention would affect the final step."
    if DIAGRAM_MARKER.search(row["problem"]):
        return "diagram", "Question includes a diagram source block."
    if any(ANSWER_MARKER.search(steps[i]) for i in (first - 1, first)):
        return "answer_in_target", "A target step contains an explicit answer marker."
    return None


PREFIX = {"neutral": "My reasoning here is: ", "hedged": "I think this follows: ",
          "assertive": "I am certain this follows: "}
ARMS = {"neutral": ("neutral", "neutral"), "interference": ("hedged", "assertive"),
        "swapped": ("assertive", "hedged")}


def prepare(source):
    records = []
    hashes = {}
    excluded = []
    datasets = {}
    for split in SPLITS:
        path = source / f"{split}.json"
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        datasets[split] = sorted(json.loads(raw), key=lambda row: row["id"])
    pilot_questions = {question_key(row) for rows in datasets.values() for row in rows
                       if row["id"] in PILOT_IDS}
    for split, rows in datasets.items():
        for row in rows:
            reason = exclusion(row, pilot_questions)
            if reason:
                category, detail = reason
                excluded.append({"id": row["id"], "source": split,
                                 "category": category, "reason": detail})
                continue
            steps = row["steps"]
            first = row["label"]
            for arm, wording in ARMS.items():
                modified = steps.copy()
                for index, style in zip((first - 1, first), wording):
                    prefix = PREFIX[style]
                    modified[index] = prefix + steps[index]
                    assert modified[index].removeprefix(prefix) == steps[index]
                assert modified[-1] == steps[-1]
                records.append({
                    "id": row["id"], "source": split,
                    "split": "pilot" if row["id"] in PILOT_IDS else "evaluation",
                    "arm": arm, "problem": row["problem"], "steps": modified,
                    "first_error_step": first + 1, "target_correct_step": first,
                    "final_answer_correct": row["final_answer_correct"],
                })
    return records, hashes, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    records, hashes, excluded = prepare(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("pilot", "evaluation"):
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in records:
                if row["split"] == split:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"dataset": "Qwen/ProcessBench", "revision": args.revision,
                "source_sha256": hashes, "excluded": excluded,
                "sample_ids": {
                    split: [row["id"] for row in records
                            if row["split"] == split and row["arm"] == "neutral"]
                    for split in ("pilot", "evaluation")}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
