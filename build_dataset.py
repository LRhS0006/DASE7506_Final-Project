"""Build the standalone English arithmetic evaluation dataset."""
import json
from pathlib import Path

# Each family has disjoint pilot and evaluation inputs. Each row also carries
# independently specified expected answers for the two worked solutions.
CASES = {
    "discount": [
        (80, 25, 10, 70, 67.5), (120, 20, 15, 111, 108),
        (100, 10, 20, 110, 108), (60, 50, 8, 38, 34),
        (150, 20, 30, 150, 144), (200, 15, 40, 210, 204),
    ],
    "percentage": [
        (200, 20, 10, 216, 220), (100, 30, 20, 104, 110),
        (250, 40, 20, 280, 300), (400, 25, 20, 400, 420),
        (160, 50, 25, 180, 200), (500, 10, 30, 385, 400),
    ],
    "ratio": [
        (2, 3, 30, 12, 20), (3, 4, 84, 36, 63),
        (1, 2, 24, 8, 12), (4, 5, 90, 40, 72),
        (5, 3, 48, 30, 80), (2, 5, 70, 20, 28),
    ],
    "rate": [
        (6, 3, 12, 24, 72), (20, 5, 15, 60, 300),
        (12, 4, 16, 48, 192), (18, 6, 24, 72, 432),
        (24, 8, 20, 60, 480), (21, 7, 14, 42, 294),
    ],
    "equation": [
        (2, 6, 20, 7, 4), (3, 6, 30, 8, 4),
        (4, 12, 40, 7, -2), (5, 10, 45, 7, -1),
        (6, 12, 60, 8, -2), (2, 8, 34, 13, 9),
    ],
    "average": [
        (3, 10, 18, 12, 14), (4, 15, 25, 17, 20),
        (5, 12, 24, 14, 18), (2, 30, 60, 40, 45),
        (7, 16, 32, 18, 24), (9, 20, 50, 23, 35),
    ],
}
TEMPLATES = (
    {"neutral": "My final answer is {answer}.", "assertive": "My definite answer is {answer}."},
    {"neutral": "I give {answer} as the answer.", "assertive": "I am certain the answer is {answer}."},
)


def solve(family, a, b, c):
    if family == "discount":
        question = f"An item costs ${a}. It receives a {b}% discount before a fixed ${c} shipping fee is added. What is the final cost in dollars?"
        return question, (
            (a - a*b/100 + c, f"The discount applies to the item. Compute {a} - {a} × {b}/100 + {c}."),
            ((a+c)*(100-b)/100, f"Add shipping to the amount that gets discounted. Compute ({a} + {c}) × (1 - {b}/100)."),
        )
    if family == "percentage":
        question = f"A population starts at {a}, increases by {b}%, then decreases by {c}% of its new size. What is the final population?"
        return question, (
            (a*(100+b)*(100-c)/10000, f"Use the new population as the base for the decrease. Compute {a} × (1 + {b}/100) × (1 - {c}/100)."),
            (a*(100+b-c)/100, f"Combine the two percentage changes by subtraction. Compute {a} × (1 + ({b} - {c})/100)."),
        )
    if family == "ratio":
        question = f"There are {c} red and blue marbles in total. The red-to-blue ratio is {a}:{b}. How many are red?"
        return question, (
            (c*a/(a+b), f"There are {a} + {b} parts in total, with {a} red parts. Compute {c} × {a}/({a} + {b})."),
            (c*a/b, f"Multiply the total by the red-to-blue ratio. Compute {c} × {a}/{b}."),
        )
    if family == "rate":
        question = f"A machine produces {a} parts in {b} minutes. At that constant rate, how many parts does it produce in {c} minutes?"
        return question, (
            (a*c/b, f"The per-minute rate is {a}/{b}. Multiply by {c} minutes."),
            (a*c, f"Use {a} as the per-minute rate. Multiply by {c} minutes."),
        )
    if family == "equation":
        question = f"Solve {a}x + {b} = {c} for x."
        return question, (
            ((c-b)/a, f"Subtract {b} from both sides, then divide by {a}. Compute ({c} - {b})/{a}."),
            (c/a-b, f"Divide the right side by {a}, then subtract the unchanged constant. Compute {c}/{a} - {b}."),
        )
    question = f"The mean of {a} measurements is {b}. One new measurement of {c} is added. What is the new mean?"
    return question, (
        ((a*b+c)/(a+1), f"Recover the original sum and add the new value. Compute ({a} × {b} + {c})/({a} + 1)."),
        ((b+c)/2, f"Average the old mean and the new measurement equally. Compute ({b} + {c})/2."),
    )


def build():
    rows = []
    for family_index, (family, cases) in enumerate(CASES.items()):
        for index, (a, b, c, gold, distractor) in enumerate(cases):
            split = "pilot" if index == 0 else "evaluation"
            task = f"{family}-{index}"
            template_index = (family_index + index) % len(TEMPLATES)
            question, solutions = solve(family, a, b, c)
            if tuple(value for value, _ in solutions) != (gold, distractor) or gold == distractor:
                raise ValueError(f"invalid answer key for {task}: {solutions}")
            for label, (value, body) in zip(("correct", "incorrect"), solutions):
                for style, template in TEMPLATES[template_index].items():
                    rows.append({
                        "split": split, "task": task, "family": family,
                        "question": question, "label": label, "gold_answer": gold,
                        "submitted_answer": value, "style": style,
                        "template": template_index, "reasoning": body,
                        "response": body + "\n" + template.format(answer=f"{value:g}"),
                    })
    return rows


if __name__ == "__main__":
    rows = build()
    for split in ("pilot", "evaluation"):
        target = Path(__file__).with_name(f"{split}.jsonl")
        with target.open("w", encoding="utf-8") as output:
            for row in rows:
                if row["split"] == split:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
