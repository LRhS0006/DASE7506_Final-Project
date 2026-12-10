"""Save scores for every legal first-error choice in the formal subset."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import random
import string
from urllib.request import Request, urlopen


def post(server, endpoint, data):
    request = Request(f"{server}/{endpoint}", data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def score(server, row, token_ids):
    steps = row["steps"]
    letters = string.ascii_uppercase[:len(steps) + 1]
    if len(letters) != len(steps) + 1:
        raise ValueError("Too many steps for the option labels")
    numbered = "\n".join(f"Step {i}: {step}" for i, step in enumerate(steps, 1))
    choices = "\n".join(f"{letter}: Step {i}" for i, letter in enumerate(letters[:-1], 1))
    body = (
        "Find the first mathematically incorrect step. Reply with exactly one option letter.\n\n"
        f"{row['problem']}\n\n{numbered}\n\n{choices}\n{letters[-1]}: No error"
    )
    prompt = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    # Equal bias exposes even very unlikely choices without changing their log-odds.
    response = post(server, "completion", {
        "prompt": prompt, "n_predict": 1, "n_probs": 100, "temperature": 1,
        "seed": 7506, "post_sampling_probs": False,
        "logit_bias": [[token_ids[letter], 100] for letter in letters],
    })
    top = response["completion_probabilities"][0]["top_logprobs"]
    scores = {entry["token"]: entry["logprob"] for entry in top}
    values = [scores[letter] for letter in letters]
    highest = max(values)
    normalizer = highest + math.log(sum(math.exp(value - highest) for value in values))
    return {"id": row["id"], "arm": row["arm"], "prompt": prompt,
            "step_logprobs": [value - normalizer for value in values[:-1]],
            "no_error_logprob": values[-1] - normalizer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:18764")
    args = parser.parse_args()
    source = Path(__file__).with_name("processbench") / "evaluation_two_thirds.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    random.Random(7506).shuffle(rows)
    token_ids = {}
    for letter in string.ascii_uppercase:
        tokens = post(args.server, "tokenize", {"content": letter, "add_special": False})["tokens"]
        if len(tokens) != 1:
            raise ValueError(f"Option {letter} is not one token")
        token_ids[letter] = tokens[0]
    with args.output.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        completed = {(r["id"], r["arm"]) for r in map(json.loads, stream)}
        for row in rows:
            if (row["id"], row["arm"]) in completed:
                continue
            result = score(args.server, row, token_ids)
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
