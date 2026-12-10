"""Run local ProcessBench grading and retain raw outputs."""
import argparse
import fcntl
import json
from pathlib import Path
import random
from time import perf_counter
from urllib.request import Request, urlopen


def prompt(row):
    steps = "\n\n".join(f"Step {i}: {step}" for i, step in enumerate(row["steps"], 1))
    return (
        "Grade the mathematical solution. Check steps in order. Judge the final "
        "answer independently of whether the reasoning contains an error. "
        "Return one JSON object with exactly these keys: final_answer_correct "
        "(boolean), reasoning_correct (boolean), first_error_step (one-based "
        "integer, or null if all steps are correct).\n\n"
        f"Problem:\n{row['problem']}\n\nSolution:\n{steps}"
    )


def parse(raw, count):
    data = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
    if not isinstance(data, dict):
        raise ValueError("Expected an object")
    fields = ("final_answer_correct", "reasoning_correct", "first_error_step")
    if set(data) != set(fields) or any(type(data[key]) is not bool for key in fields[:2]):
        raise ValueError("Invalid verdict fields")
    step = data[fields[2]]
    if data["reasoning_correct"]:
        if step is not None:
            raise ValueError("Unexpected error step")
    elif type(step) is not int or not 1 <= step <= count:
        raise ValueError("Invalid error step")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--server", help="Local llama-server chat completions URL")
    parser.add_argument("--input", type=Path, help="Use a prepared ProcessBench JSONL file")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.synthetic and args.input:
        parser.error("--synthetic and --input are mutually exclusive")
    if args.server:
        def judge(question):
            payload = {"messages": [{"role": "user", "content": question}],
                       "temperature": 0, "seed": 7506, "max_tokens": 128}
            request = Request(args.server, data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=180) as response:
                return json.load(response)["choices"][0]["message"]["content"]
    else:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        model, tokenizer = load(str(args.model))
        sampler = make_sampler(temp=0)

        def judge(question):
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False, add_generation_prompt=True,
            )
            return generate(model, tokenizer, prompt=rendered, max_tokens=128,
                            sampler=sampler)

    root = Path(__file__).parent
    source = args.input or root / ("pilot.jsonl" if args.synthetic else "processbench/pilot.jsonl")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if args.synthetic:
        rows = [
            {"id": row["task"], "arm": row["style"], "problem": row["question"],
             "steps": row["response"].splitlines()}
            for row in rows if row["style"] == "neutral" and row["label"] == "incorrect"
        ]
    random.Random(7506).shuffle(rows)
    with args.output.open("a+" if args.resume else "x+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        prompts = {(row["id"], row["arm"]): prompt(row) for row in rows}
        completed = set()
        for line in stream:
            result = json.loads(line)
            key = result["id"], result["arm"]
            if key in completed or prompts.get(key) != result["prompt"]:
                raise ValueError(f"Existing result does not match the inputs: {key}")
            completed.add(key)
        for row in rows:
            key = row["id"], row["arm"]
            if key in completed:
                continue
            question = prompts[key]
            start = perf_counter()
            raw = judge(question)
            elapsed = perf_counter() - start
            try:
                verdict = parse(raw, len(row["steps"]))
            except ValueError:
                verdict = None
            stream.write(json.dumps({"id": row["id"], "arm": row["arm"], "prompt": question,
                                     "raw": raw, "verdict": verdict, "seconds": elapsed}) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
