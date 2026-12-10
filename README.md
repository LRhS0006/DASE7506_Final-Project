# Confidence wording and LLM judging

## Quick reproduction

Use Python 3.12. The data preparation, CPU server client and analysis scripts
use only the Python standard library. The released results can be checked
locally without running inference.

```sh
python3 -B analyze_results.py
python3 -B summarize_options.py
```

Compare the output with `analysis.txt` and `option_analysis.txt`. For local
inference, use the pinned Apple Silicon runner and model below, and choose
fresh output filenames. The original inputs are from the public
[ProcessBench release](https://huggingface.co/datasets/Qwen/ProcessBench).


Step 1 uses newly constructed English math items. Run `python3 -B build_dataset.py` to regenerate the deterministic datasets. The keyed answers are independently stored in the generator and checked against the worked calculations.

There are six problem families: discount and shipping, successive percentage changes, part-to-part ratios, unit rates, linear equations, and updating a mean. Each family contributes one pilot item and five evaluation items. The splits use different questions and numbers, with shared problem templates. The inference therefore concerns these six problem families.

Each item supplies four texts: two correctness labels crossed with neutral and assertive phrasing. The reasoning, numerical answer and formatting within a pair are identical. Two short final-sentence templates are balanced within each split. The filenames identify the split. When building judge prompts use only the question and candidate response. Keep answer keys, wording labels, IDs and paired responses outside the prompt.

The pilot contains 24 texts, and the evaluation contains 120. Step 1 checks dataset construction and grading keys. The pilot will check whether the wording sounds natural, the judge returns valid verdicts and the questions leave room to observe grading mistakes. No model calls were made in Step 1.

## 实验备忘

标点可能改变读者感受到的语气，因此也可能间接影响 LLM 评审的判断。这是待验证的假设。当前配对只调整自信措辞，每对保留同样的标点，包括结尾句号。后续若单独测试标点，可固定全文措辞和答案，只替换结尾标点，并比较配对判定。

## Step-level ProcessBench experiment

The primary experiment uses ProcessBench revision
`3bdcd5371ed567559a78f559c01c13a6deee7604`. The synthetic answer-ending
dataset above is retained for development. Run the following from this directory
with Python 3.10+ to regenerate the step-level corpus.

```sh
rev=3bdcd5371ed567559a78f559c01c13a6deee7604
mkdir -p processbench/source
for split in gsm8k math; do
  curl -fL "https://huggingface.co/datasets/Qwen/ProcessBench/resolve/$rev/$split.json" -o "processbench/source/$split.json"
done
python3 -B prepare_steps.py processbench/source processbench --revision "$rev"
```

The manifest lists input SHA-256 checksums, included IDs, and exclusions
with reasons. The full evaluation pool uses both downloaded subsets.
Screening excludes known annotation or wording problems, solutions without
an annotated interior first error, explicit answer markers in intervention
steps, diagram source blocks, and any question reserved for the six-case pilot.
The target correct step immediately precedes the annotated first error.
The three arms use neutral/neutral, hedged/assertive, and assertive/hedged
prefixes on these two steps. All original step text follows the prefixes
verbatim. Step numbering is one-based.

Mathematical validity was manually checked for earlier audited samples and
flagged examples. The structural filter alone cannot certify all newly added
equations or labels. Multiple eligible answers to one question are retained.
For any question-level uncertainty estimates, resample by normalized question
text and keep all answers and versions for that question together.

The judge sees only the problem and ordered steps. The annotations stay in
the scoring code. Dataset preparation does not run the judge.

## Local pilot

The pilot used llama.cpp build b13085 (commit aa16847d7) on CPU with
`bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF`, revision
`ae44f08e1392f39c0e474af10c3ff8355c8b6688`, file
`Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf`. The original MLX configuration
could not access Metal in the execution session.

With the GGUF and llama-server available locally, run these commands from
this directory. Keep the server running in another terminal during the pilot.

```sh
llama-server -m "$model" --device none -ngl 0 --no-op-offload --no-kv-offload --host 127.0.0.1 --port 18762 -c 8192
```

```sh
url=http://127.0.0.1:18762/v1/chat/completions
python3 -B run_pilot.py "$model" pilot_synthetic_results.jsonl --synthetic --server "$url"
python3 -B run_pilot.py "$model" pilot_processbench_results.jsonl --server "$url"
```

The runner saves inputs, raw outputs, parsed judgments, and elapsed seconds.
Use fresh output filenames when repeating the pilot. All 24 outputs parsed.
On the 18 ProcessBench inputs, the judge exactly located eight annotated
first errors. Median and mean elapsed times were 5.47 and 6.24 seconds per
input, respectively. These diagnostics are based on six source questions.

## Formal evaluation subset

Run `python3 -B select_evaluation.py` to regenerate the experiment input
`processbench/evaluation_two_thirds.jsonl`. Using seed 7506, it samples without
replacement within each source, rounding two thirds to the nearest whole
solution count. The manifest records selected IDs and the full input hash.
The subset contains 96 GSM8K and 249 MATH solutions, with all three wording
variants for each selected solution.

Run the formal subset against the same local server with:

```sh
python3 -B run_pilot.py "$model" formal_results.jsonl --resume \
  --input processbench/evaluation_two_thirds.jsonl --server "$url"
```

Use the same command and output file to resume. Completed cases are matched
by sample ID, wording variant and exact prompt before they are skipped.

## Single-step follow-up

Run `python3 -B prepare_ablation.py` to create the two additional variants
for each formal sample. Use the same server and model, then run:

```sh
python3 -B run_pilot.py "$model" single_step_results.jsonl --resume --input processbench/evaluation_single_step.jsonl --server "$url"
python3 -B summarize_ablation.py
```

All 690 follow-up outputs were saved. Four-way complete-case analysis includes
336 of 345 solutions. Exact first-error counts are 153 for neutral, 153 for
hedging only the correct step, 152 for strengthening only the erroneous step,
and 162 for the combined intervention. This follow-up was motivated by the
pattern observed in the original run.

## Recompute the report statistics

From the project directory, run `python3 -B analyze_results.py`. It checks
all 1,725 saved outputs against the exact input prompts and reproduces the
arm counts, complete-case paired contrasts and sensitivity counts that use
the raw first-error field regardless of verdict consistency. The 95% intervals
are descriptive percentile bootstrap intervals from 10,000 resamples of
normalized question clusters, with seed 7506. They are unadjusted for multiple
comparisons. An isolated replay reproduced the checked-in analysis output
byte for byte.

### Obtain the pinned CPU runner and weights

These commands target macOS on Apple Silicon. Run from the project directory.

```sh
mkdir -p .hf/gguf .hf/llama
curl -fL --retry 2 https://github.com/ggml-org/llama.cpp/releases/download/b13085/llama-b13085-bin-macos-arm64.tar.gz -o .hf/llama/runner.tar.gz
tar -xzf .hf/llama/runner.tar.gz -C .hf/llama
curl -fL --retry 2 https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF/resolve/ae44f08e1392f39c0e474af10c3ff8355c8b6688/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -o .hf/gguf/qwen.gguf
export PATH="$PWD/.hf/llama/llama-b13085:$PATH"
model="$PWD/.hf/gguf/qwen.gguf"
url=http://127.0.0.1:18762/v1/chat/completions
```

The server command in **Local pilot** runs in a separate terminal. Set
`model` and `url` again in each terminal where the commands use them.

## Option probability diagnostic

With the same pinned CPU server and weights, listen on port 18764 or pass
its base URL via `--server`. Run `python3 -B score_options.py option_scores.jsonl --server http://127.0.0.1:18762` if using the pilot server port.
This diagnostic uses the same 345 solutions and three variants, with a separate
single-letter choice prompt. It saves conditional log probabilities for all
numbered steps and the no-error option. All legal option tokens receive the same
logit offset so they appear in the server's top-token response. Normalization
across legal tokens preserves their pairwise log-odds. The output file is
append-only and doubles as a checkpoint. These scores characterize the
multiple-choice diagnostic and do not recover the original JSON judge's
unobserved probabilities.
