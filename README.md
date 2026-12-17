# Quantization report card

Every new open-weight model ships with a dozen GGUF quants, and the advice on which one to download is mostly anecdotes and perplexity numbers. Perplexity and KL divergence don't always track what I care about: whether the model still writes working code, gets the math right, calls tools correctly and follows instructions.

So for each notable release I run every common quant through the same harness, on the same llama.cpp build, against the full-precision model, and add a row here.

## Which quant should I download?

Recommended quant per VRAM budget: the smallest file within 1 point of the best quality that fits, leaving 0.5 GB for the desktop, at 8k context. "Quality drops at" is the largest quant that keeps under 95% of full-precision task scores overall, or under 85% on any single suite, since one broken skill (say, tool calling) is what bites in practice. Click a model for the full table.

<!-- report:start -->
| Model | Released | Params | 6 GB | 8 GB | 12 GB | 16 GB | 24 GB | Quality drops at |
|---|---|---|---|---|---|---|---|---|
| [Qwen3.5-4B](reports/qwen3.5-4b.md) | 2026-03-02 | 4B dense | Q4_K_M | Q4_K_M | Q4_K_M | Q4_K_M | Q4_K_M | UD-IQ3_XXS |
<!-- report:end -->

## What I measure

For every quant:

| Column | How |
|---|---|
| VRAM | llama.cpp's own CUDA buffer total (weights + KV cache + compute) at 8k and 32k context, all layers on the GPU |
| tok/s | `llama-bench`, 128-token generation and 512-token prefill, 3 reps |
| KLD, top-1 same | `llama-perplexity --kl-divergence` against the full-precision logits on 40×512 tokens of wikitext-2 |
| Coding | 80 HumanEval problems, generated code executed against the reference tests |
| Math | 120 GSM8K problems, exact final answer |
| Reasoning | 120 BIG-Bench Hard items (boolean expressions, dates, logical deduction, shuffled objects, multistep arithmetic, web of lies) |
| Long ctx | 36 needle retrievals at 4k/8k/16k tokens: four access codes hidden in wikitext, asked for one |
| Tools | 80 BFCL v4 cases (simple + multiple-function), function name and arguments must match |
| Instr. | 80 IFEval prompts, prompt-level strict |

Quality is reported as the % of the full-precision score each quant keeps. I also report **flips**, the share of items whose pass/fail changed vs full precision. Two quants can have the same average while one quietly breaks a different 8% of answers, and flips catch that.

Ground rules:

- Greedy decoding, thinking off, same prompts for every quant. Thinking mode would be more accurate but makes a full ladder take days instead of hours.
- The full-precision reference is the BF16 release converted to F16, since Turing GPUs like the T4 have no BF16 math. Model weights sit well inside F16's range, so the copy is lossless in practice.
- Quants come from one uploader per model (named on the model page), as people actually download them. I don't requantize.
- The subsets are frozen in `data/` with a fixed seed, so numbers stay comparable across models and over time.
- ~100 items per suite means about ±4 points of noise on a single suite. Overall and flips are steadier. Read small gaps as ties.

## Hardware

Everything runs in a Kaggle notebook on an NVIDIA T4 (16 GB, the same Turing generation as an RTX 2060/2070/2080). VRAM numbers carry over to any CUDA card. Speed is the T4's. Consumer cards with more memory bandwidth decode faster, roughly in proportion to bandwidth.

## Adding a model

1. Add `models/<slug>.yaml`: the Hugging Face repo, the full-precision file as `reference`, and the quant files to grade.
2. Commit and push it, then run [`kaggle/run.ipynb`](kaggle/run.ipynb) on Kaggle with `MODEL = "<slug>"` (Save Version → Save & Run All, GPU T4 ×2, internet on). A 4B model takes about three hours.
3. Download `results.zip` from the notebook's output and run:

```
python -m qrc ingest results.zip
```

That unpacks the results and regenerates this README, `reports/<slug>.md` and `results/summary.csv`.

To measure speed on your own GPU instead: `python -m qrc speed <slug>` adds a column for that card.

## Layout

```
models/       one YAML per model
qrc/          harness: llama.cpp wrappers, task suites, report generator
data/         frozen benchmark subsets
results/      raw JSON per quant, per-item outcomes, summary.csv
reports/      generated per-model pages
kaggle/       notebook that runs the whole thing on a free T4
```

Benchmarks: HumanEval (MIT), GSM8K (MIT), BIG-Bench Hard (MIT), IFEval (Apache-2.0), BFCL (Apache-2.0), wikitext-2 (CC BY-SA). Source URLs and commits are pinned in `qrc/data.py`.
