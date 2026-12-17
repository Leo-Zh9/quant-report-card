# Qwen3.5-4B run provenance

Source: [quant-report-card runner](https://www.kaggle.com/code/leozh9/quant-report-card-runner), version 4, run `383528104`. The saved run completed successfully in 3h 28m 50s on two Tesla T4 GPUs; both workers exited with code 0.

Original `results.zip`: 1,234,938 bytes. SHA-256:

```text
129992392918a662b7ca9b458e6d6b7e48fb00a7c25ae807d6be890a40c3965e
```

The archive contains the original result JSON, per-item outcomes, CSV, report, and README. It excludes server logs. The generated README, model report, and CSV reproduced the archived copies byte for byte when ingested with repository commit `21e683d5a8a488abf837a16aee7a43528898f85a`, before adding the model report's provenance link.

## Validation

All 12 configured variants have six complete suites: 80 coding, 120 math, 120 reasoning, 36 long-context, 80 tools, and 80 instruction-following cases. The 6,192 recorded outcomes have unique IDs within each suite, match the frozen benchmark IDs, and reproduce every saved aggregate score. No item contains a recorded request error.

All quality and speed records name llama.cpp `b13350 (557d16642)` and Tesla T4. KLD uses 40 chunks of 512 tokens. Every speed record reports all 33 layers offloaded, successful VRAM measurements at both contexts, and positive prefill/decode throughput. CUDA buffer sums match the saved totals within rounding.

The CPU-only [audit notebook](../../kaggle/validate-qwen3.5-4b.ipynb) repeats the archive integrity and result consistency checks on Kaggle. Its [saved successful output](https://www.kaggle.com/code/leozh9/quant-report-card-output-validation?scriptVersionId=383871305) is available to the notebook owner. The repository's six scoring tests also pass.

## Reading the numbers

`BF16` identifies the source file; the evaluated reference is its F16 conversion, as described in the main README. Quantized suite values in the [model report](../../reports/qwen3.5-4b.md) are retained percentages of that reference, not raw accuracy.

Fixed generation budgets are part of this run. There are 490 length-limited responses: 7/516 for the reference, 7/516 for Q4_K_M, and 324/516 for UD-IQ2_XXS. These responses retain their original scored outcomes. The low-bit results therefore measure quality under these output budgets, including repetition or failure to finish.

Every variant passed all 36 needle-retrieval cases. Actual prompt lengths span 3,644–16,875 tokens. This suite has reached a ceiling on this model and should not be read as evidence of equivalent long-document reasoning across quants.
