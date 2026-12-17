# Qwen3.5-4B

Released 2026-03-02 · 4B dense · Apache-2.0 · GGUFs from [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)

**Verdict:** On 6 GB use Q4_K_M; on 8 GB use Q4_K_M; on 12 GB use Q4_K_M; quality drops at UD-IQ3_XXS (coding hit hardest).

[Run provenance and limitations](../results/qwen3.5-4b/README.md)

| Quant | GB | VRAM 8k | VRAM 32k | tok/s Tesla T4 | prefill Tesla T4 | KLD | Top-1 same | Coding | Math | Reasoning | Long ctx | Tools | Instr. | Overall | Worst | Flips |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BF16** | 8.42 | 8.2 GB | 9.0 GB | 28 | 2052 | 0 | 100% | 91 | 91 | 94 | 100 | 96 | 85 | ref | — | — |
| Q8_0 | 4.48 | 4.5 GB | 5.3 GB | 45 | 1757 | 0.003 | 97.5% | 99% | 100% | 100% | 100% | 100% | 101% | 100.0% | Coding 99% | 2.3% |
| Q6_K | 3.53 | 3.7 GB | 4.4 GB | 54 | 1782 | 0.006 | 96.6% | 100% | 102% | 98% | 100% | 100% | 99% | 99.8% | Reasoning 98% | 3.7% |
| Q5_K_M | 3.14 | 3.3 GB | 4.1 GB | 52 | 1646 | 0.008 | 95.4% | 96% | 102% | 97% | 100% | 101% | 97% | 98.9% | Coding 96% | 5.2% |
| UD-Q4_K_XL | 2.91 | 3.1 GB | 3.9 GB | 61 | 1752 | 0.017 | 93.4% | 95% | 98% | 96% | 100% | 101% | 97% | 97.8% | Coding 95% | 6.6% |
| Q4_K_M | 2.74 | 2.9 GB | 3.7 GB | 57 | 1667 | 0.022 | 92.8% | 100% | 101% | 99% | 100% | 101% | 97% | 99.7% | Instr. 97% | 5.2% |
| IQ4_XS | 2.48 | 2.7 GB | 3.4 GB | 70 | 1922 | 0.032 | 91.7% | 96% | 100% | 98% | 100% | 100% | 91% | 97.5% | Instr. 91% | 6.4% |
| Q3_K_M | 2.29 | 2.5 GB | 3.3 GB | 53 | 1536 | 0.075 | 87.0% | 90% | 98% | 99% | 100% | 103% | 96% | 97.6% | Coding 90% | 8.7% |
| UD-IQ3_XXS | 1.95 | 2.2 GB | 3.0 GB | 55 | 1735 | 0.149 | 82.3% | 82% | 94% | 96% | 100% | 87% | 91% | 91.9% | Coding 82% | 13.8% |
| UD-Q2_K_XL | 1.94 | 2.2 GB | 2.9 GB | 53 | 1312 | 0.224 | 79.4% | 77% | 95% | 90% | 100% | 88% | 79% | 88.4% | Coding 77% | 15.9% |
| UD-IQ2_M | 1.76 | 2.0 GB | 2.8 GB | 54 | 1541 | 0.250 | 77.9% | 71% | 91% | 88% | 100% | 83% | 76% | 84.9% | Coding 71% | 19.4% |
| UD-IQ2_XXS | 1.52 | 1.8 GB | 2.6 GB | 56 | 1586 | 0.538 | 68.2% | 23% | 37% | 22% | 100% | 17% | 34% | 38.8% | Tools 17% | 64.3% |

The BF16 row shows raw scores (% correct). Every other row is the % of the BF16 score it keeps. Overall is the mean across suites; Worst is the suite that lost the most. Flips is the share of items whose pass/fail differs from BF16, which shows damage that averages hide. With 36–120 items per suite, gaps under ~5 points on one suite are noise.

Quality measured on Tesla T4 with llama.cpp b13350 (557d16642); KLD over 40×512 tokens of wikitext-2 against BF16. VRAM is llama.cpp's own CUDA buffer total (weights + KV + compute) with every layer on the GPU. \* = didn't fit on that card, so some layers ran on the CPU.
