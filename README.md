# Fused RoPE, RMSNorm and SiLU-Mul Triton Kernels

FlagOS Open Computing Global Challenge (Season 2), Track 1: SGLang operators.

Three Triton kernels tested on a Kaggle Tesla T4. All correctness tests passed.

## Files
- `repo/`: the three kernels and result CSVs
- `notebooke86e8753a6 (2).ipynb`: latest notebook
- `1st-hackathon.ipynb`: earlier RoPE work

## Kernel speedups
| Kernel | float16 | float32 | bfloat16* |
|---|---|---|---|
| RoPE | 1.8-2.6x | 4.0-9.1x | 7.2-14.0x |
| RMSNorm | 0.99-1.09x | 1.21-1.69x | 1.29-2.16x |
| SiLU-and-mul | 0.86-1.00x | 1.03-1.73x | 1.25-2.00x |

float16 and float32: vs torch.compile. *bfloat16: vs eager PyTorch.

## Real model
Qwen2.5-0.5B, float16, batch 8x512. Baseline: uncompiled Hugging Face model.

- RoPE swap: no clear speedup. 0.954x to 1.053x over 5 runs, 99.63% top-1 match.
- RMSNorm swap: 0.961x (single run), 99.61% top-1 match.

## Why there was no speedup
In one profiled forward pass, RMSNorm took 3.7% of GPU time, RoPE 1.7% and
SiLU 0.8% (multiply excluded). Removing all three would give only about 1.07x.

## Limitations
One GPU, one small model, not tested inside SGLang.

## Credits
Uses Triton and PyTorch.
