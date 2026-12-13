# Fused RoPE kernel in Triton

Fused rotary position embedding (RoPE) for q and k in a single Triton launch.
Built for the FlagOS Open Computing Global Challenge (Season 2), Track 1: SGLang operators.

## Results
fp16, D=128, GPU T4. Compared against my earlier two-launch Triton kernel.

| T | old (ms) | fused (ms) | speedup | max diff |
|---|---|---|---|---|
| 1 | 0.0062 | 0.0042 | 1.5x | 0.0000 |
| 64 | 0.0098 | 0.0078 | 1.26x | 0.0000 |
| 1024 | 0.0599 | 0.0573 | 1.05x | 0.0000 |
| 4096 | 0.2492 | 0.2470 | 1.01x | 0.0000 |

Best num_warps: 4 for T < 8, otherwise 1.

## Files
- `1st-hackathon.ipynb`: kernel, correctness check and benchmark.

## Credits
Uses Triton and PyTorch. Targets operators from SGLang.
