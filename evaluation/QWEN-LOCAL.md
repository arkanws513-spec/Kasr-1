# Local Qwen benchmark

## Setup

- Model: Qwen2.5-0.5B-Instruct Q4_K_M GGUF, Apache-2.0
- Runtime: Transformers, local GGUF conversion, NVIDIA GTX 1660 SUPER (6 GB VRAM)
- No API key or hosted inference call was used.

## Result

The same 7-case benchmark scored **9/14, averaging 1.29/2**. The previous native Kaser checkpoint scored **4/14, averaging 0.57/2**.

Qwen gave three relevant points, recalled no unsupported live result, used the safe calculator, and correctly reported missing local documents. It still failed the weather/climate explanation and conversation-name recall, and some Arabic responses need editing. This is a substantial improvement over Kaser's own checkpoint, but it does not approach a frontier assistant. See `qwen-local-report.jsonl` for the complete outputs.

The larger official Qwen2.5-1.5B-Instruct GGUF (Q4_K_M, 1.12 GB) was considered for a local upgrade. The Hub metadata and license were available, but the file transfer was reset repeatedly, so it was not downloaded. The running model remains fully local and does not require external credentials. On the 6 GB GPU, context length and generation speed are bounded by available memory and compute.
