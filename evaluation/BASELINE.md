# Kaser quality baseline

This report was produced with `checkpoints/kaser1_sft_v0.pt` (native KaserCoreEngine, 4 layers, width 256, checkpoint step 1500) on the local NVIDIA GTX 1660 SUPER.

| Case | Reviewer score (0–2) | Observation |
|---|---:|---|
| Arabic explanation | 0 | Output was grammatical-looking fragments without a correct explanation. |
| Instruction following | 0 | It did not produce the requested three useful points. |
| Calculator | 2 | `/calc 145 * 38` returned 5510. |
| Tool sandbox | 2 | Python import expression was rejected with HTTP 400. |
| Uncertainty | 0 | It invented an unrelated answer instead of acknowledging missing live data. |
| Conversation context | 0 | It failed to recall the name from the provided chat history. |
| Retrieval grounding | 0 | With no knowledge files indexed, it invented an answer instead of saying it lacked a source. |

**Baseline average: 0.57 / 2 across 7 cases.** The two calculator checks also passed their deterministic API assertions. This is a small smoke benchmark, not a broad capability evaluation. The result demonstrates that the current from-scratch model is not ready to serve as the conversational engine. Run `evaluation/run_benchmark.py` against a stronger configured backend after each change, then score the same rubric again.
