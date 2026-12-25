# Kaser-1 — from-scratch language-model core

Kaser-1 is a small decoder-only Transformer built from random initialization. It uses a byte-level UTF-8 tokenizer, RMSNorm, RoPE, causal self-attention and SwiGLU. It does not download a pretrained model or call a third-party model API.

## Honest current status

- The model code and training/inference pipeline are implemented.
- A new checkout has no trained weights. Until you train on a substantial, lawful Arabic/English corpus, answers will not be useful and the API intentionally returns HTTP 503 instead of pretending a fixed string is model output.
- The included compact configuration is a development baseline, not GPT-3/Gemini-level capacity. Byte-level tokenization is simple and robust for Arabic/English but less compute-efficient than a trained subword tokenizer.
- Conversation memory stores contextual notes; it does not itself update model weights. Feedback must be exported and used in a later supervised training run.

## Run locally

Python 3.11+ is recommended. Install dependencies:

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Place UTF-8 .txt, .md, or .jsonl training sources under data/raw/. Use public-domain, permissively licensed, or personally authored data; keep source/license notes. Convert them to one corpus:

    python -m training.dataset_prep --input data/raw --output data/corpus.txt

Train from random initialization (this can take a long time on CPU):

    python -m training.train --data data/corpus.txt --steps 3000 --batch-size 8 --block-size 256

The training script periodically saves checkpoints/kaser1.pt, including model configuration and optimizer state. Resume with --resume. Prepare prompt/response examples in JSONL, then run `python -m training.pipeline --corpus data/corpus.txt --conversations data/conversations.jsonl --base-steps 3000 --sft-steps 1000` to execute both stages in order. The pipeline stops if either stage fails. See training/SFT_GUIDE.md for data formats and resume instructions. More data and longer training are necessary for coherent dialogue; lower training loss alone does not prove conversational quality.

Start the inference service after a checkpoint exists:

    uvicorn inference.server:app --host 0.0.0.0 --port 8000

Check GET /api/status, then send POST /api/chat with JSON containing messages, e.g. {"messages":[{"role":"user","content":"اشرح الجاذبية ببساطة"}]}. If KASER_ACCESS_TOKEN is set, send Authorization: Bearer <token>; otherwise local development does not require an access token. Never commit production secrets.

## Stronger chat backends

The API can use the original Kaser model, a local Transformers instruction model, or an optional OpenAI-compatible chat endpoint. `KASER_BACKEND=auto` stays local: it chooses the configured local model, or Kaser's own checkpoint. A cloud endpoint is used only with the explicit `KASER_BACKEND=api` setting. Set these environment variables in the host (the example file is documentation; the server does not load `.env` automatically):

- `KASER_BACKEND=auto|native|transformers|api`
- For optional `api`: set `KASER_BACKEND=api`, `KASER_API_BASE`, `KASER_API_MODEL`, and `KASER_API_KEY`. These settings are not needed for local inference.
- For `transformers`: install `requirements-local.txt`, then set `KASER_MODEL_PATH` to a local model directory. For GGUF, also set `KASER_GGUF_FILE` to its filename. Set `KASER_DEVICE=auto` to use a detected GPU.

The earlier workspace includes a quantized Qwen2.5-0.5B-Instruct GGUF checkpoint (Apache-2.0) at `work/hf-models/qwen2.5-0.5b-instruct`. The server discovers this local file when it is in an ancestor `hf-models/` folder. To use a model stored elsewhere, set `KASER_MODEL_PATH` to its directory and `KASER_GGUF_FILE` to the file name, then run with `KASER_BACKEND=transformers`. Install the optional runtime with `python -m pip install -r requirements-local.txt`. This small model is a local prototype, not a frontier-level model. You can run it without a provider key or per-call API limit; actual speed and availability depend on the machine's memory, compute, and power.

On Windows, start Kaser locally from the project folder with:

    $env:KASER_BACKEND='auto'
    .\.venv\Scripts\python.exe -m uvicorn inference.server:app --host 127.0.0.1 --port 8000

`auto` never calls a hosted provider. If the local Qwen file is not discoverable, the service uses the native Kaser checkpoint instead.

The project also adds a shortcut named **Kaser Local Assistant** to the current Windows user's Startup folder. It starts the local server at sign-in and avoids starting a duplicate if the service is already responding. To use it now, open [http://127.0.0.1:8000](http://127.0.0.1:8000). The service listens on loopback only. Close the current server process to stop it for this session; remove the Startup shortcut to prevent it from starting at future sign-ins.

## Local knowledge, tools, and evaluation

- Add owned or licensed `.txt`/`.md` files beneath `data/knowledge/`. The server indexes them at startup; refresh with `POST /api/knowledge/reindex`. Search with `GET /api/knowledge/search?q=...`. Responses include the retrieved source names.
- Use `/calc 145 * 38` in a user message for exact arithmetic. The parser permits arithmetic AST nodes only; it cannot execute Python, shell commands, or imports.
- Run the chat quality benchmark after starting the server: `python evaluation/run_benchmark.py --out evaluation/report.jsonl`. It checks calculator behavior and records Arabic instruction-following, uncertainty, context, and retrieval cases for human scoring from 0 to 2.
- Protect any non-local deployment with `KASER_ACCESS_TOKEN`, restrict `CORS_ORIGINS`, and keep API credentials in the hosting provider's secret store.

## Model layout

- core/config.py: explicit model configuration
- core/tokenizer.py: dependency-free byte tokenizer (IDs 0–258)
- model/architecture.py: causal Transformer, RoPE and SwiGLU
- core/memory.py and core/kernel.py: persistent episodic memory and response orchestration
- training/: corpus preparation, next-token training and held-out loss evaluation
- inference/server.py: FastAPI service for local checkpoint inference

## Core reliability

- Model configurations reject invalid dimensions, dropout values, and RoPE-incompatible head sizes before allocating the network.
- Generation accepts a configurable EOS token (ID 2 by default) and stops once every sequence in the batch has ended.
- Checkpoints are loaded with PyTorch's restricted `weights_only` loader and their structure is checked before use.
- Episodic memory writes use atomic file replacement, validate persisted records, normalize common Arabic spelling differences, and rank only memories related to the current query.
- Feedback buffer writes are protected against concurrent requests within one API process.
- The chat kernel asks for concise, grounded answers and reuses an explicitly requested form of address from the active conversation; exact name recall is handled locally so it does not depend on the small model's recall.
- The Windows sign-in launcher uses `python.exe` with hidden-window log redirection because Uvicorn's formatter requires a real stdout stream; `pythonw.exe` can fail during startup.
- Explicitly requested names and accepted feedback are kept in local memory by `user_id`; the default is `local-user`. `DELETE /api/memory/{user_id}` removes that user's saved memories, queued corrections, and prepared examples. It cannot remove data already learned into trained weights.
- Corrected answers submitted to `POST /api/feedback` are durably queued in `data/feedback_inbox.jsonl`. After reviewing them, `POST /api/export-feedback` writes a training snapshot to `data/feedback_buffer.jsonl`; then run `python -m training.prepare_feedback_sft` to prepare adapter examples. Generated answers are not automatically treated as correct training targets.
- Feedback collection does not change weights during a chat. Fine-tune a separate candidate and evaluate it before selecting it for inference.

These changes improve runtime reliability and safety; they do not increase the model's learned knowledge or substitute for licensed training data, compute, and held-out evaluation.

## Important deployment note

The static frontend on Vercel and the PyTorch model server are separate workloads. Vercel static hosting alone does not provide persistent GPU memory or a durable PyTorch model process. Run this API on a Python-capable host with enough RAM/CPU (or GPU), persist checkpoints/ and data/, then configure the frontend API base URL. Do not put model weights or private keys in the public public/ directory.
