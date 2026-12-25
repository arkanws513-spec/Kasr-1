# KASR-1 / Kaser-1

This repository now contains two cooperating parts:

- **KASR skill engine**: the existing local-first, deterministic skill registry with version history and expected-output verification. It runs only allowlisted transformations and does not execute user-provided code.
- **Kaser conversation engine**: an experimental, local Python language-model service with conversation memory, reviewed feedback collection, local document retrieval, calculator support, and training utilities.

The conversation engine is still a small prototype. It is not equivalent to GPT or Claude. A clean checkout contains no trained model weights, and a newly initialized Kaser model needs substantial lawful training data and compute before it can answer well. Local Qwen weights are optional and must be downloaded separately. No external API key is needed for the local path.

## Run the existing skill engine

Python 3.10+:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -e '.[test]'
uvicorn kasr.api.main:app --reload --port 8000
```

Open http://127.0.0.1:8000 for the skill UI. The API includes `GET /api/health`, `GET /api/skills`, and `POST /api/run`, `/api/verify`, and `/api/skills`. Skill writes are disabled unless `KASR_ENABLE_WRITES=true`; do not enable writes on an exposed deployment without authentication and data isolation.

The Vercel entry point remains `api/index.py` and serves the existing `web/` interface. It does not load the local language model.

## Run the local conversation engine

Install the local inference dependencies from the repository root:

```powershell
python -m pip install -r requirements-local.txt
$env:KASER_BACKEND = "auto"
python -m uvicorn inference.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Only run one of the two servers on port 8000 at a time. Use another port if both should run simultaneously.

`KASER_BACKEND=auto` stays local and never calls a hosted provider. It uses a configured local instruction model when present, then falls back to Kaser's own checkpoint. If neither trained weights nor a model are available, chat returns a clear unavailable response instead of fabricating model output. For an optional OpenAI-compatible provider, explicitly select `KASER_BACKEND=api` and configure its endpoint and key; that mode is disabled by default and is not needed locally.

For an optional Transformers or GGUF backend, install `requirements-transformers.txt`, set `KASER_MODEL_PATH` to the model directory, and set `KASER_GGUF_FILE` for a GGUF model. The repository does not include model weights. Use `python scripts/download_local_models.py` to fetch the documented open model files when network access is available. The repository workflow downloads the Qwen3-4B Q4_K_M GGUF from Qwen's public model repository, splits it into GitHub Release assets under the per-file limit, and publishes checksums. The assets are published in the [Qwen3 4B GitHub Release](https://github.com/arkanws513-spec/Kasr-1/releases/tag/kaser-qwen3-4b-q4-k-m). The download script fetches the release parts, verifies them, and rebuilds the GGUF locally. The Q4 file is about 2.5 GB on disk; a GTX 1660 with 6 GB VRAM may need CPU/RAM offload, so speed and successful GPU placement depend on available memory. Model capacity, response quality, speed, and availability depend on your hardware and the weights you install.

## Kaser learning and memory

- Conversation context is sent to the model with a bounded history. Saved user preferences and reviewed feedback live in local data files.
- Feedback is queued for review. It does not automatically become training data or change weights during a conversation.
- Use `POST /api/export-feedback` and `python -m training.prepare_feedback_sft` to prepare reviewed corrections. Train a separate candidate and evaluate it before deployment.
- Training starts from the included small architecture unless you explicitly choose a local pretrained model. Read `training/SFT_GUIDE.md` before running training.
- Local documents can be indexed for retrieval. Only add content you own or are licensed to use.

Useful endpoints on the conversation server include `GET /api/status`, `POST /api/chat`, `GET /api/knowledge/search`, and the feedback endpoints. See the server code and model settings for the exact request formats.

## Development checks

Install test and local model dependencies, then run:

```bash
python -m pip install -e '.[test]'
python -m pip install -r requirements-local.txt
python -m compileall -q kasr core model inference training
python -m pytest -q
```

The GitHub Actions workflow runs the same checks. The optional Transformers runtime is separate so the main Vercel package does not need to install large model libraries.

## Deployment and privacy

- The local conversation service is intended to run on the user's machine or a Python host with enough memory. Vercel static/Python functions do not keep a local GPU model process alive.
- Do not commit model weights, user memory, feedback inboxes, private datasets, API keys, or production secrets.
- Keep `KASER_BACKEND=auto` for keyless local inference. Restrict CORS and configure `KASER_ACCESS_TOKEN` before exposing the conversation API outside localhost.
- The hosted `web/` skill interface and the local conversation UI are separate entry points. The project does not silently route local conversations to a third-party provider.

