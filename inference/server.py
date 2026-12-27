"""Kaser chat API with pluggable inference, local retrieval, and safe tools."""
import json
import os
import secrets
from pathlib import Path
from typing import Any, List, Literal, Optional

import torch
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.kernel import KaserAdaptiveKernel
from core.knowledge import LocalKnowledgeBase
from core.tokenizer import KaserTokenizer
from core.tools import calculate
from kasr.engine.runner import Runner as SkillRunner
from kasr.engine.orchestrator import SkillOrchestrator
from kasr.evaluation.verifier import verify_cases
from kasr.skills.catalog import catalog_payload, format_skill_catalog, seed_builtin_skills
from kasr.skills.registry import SkillRegistry
from inference.backends import build_backend
from model.checkpoint import load_checkpoint

app = FastAPI(title="KASR-1 Unified Intelligence Engine", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Filename"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = os.getenv("KASER_CHECKPOINT", "checkpoints/kaser1_sft_v0.pt")
ACCESS_TOKEN = os.getenv("KASER_ACCESS_TOKEN", "").strip()
SKILL_DB_PATH = os.getenv("KASR_DB_PATH", "data/kasr-skills.db")
skill_registry = SkillRegistry(SKILL_DB_PATH)
skill_runner = SkillRunner()
seed_builtin_skills(skill_registry)
skill_orchestrator = SkillOrchestrator(skill_registry, skill_runner)
knowledge = LocalKnowledgeBase(
    os.getenv("KASER_KNOWLEDGE_DIR", "data/knowledge"),
    embedding_model=os.getenv("KASER_EMBEDDING_MODEL", ""),
)
model = None
kernel = None
load_error = None
backend_info = {"backend": os.getenv("KASER_BACKEND", "auto"), "model": None}


def load_model():
    global model, kernel, load_error, backend_info
    configured_model_path = os.getenv("KASER_MODEL_PATH", "")
    configured_gguf = os.getenv("KASER_GGUF_FILE", "")
    if not configured_model_path:
        discovered = _discover_local_gguf()
        if discovered:
            configured_model_path, configured_gguf = discovered
    config = {
        "backend": os.getenv("KASER_BACKEND", "auto"),
        "api_base": os.getenv("KASER_API_BASE", "https://api.openai.com/v1"),
        "api_model": os.getenv("KASER_API_MODEL", ""),
        "api_key": os.getenv("KASER_API_KEY", ""),
        "api_mode": os.getenv("KASER_API_MODE", "chat_completions"),
        "api_timeout": os.getenv("KASER_API_TIMEOUT", "60"),
        "model_path": configured_model_path,
        "gguf_file": configured_gguf,
        "device": os.getenv("KASER_DEVICE", "auto"),
        "context_tokens": os.getenv("KASER_CONTEXT_TOKENS", "8192"),
        "adapter_path": os.getenv("KASER_ADAPTER_PATH", ""),
    }
    try:
        backend, backend_info = build_backend(config)
        if backend is None:
            model, backend_info = _load_native_model(backend_info)
        else:
            model = backend
        kernel = KaserAdaptiveKernel(model, KaserTokenizer(), DEVICE)
        load_error = None
    except Exception as exc:
        if config["backend"].strip().lower() == "auto" and Path(CHECKPOINT).is_file():
            try:
                model, backend_info = _load_native_model({"backend": "native", "fallback": True})
                backend_info["fallback_error"] = f"{type(exc).__name__}: {exc}"
                kernel = KaserAdaptiveKernel(model, KaserTokenizer(), DEVICE)
                load_error = None
            except Exception as fallback_exc:
                model = kernel = None
                load_error = f"Backend error: {exc}; native fallback error: {fallback_exc}"
        else:
            model = kernel = None
            load_error = f"{type(exc).__name__}: {exc}"


def _load_native_model(info):
    if not Path(CHECKPOINT).is_file():
        raise FileNotFoundError(f"No trained checkpoint found at {CHECKPOINT}; configure another backend.")
    loaded, meta = load_checkpoint(CHECKPOINT, device=DEVICE)
    loaded.eval()
    info.update(checkpoint_step=meta.get("step"), checkpoint=CHECKPOINT)
    return loaded, info


def _discover_local_gguf():
    """Prefer the newer local Qwen model; keep the smaller model as fallback."""
    repo_root = Path(__file__).resolve().parents[1]
    model_paths = (Path("qwen3-4b-instruct"), Path("qwen2.5-0.5b-instruct"))
    for model_rel in model_paths:
        for anchor in (repo_root, *repo_root.parents):
            for folder in (anchor / "models" / model_rel, anchor / "hf-models" / model_rel):
                files = sorted(folder.glob("*.gguf")) if folder.is_dir() else []
                if files:
                    return str(folder), files[0].name
    return "", ""


load_model()


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    messages: List[Message] = Field(min_length=1, max_length=60)
    user_id: str = Field(default="local-user", min_length=1, max_length=120)
    max_tokens: int = Field(default=512, ge=1, le=1024)


class SkillRunRequest(BaseModel):
    skill_name: str = Field(min_length=1, max_length=80)
    input: Any


class SkillPlanRequest(BaseModel):
    task: str = Field(min_length=1, max_length=1000)


class SkillWorkflowRequest(BaseModel):
    task: str = Field(min_length=1, max_length=1000)
    input: Any = ""
    skill_names: Optional[List[str]] = Field(default=None, max_length=8)
    expected_output: Any = None


class SkillVerifyRequest(BaseModel):
    skill_name: str = Field(min_length=1, max_length=80)
    cases: List[dict] = Field(min_length=1, max_length=100)


class SkillCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    action: str = Field(min_length=1, max_length=60)
    description: str = Field(default="", max_length=500)


class FeedbackRequest(BaseModel):
    user_id: str = Field(default="local-user", min_length=1, max_length=120)
    prompt: str = Field(min_length=1, max_length=12000)
    is_positive: bool = False
    corrected_text: Optional[str] = Field(default=None, max_length=12000)


def check_access(authorization):
    if ACCESS_TOKEN and not secrets.compare_digest(
        (authorization or "").removeprefix("Bearer ").strip(), ACCESS_TOKEN
    ):
        raise HTTPException(status_code=401, detail="Access token is invalid.")


@app.get("/api/status")
@app.get("/status")
def status():
    return {
        "service": "kasr-1-unified",
        "skill_count": len(skill_registry.list()),
        "skills_enabled": True,
        "model_loaded": model is not None,
        "trained_weights_available": model is not None,
        "access_token_required": bool(ACCESS_TOKEN),
        "access_token_configured": bool(ACCESS_TOKEN),
        "device": DEVICE,
        "backend": backend_info,
        "knowledge": knowledge.status(),
        "detail": load_error,
    }


@app.post("/api/chat")
@app.post("/chat")
def chat(body: ChatRequest, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    recent = [m.model_dump() for m in body.messages if m.content.strip()][-30:]
    if not recent or not any(m["role"] == "user" for m in recent):
        raise HTTPException(status_code=422, detail="At least one non-empty user message is required.")

    last_user = next(m["content"].strip() for m in reversed(recent) if m["role"] == "user")
    if last_user.strip().lower() == "/skills":
        return {"response": format_skill_catalog(skill_registry.list()), "status": "success", "tool": "skill_catalog", "sources": []}
    if last_user.lower().startswith("/skill "):
        parts = last_user.split(maxsplit=2)
        if len(parts) < 3:
            raise HTTPException(status_code=400, detail="استخدم الصيغة: /skill اسم-المهارة المدخلات")
        skill = skill_registry.get(parts[1])
        if skill is None:
            raise HTTPException(status_code=404, detail="المهارة غير موجودة. اكتب /skills لعرض المهارات.")
        result = skill_runner.run(skill, parts[2])
        return {"response": json.dumps(result, ensure_ascii=False, indent=2), "status": result["status"], "tool": skill.name, "sources": []}
    if last_user.lower().startswith("/task "):
        command = last_user[6:].strip()
        if "::" in command:
            task_text, input_text = command.split("::", 1)
            task_text, input_text = task_text.strip(), input_text.strip()
        else:
            task_text, input_text = command, ""
        result = skill_orchestrator.run(task_text, input_text)
        return {
            "response": json.dumps(result, ensure_ascii=False, indent=2),
            "status": result["status"],
            "tool": "skill_orchestrator",
            "sources": [],
        }
    if last_user.lower().startswith("/calc"):
        expression = last_user[5:].strip().lstrip(":").strip()
        try:
            result = calculate(expression)
        except (ValueError, SyntaxError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "صيغة العملية غير صحيحة"
            raise HTTPException(status_code=400, detail=message) from exc
        return {"response": f"الناتج: {result}", "status": "success", "tool": "calculator", "sources": []}

    if kernel is None:
        raise HTTPException(status_code=503, detail=load_error or "Inference backend is not loaded.")

    hits = knowledge.search(last_user)
    normalized_query = last_user.casefold()
    asks_local_only = any(term in normalized_query for term in ("ملفات محلية", "الملفات المحلية", "local files")) \
        and any(term in normalized_query for term in ("فقط", "اعتمادًا", "اعتمادا", "استنادًا", "استنادا", "only"))
    if asks_local_only and not hits:
        return {
            "response": "لا توجد ملفات محلية مفهرسة تحتوي على معلومات كافية للإجابة. أضف ملفًا إلى مجلد المعرفة ثم أعد الفهرسة.",
            "sources": [], "status": "no_retrieved_sources", "latency_ms": 0,
        }
    system_messages = [m for m in recent if m["role"] == "system"]
    conversation = [m for m in recent if m["role"] != "system"]
    messages = system_messages[-1:] + conversation
    prompt = "\n".join(f"<{m['role']}>{m['content']}" for m in conversation[-30:])
    try:
        return kernel.generate_adaptive_response(
            body.user_id, prompt, body.max_tokens, messages=messages, knowledge_hits=hits
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/knowledge/reindex")
def reindex_knowledge(authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    try:
        return {"status": "indexed", **knowledge.reindex()}
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not index knowledge files: {exc}") from exc


@app.post("/api/knowledge/upload")
async def upload_knowledge(request: Request, filename: str = Header(default="", alias="X-Filename"),
                           authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if (not name or name in {".", ".."} or ":" in name
            or any(ord(char) < 32 for char in name)):
        raise HTTPException(status_code=400, detail="اسم الملف غير صالح.")
    suffix = Path(name).suffix.lower()
    if suffix not in LocalKnowledgeBase.SUPPORTED:
        raise HTTPException(status_code=415, detail="الصيغ المدعومة: TXT وMD وPDF.")
    content = await request.body()
    if not content or len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="حجم الملف يجب أن يكون بين 1 بايت و25 ميغابايت.")
    knowledge.root.mkdir(parents=True, exist_ok=True)
    target = knowledge.root / name
    if target.exists():
        raise HTTPException(status_code=409, detail="يوجد ملف بهذا الاسم؛ غيّر اسمه قبل الرفع.")
    temp_path = knowledge.root / f".{secrets.token_hex(12)}.upload"
    try:
        with temp_path.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
        result = knowledge.reindex()
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"تعذر فهرسة الملف: {exc}") from exc
    return {"status": "indexed", "filename": name, **result}


@app.get("/api/knowledge/search")
def search_knowledge(q: str, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    return {"results": knowledge.search(q)}


@app.post("/api/feedback")
def feedback(body: FeedbackRequest, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    if kernel is None:
        raise HTTPException(status_code=503, detail=load_error or "Inference backend is not loaded")
    kernel.learn_from_feedback(body.user_id, body.prompt, body.is_positive, body.corrected_text)
    return {"status": "saved", "note": "Feedback is stored; model weights change only during a training run."}


@app.post("/api/export-feedback")
def export_feedback(authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    if kernel is None:
        raise HTTPException(status_code=503, detail=load_error or "Inference backend is not loaded")
    return {"exported": kernel.export_buffer_for_offline_finetuning()}


@app.delete("/api/memory/{user_id}")
def forget_memory(user_id: str, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    if kernel is None:
        raise HTTPException(status_code=503, detail=load_error or "Inference backend is not loaded")
    return {"forgotten": kernel.forget_user_data(user_id)}


@app.get("/api/skills")
def list_skills(authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    return {"skills": [{"name": item.name, "version": item.version, "action": item.action, "description": item.description} for item in skill_registry.list()]}

@app.get("/api/skills/catalog")
def get_skill_catalog(authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    return {"categories": sorted({item["category"] for item in catalog_payload()}), "skills": catalog_payload()}

@app.post("/api/skills/run")
@app.post("/api/run")
def run_skill(body: SkillRunRequest, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    if len(json.dumps(body.input, ensure_ascii=False)) > 1_000_000:
        raise HTTPException(status_code=413, detail="Skill input exceeds the 1 MB limit.")
    skill = skill_registry.get(body.skill_name)
    if skill is None:
        raise HTTPException(status_code=404, detail="Skill not found")
    return skill_runner.run(skill, body.input)

@app.post("/api/skills/plan")
def plan_skills(body: SkillPlanRequest, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    return skill_orchestrator.plan(body.task)


@app.post("/api/skills/workflow")
def run_skill_workflow(body: SkillWorkflowRequest, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    payload = {"input": body.input, "expected_output": body.expected_output}
    if len(json.dumps(payload, ensure_ascii=False, default=str)) > 1_000_000:
        raise HTTPException(status_code=413, detail="Workflow payload exceeds the 1 MB limit.")
    return skill_orchestrator.run(
        body.task, body.input, skill_names=body.skill_names, expected_output=body.expected_output
    )


@app.post("/api/skills/verify")
@app.post("/api/verify")
def verify_skill(body: SkillVerifyRequest, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    if len(json.dumps(body.cases, ensure_ascii=False)) > 1_000_000:
        raise HTTPException(status_code=413, detail="Verification payload exceeds the 1 MB limit.")
    skill = skill_registry.get(body.skill_name)
    if skill is None:
        raise HTTPException(status_code=404, detail="Skill not found")
    result = verify_cases(skill_runner, skill, body.cases)
    return {"status": result.status, "passed": result.passed, "total": result.total, "details": list(result.details)}

@app.post("/api/skills")
def create_skill(body: SkillCreateRequest, authorization: Optional[str] = Header(default=None)):
    check_access(authorization)
    if os.getenv("KASR_ENABLE_SKILL_WRITES", "false").lower() not in {"1", "true", "yes"}:
        raise HTTPException(status_code=403, detail="Skill creation is disabled; enable it only on a protected local service.")
    try:
        skill = skill_registry.add(body.name, body.action, description=body.description)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"name": skill.name, "version": skill.version, "action": skill.action, "description": skill.description}

app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "public", html=True), name="public")
