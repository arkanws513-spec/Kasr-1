"""Pluggable chat inference backends for native, local HF, or OpenAI-compatible models."""
import json
import os
import threading
from typing import Dict, List
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OpenAICompatibleBackend:
    """Chat Completions client using only the Python standard library."""

    def __init__(self, base_url: str, model: str, api_key: str, timeout: int = 60, api_mode: str = "chat_completions"):
        if not model or not api_key:
            raise ValueError("KASER_API_MODEL and KASER_API_KEY are required for the API backend")
        if api_mode not in {"chat_completions", "responses"}:
            raise ValueError("KASER_API_MODE must be chat_completions or responses")
        self.api_mode = api_mode
        self.endpoint = base_url.rstrip("/") + ("/responses" if api_mode == "responses" else "/chat/completions")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def generate_chat(self, messages: List[Dict[str, str]], max_new_tokens: int) -> str:
        if self.api_mode == "responses":
            payload_data = {
                "model": self.model,
                "input": [{"role": item["role"], "content": [{
                    "type": "input_text", "text": item["content"]
                }]} for item in messages],
                "max_output_tokens": max_new_tokens,
            }
        else:
            payload_data = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": 0.3,
            }
        payload = json.dumps(payload_data).encode("utf-8")
        request = Request(self.endpoint, data=payload, headers={
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read(1000).decode("utf-8", errors="replace")
            raise RuntimeError(f"Chat provider returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"Chat provider is unreachable: {exc}") from exc
        if self.api_mode == "responses":
            content = body.get("output_text")
            if content is None:
                parts = []
                for item in body.get("output", []):
                    if item.get("type") == "message":
                        parts.extend(part.get("text", "") for part in item.get("content", [])
                                     if part.get("type") == "output_text")
                content = "".join(parts)
        else:
            try:
                content = body["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError("Chat provider returned an unsupported response format") from exc
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str):
            raise RuntimeError("Chat provider returned no text content")
        return content.strip()


class TransformersChatBackend:
    """Local instruction model loaded through Transformers; supports HF weights or GGUF."""

    def __init__(self, model_path: str, gguf_file: str = "", device: str = "auto",
                 context_tokens: int = 8192, adapter_path: str = ""):
        if not model_path:
            raise ValueError("KASER_MODEL_PATH is required for the Transformers backend")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install requirements-local.txt to use the Transformers backend") from exc
        if gguf_file:
            try:
                import gguf  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("GGUF model selected; install the optional gguf package") from exc

        self.torch = torch
        self.lock = threading.Lock()
        common = {"local_files_only": True}
        if gguf_file:
            common["gguf_file"] = gguf_file
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, **common)
        load_args = dict(common)
        resolved_device = device
        if device == "auto" and torch.cuda.is_available():
            load_args.update(device_map="auto", torch_dtype=torch.float16)
        elif device == "cpu" or (device == "auto" and not torch.cuda.is_available()):
            load_args["torch_dtype"] = torch.float32
            resolved_device = "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **load_args)
        if "device_map" not in load_args:
            self.model.to(resolved_device)
        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("KASER_ADAPTER_PATH is set; install peft to load the local adapter") from exc
            self.model = PeftModel.from_pretrained(self.model, adapter_path, local_files_only=True)
        self.model.eval()
        # This backend uses greedy decoding; remove sampling defaults stored in
        # some generation_config.json files to avoid misleading warnings.
        for option in ("temperature", "top_p", "top_k", "typical_p"):
            if hasattr(self.model.generation_config, option):
                setattr(self.model.generation_config, option, None)
        self.context_length = int(getattr(self.model.config, "max_position_embeddings", 4096))
        self.context_tokens = max(256, min(int(context_tokens), self.context_length))
        self.adapter_path = adapter_path

    def generate_chat(self, messages: List[Dict[str, str]], max_new_tokens: int) -> str:
        torch = self.torch
        context_budget = max(256, min(self.context_length - max_new_tokens, self.context_tokens))
        prompt_messages = list(messages)
        thinking = False
        for message in reversed(prompt_messages):
            if message.get("role") == "user":
                if message.get("content", "").lstrip().startswith("/think"):
                    message["content"] = message["content"].lstrip()[6:].lstrip()
                    thinking = True
                break
        system = prompt_messages[:1] if prompt_messages and prompt_messages[0].get("role") == "system" else []
        dialogue = prompt_messages[len(system):]

        def encode(current):
            options = {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_tensors": "pt",
                "return_dict": True,
            }
            try:
                return self.tokenizer.apply_chat_template(current, enable_thinking=thinking, **options)
            except TypeError:
                return self.tokenizer.apply_chat_template(current, **options)

        encoded = encode(system + dialogue)
        while encoded["input_ids"].shape[1] > context_budget and len(dialogue) > 1:
            dialogue.pop(0)
            encoded = encode(system + dialogue)
        if encoded["input_ids"].shape[1] > context_budget:
            # The latest user turn is kept; trim its beginning if it alone exceeds context.
            ids = encoded["input_ids"][:, -context_budget:]
            encoded["input_ids"] = ids
            if "attention_mask" in encoded:
                encoded["attention_mask"] = torch.ones_like(ids)
        device = next(self.model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")}
        with self.lock, torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.12,
                no_repeat_ngram_size=3,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        answer = output[0, encoded["input_ids"].shape[1]:]
        return self.tokenizer.decode(answer, skip_special_tokens=True).strip()


def build_backend(config):
    """Build configured backend and return (backend, status metadata)."""
    name = config.get("backend", "auto").strip().lower()
    if name == "auto":
        # Automatic mode is strictly local. A configured cloud key is never used
        # unless the operator explicitly opts into KASER_BACKEND=api.
        name = "transformers" if config.get("model_path") else "native"
    if name == "api":
        backend = OpenAICompatibleBackend(
            config.get("api_base", "https://api.openai.com/v1"),
            config.get("api_model", ""), config.get("api_key", ""),
            int(config.get("api_timeout", 60)), config.get("api_mode", "chat_completions"),
        )
        return backend, {"backend": name, "model": config.get("api_model"), "api_mode": backend.api_mode}
    if name == "transformers":
        backend = TransformersChatBackend(
            config.get("model_path", ""), config.get("gguf_file", ""),
            config.get("device", "auto"), int(config.get("context_tokens", 8192)),
            config.get("adapter_path", ""),
        )
        return backend, {"backend": name, "model": os.path.basename(config.get("model_path", "")),
                         "context_tokens": backend.context_tokens,
                         "adapter": os.path.basename(config.get("adapter_path", "")) or None}
    if name != "native":
        raise ValueError("KASER_BACKEND must be auto, api, transformers, or native")
    return None, {"backend": "native", "model": "KaserCoreEngine"}
