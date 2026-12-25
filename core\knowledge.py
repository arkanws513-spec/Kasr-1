"""Local source-aware retrieval for text, Markdown, and text-layer PDF files."""
import re
import unicodedata
from pathlib import Path
from threading import RLock
from typing import Dict, List, Optional


class LocalKnowledgeBase:
    SUPPORTED = {".txt", ".md", ".pdf"}

    def __init__(self, root: str = "data/knowledge", chunk_chars: int = 1100, overlap: int = 160,
                 embedding_model: str = ""):
        if chunk_chars < 200 or overlap < 0 or overlap >= chunk_chars:
            raise ValueError("Invalid knowledge chunk size or overlap")
        self.root = Path(root)
        self.chunk_chars = chunk_chars
        self.overlap = overlap
        self._lock = RLock()
        self._chunks: List[Dict[str, str]] = []
        self._indexed_files = 0
        self._last_error = None
        self._embedding_error = None
        self._encoder = None
        self._embeddings = None
        if embedding_model:
            try:
                self._encoder = _LocalE5Encoder(embedding_model)
            except Exception as exc:
                self._embedding_error = f"{type(exc).__name__}: {exc}"
        self.reindex()

    def _read_file(self, path: Path):
        if path.suffix.lower() != ".pdf":
            return [(None, path.read_text(encoding="utf-8", errors="replace"))]
        from pypdf import PdfReader
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    return []
            except Exception:
                return []
        pages = []
        for page_number, page in enumerate(reader.pages[:5000], 1):
            try:
                text = page.extract_text() or ""
            except Exception:
                continue
            if text.strip():
                pages.append((page_number, text))
        return pages

    @staticmethod
    def _terms(text: str):
        text = unicodedata.normalize("NFKC", text).casefold()
        text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
        text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"}))
        return re.findall(r"[\w]+", text, flags=re.UNICODE)

    def _split(self, text: str):
        text = re.sub(r"\s+", " ", text).strip()
        chunks = []
        start = 0
        while start < len(text):
            end = min(len(text), start + self.chunk_chars)
            if end < len(text):
                boundary = text.rfind(" ", start + self.chunk_chars // 2, end)
                if boundary > start:
                    end = boundary
            snippet = text[start:end].strip()
            if snippet:
                chunks.append(snippet)
            if end >= len(text):
                break
            start = max(start + 1, end - self.overlap)
        return chunks

    def reindex(self):
        self.root.mkdir(parents=True, exist_ok=True)
        chunks = []
        indexed = 0
        try:
            for path in sorted(self.root.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in self.SUPPORTED:
                    continue
                try:
                    pages = self._read_file(path)
                except Exception:
                    continue
                file_added = False
                relative = path.relative_to(self.root).as_posix()
                for page_number, text in pages:
                    if not text.strip():
                        continue
                    source = f"{relative}#page={page_number}" if page_number else relative
                    for snippet in self._split(text):
                        terms = self._terms(snippet)
                        if terms:
                            chunks.append({"source": source, "text": snippet, "terms": terms})
                            file_added = True
                indexed += int(file_added)
            embeddings = None
            if self._encoder and chunks:
                try:
                    embeddings = self._encoder.encode([chunk["text"] for chunk in chunks], prefix="passage: ")
                    self._embedding_error = None
                except Exception as exc:
                    self._embedding_error = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._chunks = chunks
                self._indexed_files = indexed
                self._embeddings = embeddings
                self._last_error = None
        except OSError as exc:
            with self._lock:
                self._last_error = str(exc)
            raise
        return {"files": indexed, "chunks": len(chunks)}

    def search(self, query: str, limit: int = 4) -> List[Dict[str, str]]:
        query_terms = set(self._terms(query))
        if not query_terms:
            return []
        with self._lock:
            chunks = list(self._chunks)
            embeddings = self._embeddings
        semantic_scores = None
        if self._encoder is not None and embeddings is not None:
            try:
                semantic_scores = self._encoder.encode([query], prefix="query: ")[0]
                semantic_scores = (embeddings @ semantic_scores).tolist()
            except Exception as exc:
                self._embedding_error = f"{type(exc).__name__}: {exc}"
        scored = []
        lexical_scores = []
        for chunk in chunks:
            terms = chunk["terms"]
            overlap = query_terms.intersection(terms)
            # Favor distinctive multi-term matches and penalize very common words.
            lexical = sum(1.0 + (1.0 / max(1, terms.count(term))) for term in overlap)
            lexical /= len(query_terms) ** 0.5
            lexical_scores.append(lexical)
        max_lexical = max(lexical_scores, default=0.0) or 1.0
        for index, chunk in enumerate(chunks):
            lexical = lexical_scores[index] / max_lexical
            if semantic_scores is not None:
                semantic = float(semantic_scores[index])
                if semantic < 0.35 and lexical == 0:
                    continue
                score = 0.78 * semantic + 0.22 * lexical
            else:
                if lexical == 0:
                    continue
                score = lexical
            scored.append((score, chunk["source"], chunk["text"]))
        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        result = []
        seen = set()
        for score, source, snippet in scored:
            key = (source, snippet)
            if key in seen:
                continue
            seen.add(key)
            result.append({"source": source, "snippet": snippet, "score": round(score, 3)})
            if len(result) >= max(1, min(int(limit), 8)):
                break
        return result

    def status(self):
        with self._lock:
            return {"root": str(self.root), "files": self._indexed_files,
                    "chunks": len(self._chunks), "error": self._last_error,
                    "semantic_search": self._encoder is not None and self._embeddings is not None,
                    "embedding_error": self._embedding_error}


class _LocalE5Encoder:
    """Small local multilingual E5 encoder; all document/query work stays on CPU."""

    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).to("cpu").eval()

    def encode(self, texts, prefix: str):
        results = []
        for start in range(0, len(texts), 16):
            batch = [prefix + text for text in texts[start:start + 16]]
            tokens = self.tokenizer(batch, max_length=512, padding=True, truncation=True,
                                    return_tensors="pt")
            with self.torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
            results.extend(pooled.cpu())
        return self.torch.stack(results) if results else self.torch.empty((0, 384))
