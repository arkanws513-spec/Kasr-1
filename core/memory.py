"""Bounded, persistent episodic memory."""
import json, os, re, tempfile, time
from threading import RLock
from pathlib import Path
from typing import Any, Dict, List

class DynamicEpisodicMemory:
    def __init__(self, capacity: int = 1000, path: str = "data/memory.jsonl"):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self.memory_store: List[Dict[str, Any]] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines()[-self.capacity:]:
                try:
                    item = json.loads(line)
                    if (isinstance(item, dict) and isinstance(item.get("user_id"), str)
                            and isinstance(item.get("pattern"), str)):
                        item["score"] = max(0.0, min(1.0, float(item.get("score", 0))))
                        item["timestamp"] = float(item.get("timestamp", 0))
                        self.memory_store.append(item)
                except (ValueError, TypeError, OverflowError):
                    continue
    def remember(self, user_id: str, pattern: str, feedback_score: float = 1.0):
        try:
            score = float(feedback_score)
        except (TypeError, ValueError):
            score = 0.0
        if not (score == score and abs(score) != float("inf")):
            score = 0.0
        entry = {"user_id": str(user_id)[:120], "pattern": str(pattern)[:2000], "score": max(0.0, min(1.0, score)), "timestamp": time.time()}
        with self._lock:
            self.memory_store.append(entry)
            if len(self.memory_store) > self.capacity:
                self.memory_store = sorted(self.memory_store, key=lambda x: (x.get("score", 0), x.get("timestamp", 0)), reverse=True)[:self.capacity]
            self._persist_locked()

    def remember_preferred_name(self, user_id: str, name: str):
        """Persist an explicitly requested form of address for this user."""
        name = str(name).strip().strip("\"'«»ـ")[:80]
        if not name:
            return
        with self._lock:
            existing = [item for item in self.memory_store
                        if item.get("user_id") == str(user_id)
                        and item.get("pattern", "").startswith("preferred_name:")]
            if existing and max(existing, key=lambda item: item.get("timestamp", 0))["pattern"] == f"preferred_name:{name}":
                return
            self.memory_store = [item for item in self.memory_store
                                 if item not in existing]
            self.remember(user_id, f"preferred_name:{name}", 1.0)

    def preferred_name(self, user_id: str):
        """Return the newest explicitly saved name, if one exists."""
        with self._lock:
            candidates = [item for item in self.memory_store
                          if item.get("user_id") == str(user_id)
                          and item.get("pattern", "").startswith("preferred_name:")]
            if not candidates:
                return None
            return max(candidates, key=lambda item: item.get("timestamp", 0))["pattern"].split(":", 1)[1]

    def forget_user(self, user_id: str):
        """Delete all persistent memory for one user and return the item count."""
        with self._lock:
            before = len(self.memory_store)
            self.memory_store = [item for item in self.memory_store if item.get("user_id") != str(user_id)]
            removed = before - len(self.memory_store)
            if removed:
                self._persist_locked()
            return removed

    def _persist_locked(self):
        # Replace atomically so a crash cannot leave a truncated memory file.
        fd, temp_name = tempfile.mkstemp(prefix=self.path.name, suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for item in self.memory_store:
                    f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_name, self.path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
    @staticmethod
    def _terms(text: str):
        # Normalize common Arabic variants and diacritics so Arabic queries match
        # memories even when users type with different keyboard conventions.
        normalized = text.casefold()
        normalized = re.sub(r"[\u064b-\u065f\u0670]", "", normalized)
        normalized = normalized.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"}))
        return {w for w in re.findall(r"[\w]+", normalized, flags=re.UNICODE) if len(w) > 2}
    def retrieve_context(self, user_id: str, query: str) -> str:
        qterms = self._terms(query)
        if not qterms:
            return ""
        candidates = []
        with self._lock:
            snapshot = list(self.memory_store)
        for item in snapshot:
            if item.get("user_id") != str(user_id) or item.get("score", 0) < 0.7:
                continue
            terms = self._terms(item.get("pattern", ""))
            overlap = len(qterms & terms)
            if overlap:
                # Prefer topical matches; recency breaks ties instead of allowing
                # recent but unrelated notes to crowd out useful context.
                coverage = overlap / max(1, len(qterms))
                candidates.append((coverage, overlap, float(item.get("score", 0)), float(item.get("timestamp", 0)), item["pattern"]))
        relevant = [x[4] for x in sorted(candidates, reverse=True)[:3]]
        if not relevant: return ""
        return "[ملاحظات سياقية من الذاكرة؛ تحقق من صحتها]:\n" + "\n".join(relevant)
