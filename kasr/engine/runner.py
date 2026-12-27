"""Safe deterministic skill execution. No eval, shell, network, or arbitrary code."""
import csv
import io
import json
import math
import re
import statistics
import unicodedata
from datetime import date
from typing import Any

from core.tools import calculate
from kasr.skills.registry import Skill


def _number_list(value: Any) -> list[float]:
    if isinstance(value, list):
        raw = value
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            raw = json.loads(stripped)
            if not isinstance(raw, list):
                raise ValueError("Expected a JSON array of numbers")
        else:
            raw = re.split(r"[,،;؛\s]+", stripped)
    else:
        raise TypeError("Expected a list or delimited text")
    if not raw or len(raw) > 10000:
        raise ValueError("Provide between 1 and 10000 numbers")
    values = [float(item) for item in raw]
    if not all(math.isfinite(item) for item in values):
        raise ValueError("All numbers must be finite")
    return values



def _valid_iso_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


class Runner:
    """Run only fixed, allowlisted transformations; never execute supplied code."""

    def run(self, skill: Skill, input_data: Any) -> dict[str, Any]:
        try:
            action = skill.action
            text = input_data if isinstance(input_data, str) else str(input_data)

            if action == "text.upper":
                output = text.upper()
            elif action == "text.lower":
                output = text.lower()
            elif action == "text.strip":
                output = text.strip()

            elif action == "text.normalize_whitespace":
                output = " ".join(text.split())
            elif action == "text.normalize_arabic":
                normalized = unicodedata.normalize("NFKC", text)
                translation = str.maketrans({
                    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي",
                    "ـ": "",
                })
                output = re.sub(r"[\\u064B-\\u065F\\u0670]", "", normalized.translate(translation))
            elif action == "text.sentence_count":
                output = len([part for part in re.split(r"[.!?؟。]+", text) if part.strip()])
            elif action == "text.extract_numbers":
                output = re.findall(r"(?<![\\w])[-+]?\\d+(?:[.,]\\d+)?", text, re.UNICODE)
            elif action == "text.extract_dates":
                candidates = re.findall(r"\\b\\d{4}-\\d{2}-\\d{2}\\b", text)
                output = list(dict.fromkeys(item for item in candidates if _valid_iso_date(item)))
            elif action == "text.extract_hashtags":
                output = list(dict.fromkeys(re.findall(r"#[\\w\\u0600-\\u06FF]+", text, re.UNICODE)))
            elif action == "text.find_replace":
                if not isinstance(input_data, dict):
                    raise TypeError("Expected an object with text, find, and replace")
                source = str(input_data.get("text", ""))
                needle = str(input_data.get("find", ""))
                replacement = str(input_data.get("replace", ""))
                if not needle:
                    raise ValueError("find cannot be empty")
                output = source.replace(needle, replacement)
            elif action == "csv.to_markdown":
                if not isinstance(input_data, str):
                    raise TypeError("CSV input must be text")
                reader = csv.DictReader(io.StringIO(input_data))
                if not reader.fieldnames:
                    raise ValueError("CSV must include a header row")
                headers = list(reader.fieldnames)
                rows = list(reader)
                escape = lambda value: str(value or "").replace("|", "\\\\|").replace("\\n", " ")
                output = "\\n".join([
                    "| " + " | ".join(escape(item) for item in headers) + " |",
                    "| " + " | ".join("---" for _ in headers) + " |",
                    *("| " + " | ".join(escape(row.get(header, "")) for header in headers) + " |" for row in rows),
                ])
            elif action == "text.word_count":
                output = {"words": len(re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text, re.UNICODE)),
                          "lines": len(text.splitlines())}
            elif action == "text.char_count":
                output = {"characters": len(text), "without_spaces": sum(not c.isspace() for c in text),
                          "lines": len(text.splitlines())}
            elif action == "text.reverse":
                output = text[::-1]
            elif action == "text.deduplicate_lines":
                output = list(dict.fromkeys(text.splitlines()))
            elif action == "text.sort_lines":
                output = "\n".join(sorted(text.splitlines(), key=str.casefold))
            elif action == "text.extract_emails":
                output = list(dict.fromkeys(re.findall(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", text, re.I)))
            elif action == "text.extract_urls":
                output = list(dict.fromkeys(re.findall(r"https?://[^\s<>\"']+", text, re.I)))
            elif action == "text.slugify":
                normalized = unicodedata.normalize("NFKC", text).casefold().strip()
                output = re.sub(r"[^\w]+", "-", normalized, flags=re.UNICODE).strip("-_")
            elif action == "json.pretty":
                parsed = json.loads(input_data) if isinstance(input_data, str) else input_data
                output = json.dumps(parsed, ensure_ascii=False, indent=2, sort_keys=True)
            elif action == "json.validate":
                parsed = json.loads(input_data) if isinstance(input_data, str) else input_data
                output = {"valid": True, "type": type(parsed).__name__}
            elif action == "json.keys":
                parsed = json.loads(input_data) if isinstance(input_data, str) else input_data
                if not isinstance(parsed, dict):
                    raise ValueError("JSON root must be an object")
                output = list(parsed.keys())
            elif action == "json.to_csv":
                parsed = json.loads(input_data) if isinstance(input_data, str) else input_data
                if not isinstance(parsed, list) or not parsed or not all(isinstance(row, dict) for row in parsed):
                    raise ValueError("Expected a non-empty JSON array of objects")
                columns = list(dict.fromkeys(key for row in parsed for key in row))
                buffer = io.StringIO()
                writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(parsed)
                output = buffer.getvalue()
            elif action == "csv.to_json":
                if not isinstance(input_data, str):
                    raise TypeError("CSV input must be text")
                reader = csv.DictReader(io.StringIO(input_data))
                if not reader.fieldnames:
                    raise ValueError("CSV must include a header row")
                output = [dict(row) for row in reader]
            elif action == "csv.summary":
                if not isinstance(input_data, str):
                    raise TypeError("CSV input must be text")
                reader = csv.DictReader(io.StringIO(input_data))
                if not reader.fieldnames:
                    raise ValueError("CSV must include a header row")
                rows = list(reader)
                output = {"rows": len(rows), "columns": list(reader.fieldnames)}
            elif action == "math.calculate":
                output = calculate(text)
            elif action == "math.statistics":
                values = _number_list(input_data)
                output = {"count": len(values), "sum": sum(values), "min": min(values),
                          "max": max(values), "mean": statistics.mean(values),
                          "median": statistics.median(values)}
            elif action == "math.percent":
                if isinstance(input_data, dict):
                    part, whole = float(input_data["part"]), float(input_data["whole"])
                else:
                    parts = _number_list(input_data)
                    if len(parts) != 2:
                        raise ValueError("Provide part and whole as two numbers")
                    part, whole = parts
                if whole == 0:
                    raise ValueError("Whole cannot be zero")
                output = (part / whole) * 100
            elif action == "date.days_between":
                if isinstance(input_data, dict):
                    start, end = date.fromisoformat(input_data["start"]), date.fromisoformat(input_data["end"])
                else:
                    parts = [part.strip() for part in text.split(",")]
                    if len(parts) != 2:
                        raise ValueError("Provide two ISO dates: YYYY-MM-DD,YYYY-MM-DD")
                    start, end = date.fromisoformat(parts[0]), date.fromisoformat(parts[1])
                output = {"days": (end - start).days, "absolute_days": abs((end - start).days)}
            elif action == "data.unique":
                values = json.loads(input_data) if isinstance(input_data, str) and input_data.strip().startswith("[") else (input_data if isinstance(input_data, list) else text.splitlines())
                if not isinstance(values, list):
                    raise ValueError("Expected a list or one item per line")
                output = list(dict.fromkeys(values))
            elif action == "data.sort_numbers":
                output = sorted(_number_list(input_data))
            elif action == "markdown.headings":
                output = [line.lstrip("#").strip() for line in text.splitlines()
                          if re.match(r"^\s{0,3}#{1,6}\s+", line)]
            else:
                return {"status": "rejected", "error": "Action is not allowlisted"}

            return {"status": "passed", "skill": skill.name, "version": skill.version, "output": output}
        except (ValueError, TypeError, csv.Error, json.JSONDecodeError, KeyError, ZeroDivisionError) as exc:
            return {"status": "failed", "skill": skill.name, "version": skill.version,
                    "error": f"{type(exc).__name__}: {exc}"}
