"""Deterministic planner and safe multi-skill workflow executor."""
import json
import re
from typing import Any

from kasr.engine.runner import Runner
from kasr.skills.registry import SkillRegistry


# Explicit phrases only: the planner never guesses a capability or calls external services.
ALIASES = {
    "uppercase": ("تحويل النص إلى أحرف كبيرة", "uppercase text", "uppercase"),
    "lowercase": ("تحويل النص إلى أحرف صغيرة", "lowercase text", "lowercase"),
    "normalize-arabic": ("تطبيع العربية", "تنظيف النص العربي", "توحيد الحروف العربية", "normalize arabic"),
    "normalize-whitespace": ("تنظيف المسافات", "توحيد المسافات", "وحّد المسافات", "وحد المسافات", "إزالة المسافات الزائدة", "normalize whitespace"),
    "word-count": ("عدد الكلمات", "احسب الكلمات", "حساب الكلمات", "word count"),
    "character-count": ("عدد الحروف", "عدد الأحرف", "حساب الحروف", "character count"),
    "sentence-count": ("عدد الجمل", "احسب الجمل", "حساب الجمل", "sentence count"),
    "extract-emails": ("استخراج البريد", "استخرج البريد الإلكتروني", "عناوين البريد", "extract emails"),
    "extract-urls": ("استخراج الروابط", "استخرج الروابط", "extract urls"),
    "extract-numbers": ("استخراج الأرقام", "استخرج الأرقام", "extract numbers"),
    "extract-dates": ("استخراج التواريخ", "استخرج التواريخ", "extract dates"),
    "extract-hashtags": ("استخراج الوسوم", "استخرج الهاشتاج", "extract hashtags"),
    "trim-text": ("إزالة المسافات الطرفية", "قص المسافات", "trim text"),
    "unique-lines": ("حذف الأسطر المكررة", "إزالة الأسطر المكررة", "unique lines"),
    "sort-lines": ("ترتيب الأسطر", "رتب الأسطر", "sort lines"),
    "json-format": ("تنسيق json", "تنسيق جيسون", "format json"),
    "json-validate": ("التحقق من json", "فحص json", "validate json"),
    "json-keys": ("مفاتيح json", "استخراج مفاتيح json", "json keys"),
    "json-to-csv": ("تحويل json إلى csv", "json to csv"),
    "csv-to-json": ("تحويل csv إلى json", "csv to json"),
    "csv-summary": ("تلخيص csv", "ملخص csv", "csv summary"),
    "csv-to-markdown": ("تحويل csv إلى جدول", "جدول markdown", "csv to markdown"),
    "calculator": ("احسب العملية", "الحساب", "آلة حاسبة", "calculate"),
    "number-statistics": ("إحصائيات الأرقام", "تحليل الأرقام", "متوسط ووسيط", "number statistics"),
    "percentage": ("النسبة المئوية", "احسب النسبة", "percentage"),
    "days-between": ("الفرق بين التاريخين", "عدد الأيام بين", "days between"),
    "unique-items": ("حذف العناصر المكررة", "إزالة التكرار من القائمة", "unique items"),
    "sort-numbers": ("ترتيب الأرقام", "رتب الأرقام", "sort numbers"),
    "markdown-headings": ("استخراج العناوين", "عناوين markdown", "markdown headings"),
    "find-replace": ("استبدال كلمة", "استبدال نص", "بحث واستبدال", "find and replace"),
    "reverse-text": ("عكس النص", "اقلب النص", "reverse text"),
    "slugify": ("رابط نصي", "معرف للرابط", "slugify"),
}


class SkillOrchestrator:
    """Plans only allowlisted skills and stops a workflow on the first failed step."""

    def __init__(self, registry: SkillRegistry, runner: Runner | None = None, max_steps: int = 8):
        self.registry = registry
        self.runner = runner or Runner()
        self.max_steps = max_steps

    @staticmethod
    def _normalize(value: str) -> str:
        return re.sub(r"\s+", " ", value.casefold()).strip()

    def plan(self, task: str) -> dict[str, Any]:
        if not isinstance(task, str) or not task.strip():
            return {"status": "rejected", "error": "اكتب المهمة أولاً.", "steps": []}
        query = self._normalize(task)
        matches = []
        for name, phrases in ALIASES.items():
            skill = self.registry.get(name)
            if skill is None:
                continue
            positions = [query.find(self._normalize(phrase)) for phrase in phrases]
            positions = [position for position in positions if position >= 0]
            if positions:
                matches.append((min(positions), name, skill))
        matches.sort(key=lambda item: (item[0], item[1]))
        selected = []
        seen = set()
        for _position, name, skill in matches:
            if name not in seen:
                selected.append(skill)
                seen.add(name)
        if not selected:
            return {
                "status": "no_match",
                "task": task,
                "steps": [],
                "message": "لم أجد مهارة آمنة مطابقة بوضوح. اكتب اسم المهارة أو صياغة أدق.",
            }
        if len(selected) > self.max_steps:
            return {
                "status": "rejected",
                "task": task,
                "steps": [],
                "message": f"المهمة تتجاوز الحد الآمن وهو {self.max_steps} خطوات.",
            }
        return {
            "status": "planned",
            "task": task,
            "steps": [
                {"index": index, "skill_name": skill.name, "action": skill.action,
                 "description": skill.description, "version": skill.version}
                for index, skill in enumerate(selected, 1)
            ],
            "message": "خطة حتمية من المهارات المتاحة؛ ستنتقل نتيجة كل خطوة إلى الخطوة التالية.",
        }

    def run(
        self,
        task: str,
        input_data: Any,
        skill_names: list[str] | None = None,
        expected_output: Any = None,
    ) -> dict[str, Any]:
        try:
            if len(json.dumps(input_data, ensure_ascii=False, default=str)) > 1_000_000:
                return {"status": "rejected", "error": "المدخلات تتجاوز حد 1 ميغابايت.", "steps": []}
        except (TypeError, ValueError):
            return {"status": "rejected", "error": "المدخلات غير قابلة للمعالجة.", "steps": []}

        if skill_names is None:
            plan = self.plan(task)
            if plan["status"] != "planned":
                return plan
            skill_names = [step["skill_name"] for step in plan["steps"]]
        if not skill_names or len(skill_names) > self.max_steps:
            return {"status": "rejected", "error": f"حدد من 1 إلى {self.max_steps} مهارات.", "steps": []}

        skills = []
        for name in skill_names:
            skill = self.registry.get(name)
            if skill is None:
                return {"status": "rejected", "error": f"المهارة غير موجودة: {name}", "steps": []}
            skills.append(skill)

        current = input_data
        results = []
        for index, skill in enumerate(skills, 1):
            result = self.runner.run(skill, current)
            results.append({"index": index, **result})
            if result.get("status") != "passed":
                return {
                    "status": "failed",
                    "task": task,
                    "steps": results,
                    "failed_at": index,
                    "output": None,
                    "verification": {"status": "not_run", "reason": "توقفت السلسلة بعد فشل خطوة."},
                }
            current = result["output"]

        verification = {"status": "not_requested"}
        if expected_output is not None:
            matches = json.dumps(current, ensure_ascii=False, sort_keys=True, default=str) == json.dumps(
                expected_output, ensure_ascii=False, sort_keys=True, default=str
            )
            verification = {"status": "passed" if matches else "failed", "matches_expected": matches}

        return {
            "status": "passed" if verification["status"] != "failed" else "verification_failed",
            "task": task,
            "steps": results,
            "output": current,
            "verification": verification,
        }
