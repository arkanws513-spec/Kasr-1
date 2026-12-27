import pytest

from kasr.engine.runner import Runner
from kasr.skills.catalog import BUILTIN_SKILLS, format_skill_catalog, seed_builtin_skills
from kasr.skills.registry import ALLOWED_ACTIONS, SkillRegistry


def test_builtin_catalog_is_allowlisted_and_seeds_once(tmp_path):
    registry = SkillRegistry(tmp_path / "skills.db")
    first = seed_builtin_skills(registry)
    second = seed_builtin_skills(registry)
    assert len(first) == len(BUILTIN_SKILLS)
    assert second == []
    assert all(item.action in ALLOWED_ACTIONS for item in registry.list())


@pytest.mark.parametrize(("action", "input_data", "expected"), [
    ("text.word_count", "مرحبا بالعالم\nhello", {"words": 3, "lines": 2}),
    ("text.char_count", "a b", {"characters": 3, "without_spaces": 2, "lines": 1}),
    ("text.deduplicate_lines", "a\nb\na", ["a", "b"]),
    ("text.extract_emails", "اتصل a@example.com أو a@example.com", ["a@example.com"]),
    ("text.extract_urls", "افتح https://example.com الآن", ["https://example.com"]),
    ("json.validate", '{"ok":true}', {"valid": True, "type": "dict"}),
    ("json.keys", '{"name":"Ali","age":10}', ["name", "age"]),
    ("csv.summary", "name,age\nAli,10\nMona,12", {"rows": 2, "columns": ["name", "age"]}),
    ("math.statistics", [1, 2, 3, 4], {"count": 4, "sum": 10.0, "min": 1.0, "max": 4.0, "mean": 2.5, "median": 2.5}),
    ("math.percent", {"part": 25, "whole": 100}, 25.0),
    ("date.days_between", {"start": "2026-01-01", "end": "2026-01-11"}, {"days": 10, "absolute_days": 10}),
    ("data.unique", ["a", "b", "a"], ["a", "b"]),
    ("data.sort_numbers", "9, 2, 5", [2.0, 5.0, 9.0]),
    ("markdown.headings", "# عنوان\nنص\n## قسم", ["عنوان", "قسم"]),
])
def test_builtin_skill_actions(tmp_path, action, input_data, expected):
    registry = SkillRegistry(tmp_path / "skills.db")
    skill = registry.add(action, action, description="test")
    result = Runner().run(skill, input_data)
    assert result["status"] == "passed"
    assert result["output"] == expected


def test_bad_json_is_reported_without_crashing(tmp_path):
    skill = SkillRegistry(tmp_path / "skills.db").add("validate", "json.validate")
    result = Runner().run(skill, "{broken")
    assert result["status"] == "failed"
    assert "JSONDecodeError" in result["error"]


def test_calculator_rejects_code_execution(tmp_path):
    skill = SkillRegistry(tmp_path / "skills.db").add("calc", "math.calculate")
    result = Runner().run(skill, "__import__('os').system('echo unsafe')")
    assert result["status"] == "failed"



def test_skill_catalog_uses_real_line_breaks(tmp_path):
    registry = SkillRegistry(tmp_path / "skills.db")
    seed_builtin_skills(registry)
    formatted = format_skill_catalog(registry.list())
    assert formatted.startswith("المهارات المتاحة:\n")
    assert "\\n" not in formatted
    assert len(formatted.splitlines()) == len(BUILTIN_SKILLS) + 1
