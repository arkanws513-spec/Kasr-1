import pytest

from kasr.engine.orchestrator import SkillOrchestrator
from kasr.engine.runner import Runner
from kasr.skills.catalog import BUILTIN_SKILLS, seed_builtin_skills
from kasr.skills.registry import ALLOWED_ACTIONS, SkillRegistry


@pytest.fixture
def registry(tmp_path):
    result = SkillRegistry(tmp_path / "skills.db")
    seed_builtin_skills(result)
    return result


@pytest.mark.parametrize(("action", "input_data", "expected"), [
    ("text.normalize_arabic", "أَحْمَد إيمان آمال ى ـ", "احمد ايمان امال ي "),
    ("text.normalize_whitespace", "  مرحبا   بالعالم\n\tمن   مصر  ", "مرحبا بالعالم من مصر"),
    ("text.sentence_count", "أهلا! كيف حالك؟ أنا بخير.", 3),
    ("text.extract_numbers", "السعر 125.50 جنيه، والكمية 3", ["125.50", "3"]),
    ("text.extract_dates", "2026-12-27 و2026-02-30 و2025-01-01", ["2026-12-27", "2025-01-01"]),
    ("text.extract_hashtags", "تابع #زيريوس و#AI ثم #زيريوس", ["#زيريوس", "#AI"]),
    ("text.find_replace", {"text": "مرحبا يا علي", "find": "علي", "replace": "محمود"}, "مرحبا يا محمود"),
    ("csv.to_markdown", "name,age\nAli,10\nMona,12", "| name | age |\n| --- | --- |\n| Ali | 10 |\n| Mona | 12 |"),
])
def test_new_builtin_actions(registry, action, input_data, expected):
    skill = registry.get(next(name for name, candidate, *_ in BUILTIN_SKILLS if candidate == action))
    result = Runner().run(skill, input_data)
    assert result["status"] == "passed"
    assert result["output"] == expected


def test_all_new_actions_are_allowlisted():
    assert {
        "text.normalize_arabic", "text.normalize_whitespace", "text.sentence_count",
        "text.extract_numbers", "text.extract_dates", "text.extract_hashtags",
        "text.find_replace", "csv.to_markdown",
    }.issubset(ALLOWED_ACTIONS)


def test_planner_orders_compound_steps(registry):
    orchestrator = SkillOrchestrator(registry)
    plan = orchestrator.plan("وحّد المسافات ثم استخرج البريد الإلكتروني")
    assert plan["status"] == "planned"
    assert [step["skill_name"] for step in plan["steps"]] == [
        "normalize-whitespace", "extract-emails"
    ]


def test_workflow_passes_output_between_skills(registry):
    orchestrator = SkillOrchestrator(registry)
    result = orchestrator.run(
        "وحّد المسافات ثم استخرج البريد الإلكتروني",
        "تواصل   معنا   عبر test@example.com",
        expected_output=["test@example.com"],
    )
    assert result["status"] == "passed"
    assert len(result["steps"]) == 2
    assert result["output"] == ["test@example.com"]
    assert result["verification"] == {"status": "passed", "matches_expected": True}


def test_workflow_stops_after_first_failed_step(registry):
    orchestrator = SkillOrchestrator(registry)
    result = orchestrator.run(
        "استبدل نصاً",
        "not-an-object",
        skill_names=["find-replace", "word-count"],
    )
    assert result["status"] == "failed"
    assert result["failed_at"] == 1
    assert len(result["steps"]) == 1
    assert result["verification"]["status"] == "not_run"


def test_unknown_intent_does_not_guess(registry):
    result = SkillOrchestrator(registry).plan("اكتب لي قصة خيالية")
    assert result["status"] == "no_match"
    assert result["steps"] == []


def test_workflow_rejects_unknown_skill(registry):
    result = SkillOrchestrator(registry).run("anything", "text", skill_names=["shell"])
    assert result["status"] == "rejected"
