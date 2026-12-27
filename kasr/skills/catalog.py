"""Curated built-in skills shared by the Kaser conversation and KASR skill engines."""

BUILTIN_SKILLS = (
    ("uppercase", "text.upper", "تحويل النص إلى أحرف كبيرة", "نصوص"),
    ("lowercase", "text.lower", "تحويل النص إلى أحرف صغيرة", "نصوص"),
    ("trim-text", "text.strip", "إزالة المسافات من بداية النص ونهايته", "نصوص"),
    ("word-count", "text.word_count", "حساب الكلمات والأسطر", "نصوص"),
    ("character-count", "text.char_count", "حساب الحروف والمسافات والأسطر", "نصوص"),
    ("reverse-text", "text.reverse", "عكس ترتيب أحرف النص", "نصوص"),
    ("unique-lines", "text.deduplicate_lines", "حذف الأسطر المكررة مع الحفاظ على ترتيبها", "نصوص"),
    ("sort-lines", "text.sort_lines", "ترتيب الأسطر أبجديًا", "نصوص"),
    ("extract-emails", "text.extract_emails", "استخراج عناوين البريد الإلكتروني", "استخراج"),
    ("extract-urls", "text.extract_urls", "استخراج روابط الويب", "استخراج"),
    ("slugify", "text.slugify", "إنشاء معرّف نصي مناسب للروابط", "نصوص"),
    ("json-format", "json.pretty", "تنسيق JSON بصورة مقروءة", "بيانات"),
    ("json-validate", "json.validate", "التحقق من صحة JSON", "بيانات"),
    ("json-keys", "json.keys", "استخراج مفاتيح كائن JSON", "بيانات"),
    ("json-to-csv", "json.to_csv", "تحويل قائمة كائنات JSON إلى CSV", "بيانات"),
    ("csv-to-json", "csv.to_json", "تحويل CSV إلى صفوف JSON", "بيانات"),
    ("csv-summary", "csv.summary", "تلخيص عدد صفوف وأعمدة CSV", "بيانات"),
    ("calculator", "math.calculate", "تنفيذ عمليات حسابية آمنة", "رياضيات"),
    ("number-statistics", "math.statistics", "حساب المتوسط والوسيط والمجموع والحدود", "رياضيات"),
    ("percentage", "math.percent", "حساب النسبة المئوية", "رياضيات"),
    ("days-between", "date.days_between", "حساب الفرق بين تاريخين", "تاريخ"),
    ("unique-items", "data.unique", "إزالة العناصر المكررة من قائمة", "بيانات"),
    ("sort-numbers", "data.sort_numbers", "ترتيب مجموعة أرقام", "رياضيات"),
    ("markdown-headings", "markdown.headings", "استخراج عناوين Markdown", "مستندات"),
    ("normalize-arabic", "text.normalize_arabic", "توحيد صور الألف والياء وإزالة التشكيل والتطويل", "لغة عربية"),
    ("normalize-whitespace", "text.normalize_whitespace", "توحيد المسافات وإزالة الفراغات الزائدة", "نصوص"),
    ("sentence-count", "text.sentence_count", "حساب عدد الجمل", "نصوص"),
    ("extract-numbers", "text.extract_numbers", "استخراج الأرقام من النص", "استخراج"),
    ("extract-dates", "text.extract_dates", "استخراج التواريخ الصحيحة بصيغة YYYY-MM-DD", "استخراج"),
    ("extract-hashtags", "text.extract_hashtags", "استخراج الوسوم والهاشتاجات", "استخراج"),
    ("find-replace", "text.find_replace", "البحث عن نص واستبداله بنص آخر", "نصوص"),
    ("csv-to-markdown", "csv.to_markdown", "تحويل بيانات CSV إلى جدول Markdown", "بيانات"),
)


def seed_builtin_skills(registry):
    """Seed missing built-ins once; never overwrite user-created versions."""
    created = []
    for name, action, description, _category in BUILTIN_SKILLS:
        if registry.get(name) is None:
            created.append(registry.add(name, action, description=description))
    return created


def catalog_payload():
    return [
        {"name": name, "action": action, "description": description, "category": category}
        for name, action, description, category in BUILTIN_SKILLS
    ]


def format_skill_catalog(skills):
    """Format skill names as real separate lines for chat output."""
    lines = [f"- {item.name}: {item.description}" for item in skills]
    return "المهارات المتاحة:\n" + "\n".join(lines)
