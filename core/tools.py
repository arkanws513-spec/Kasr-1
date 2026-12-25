"""Small deterministic tools. No eval(), shell, or arbitrary code execution."""
import ast
import math
import operator


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate(expression: str) -> str:
    """Evaluate a bounded arithmetic expression using a strict AST allowlist."""
    if not expression or len(expression) > 180:
        raise ValueError("اكتب عملية حسابية قصيرة بعد الأمر /calc")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("صيغة العملية الحسابية غير صحيحة") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > 48:
        raise ValueError("العملية طويلة جدًا")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("الأس يجب ألا يتجاوز 12")
            value = _BINARY[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            value = _UNARY[type(node.op)](visit(node.operand))
        else:
            raise ValueError("المسموح به أرقام وعوامل حسابية فقط: + - * / // % ** وأقواس")
        if not math.isfinite(float(value)) or abs(value) > 1e100:
            raise ValueError("نتيجة العملية خارج النطاق المسموح")
        return value

    try:
        result = visit(tree)
    except ZeroDivisionError as exc:
        raise ValueError("لا يمكن القسمة على صفر") from exc
    except (OverflowError, ValueError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("نتيجة العملية خارج النطاق المسموح") from exc
    return str(int(result)) if isinstance(result, int) else format(result, ".12g")
