import math
import operator
from typing import Union


# ── Safe math evaluator ──────────────────────────────────

SAFE_OPERATORS = {
    '+': operator.add,
    '-': operator.sub,
    '*': operator.mul,
    '/': operator.truediv,
    '**': operator.pow,
    '%': operator.mod,
}

SAFE_FUNCTIONS = {
    'sqrt': math.sqrt,
    'abs': abs,
    'round': round,
    'floor': math.floor,
    'ceil': math.ceil,
    'log': math.log,
    'log10': math.log10,
    'sin': math.sin,
    'cos': math.cos,
    'tan': math.tan,
    'pi': math.pi,
    'e': math.e,
}


def calculate(expression: str) -> dict:
    """
    Safely evaluate a mathematical expression.
    Returns result and steps taken.

    Uses a restricted eval — only math operations allowed.
    Never evaluates arbitrary Python code.
    """
    print(f"\n  [Tool executing] calculate(expression='{expression}')")

    # Clean the expression
    expression = expression.strip()

    # Block dangerous patterns before evaluation
    forbidden = ['import', 'exec', 'eval', 'open', 'os', 'sys',
                 '__', 'lambda', 'class', 'def', 'return']

    for pattern in forbidden:
        if pattern in expression.lower():
            return {
                "success": False,
                "error": f"Expression contains forbidden pattern: '{pattern}'",
                "expression": expression,
                "result": None
            }

    # Block expressions that would take too long to compute
    # Large exponents with large bases cause infinite hangs
        import re as _re
        power_match = _re.findall(r'(\d+)\s*\*\*\s*(\d+)', expression)
        for base, exp in power_match:
            if int(base) > 10000 or int(exp) > 1000:
                return {
                    "success": False,
                    "error": "Expression too large to compute safely — base or exponent exceeds safe limits",
                    "expression": expression,
                    "result": None
                }

    try:
        # Evaluate with only math functions available
        # This is a restricted namespace — no builtins, no globals
        result = eval(expression, {"__builtins__": {}}, SAFE_FUNCTIONS)

        # Handle division by zero and other edge cases
        if result == float('inf') or result == float('-inf'):
            return {
                "success": False,
                "error": "Result is infinity — check for division by zero",
                "expression": expression,
                "result": None
            }

        if result != result:  # NaN check
            return {
                "success": False,
                "error": "Result is not a number",
                "expression": expression,
                "result": None
            }

        # Round float results to avoid floating point noise
        if isinstance(result, float):
            result = round(result, 10)

        print(f"  [Tool result] {expression} = {result}")
        return {
            "success": True,
            "expression": expression,
            "result": result,
            "result_type": type(result).__name__
        }

    except ZeroDivisionError:
        return {
            "success": False,
            "error": "Division by zero",
            "expression": expression,
            "result": None
        }

    except SyntaxError as e:
        return {
            "success": False,
            "error": f"Invalid expression syntax: {e}",
            "expression": expression,
            "result": None
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Calculation error: {str(e)}",
            "expression": expression,
            "result": None
        }


# ── Tool definition ──────────────────────────────────────

CALCULATOR_TOOL = {
    "name": "calculate",
    "description": (
        "Evaluate mathematical expressions and perform calculations. "
        "Use this for any arithmetic, algebra, or mathematical computation "
        "the user needs. Handles basic arithmetic (+, -, *, /), "
        "powers (**), square roots (sqrt), logarithms (log, log10), "
        "trigonometry (sin, cos, tan), and constants (pi, e). "
        "Do NOT use this for weather, search, or non-mathematical questions. "
        "Always use this instead of doing mental arithmetic — "
        "it is more accurate."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": (
                    "The mathematical expression to evaluate. "
                    "Use Python math syntax. "
                    "Examples: '2 + 2', 'sqrt(144)', '(15 * 8) / 3', "
                    "'log10(1000)', '2 ** 10', 'pi * 5 ** 2'"
                )
            }
        },
        "required": ["expression"]
    }
}

if __name__ == "__main__":
    tests = [
        "2 + 2",
        "sqrt(144)",
        "pi * 5 ** 2",
        "log10(1000)",
        "10 / 0",
        "2 ** 32",
        "(15 * 8) / 3",
        "__import__('os')"  # should be blocked
    ]

    for expr in tests:
        result = calculate(expr)
        print(f"  {expr} → {result}\n")