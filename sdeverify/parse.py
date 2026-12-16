"""Reads a math formula from text.

The text usually comes from an LLM, so we can't trust it. SymPy's own parser runs the text as
Python code, which would let a bad formula run anything on your machine. This one only accepts
plain math and refuses everything else.
"""
import ast
import sympy as sp

FUNCS = {"exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos,
         "erf": sp.erf, "N": lambda x: (1 + sp.erf(x / sp.sqrt(2))) / 2}
OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
       ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}


def parse(text, symbols):
    """symbols: dict name -> sympy Symbol. Unknown names and syntax raise ValueError."""
    def go(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return sp.nsimplify(str(n.value), rational=True)
        if isinstance(n, ast.Name):
            if n.id == "pi":
                return sp.pi
            if n.id in symbols:
                return symbols[n.id]
            raise ValueError(f"unknown symbol: {n.id}")
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -go(n.operand) if isinstance(n.op, ast.USub) else go(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS \
                and len(n.args) == 1 and not n.keywords:
            return FUNCS[n.func.id](go(n.args[0]))
        raise ValueError(f"not allowed: {ast.dump(n)[:60]}")
    if len(text) > 2000:
        raise ValueError("expression too long")
    try:
        return go(ast.parse(text.strip().replace("^", "**"), mode="eval").body)
    except SyntaxError as e:
        raise ValueError(f"bad syntax: {e}") from None
