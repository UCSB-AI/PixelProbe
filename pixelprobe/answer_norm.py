"""Turn raw LaTeX answers into short plain-text answers a generator can write.

Used for MathVerse, whose answers come as LaTeX ("$r=24.4$", "528 \\mathrm{cm}^2").
The raw string is kept in meta["gt_answer_raw"]; gt_answer holds the cleaned form.
"""
from __future__ import annotations
import re
from typing import Optional

# A thousands separator is a comma between digits followed by exactly 3 digits.
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

_REPL = [
    (r"\$", ""),
    (r"\\mathrm\{~?([^{}]*)\}", r"\1"),
    (r"\\text\{([^{}]*)\}", r"\1"),
    (r"\\operatorname\{([^{}]*)\}", r"\1"),
    (r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)"),
    (r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2"),
    (r"^\{(\d+)\}\{(\d+)\}", r"\1/\2"),   # source typo: "{8}{5} \\pi"
    (r"\\%", "%"),
    (r"\^\s*\{?\\circ\}?", "°"),
    (r"\\circ", "°"),
    (r"\\degree", "°"),
    (r"\\leq?\b", "<="), (r"\\geq?\b", ">="), (r"\\neq\b", "!="),
    (r"\\cup\b", "U"), (r"\\infty\b", "inf"), (r"\\pi\b", "pi"),
    (r"\\times\b", "*"), (r"\\cdot\b", "*"),
    (r"\\ln\b", "ln"), (r"\\log\b", "log"),
    (r"\\left|\\right", ""),
    (r"\\[,;!: ~]", " "),
    (r"~", " "),
    (r"\^\{([^{}]+)\}", r"^\1"),
    (r"(\d)\.(?=[a-zA-Z])", r"\1 "),          # "216.cm^2"
    (r"\\[a-zA-Z]+", ""),
    (r"[{}]", ""),
]

# "r=24.4", "S.A. =1209.84", "Slope = 1/5", "=7/4", "5=s" -> the value only.
_LABEL_EQ = re.compile(r"^\s*(?:[A-Za-z][A-Za-z.\s]{0,10})?=\s*(.+)$")
_VALUE_EQ_VAR = re.compile(r"^\s*([-+]?[\d.]+)\s*=\s*[A-Za-z]\s*$")
# A value: number with optional unit, a tuple/interval, or a constant like 3/4, 4 pi, sqrt(2).
_VALUE = re.compile(r"^[-+]?[\d.]+(\s*[a-zA-Z°^\d]{1,6})?$|^[\(\[].*[\)\]]$|^[-+]?[\d./]*\s*(pi|sqrt\(\d+\))?$")


def latex_to_plain(raw: str) -> str:
    s = raw.strip()
    if not re.search(r"[\(\[]", s):   # keep commas inside tuples/intervals
        s = _THOUSANDS.sub("", s)
    for pat, rep in _REPL:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s*°\s*", "°", s)
    s = re.sub(r"\s*\^\s*", "^", s)
    return s.rstrip(". ").strip()


def strip_label(s: str) -> str:
    """Drop a leading 'r=' / 'Slope =' label when the right side is a value,
    but keep real equations such as 'y=x-5' or 'g(x)=-x^2'."""
    m = _VALUE_EQ_VAR.match(s)
    if m:
        return m.group(1)
    m = _LABEL_EQ.match(s)
    if m and "(" not in s.split("=")[0]:
        rhs = m.group(1).strip()
        if _VALUE.match(rhs):
            return rhs
    return s


def normalize_answer(raw: str, max_len: int = 20) -> Optional[str]:
    """Return a clean plain-text answer, or None if it is unusable."""
    s = strip_label(latex_to_plain(raw))
    if not s or len(s) > max_len:
        return None
    if "\\" in s or "\n" in raw.strip():
        return None
    return s
