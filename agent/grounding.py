"""Deterministic grounding check for the report (SPEC §5.7). No LLM.

Every number the reporter writes must be traceable to text it was allowed to
use: the stdout of a passed step (or the user's own question). A report
number is grounded if some source number equals it after rounding to the
precision the report used, so "59.95" is grounded by "59.954144".

Deliberately tolerant cases:
- sign is ignored: "fell by 213.25" is grounded by "-213.25"
- "74.2%" is grounded by the fraction "0.742" (and by "74.2")
- step references such as "(step 3)", list numbering and ordinals are not
  treated as numbers
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER = re.compile(
    r"(?<![\w.])"                          # not inside a word or identifier (Q4, step_2, v1.2)
    r"((?:\d{1,3}(?:,\d{3})+|\d+)"         # 1,234,567 or 1234567
    r"(?:\.\d+)?"                          # decimals
    r"(?:[eE][+-]?\d+)?)"                  # 1.2e+06
    r"(\s*%)?"
)

# Things that look like numbers but are not claims about the data.
_NOT_DATA = [
    re.compile(r"\(?\bsteps?\s+\d+(?:\s*(?:,|and|&|to|-|–)\s*\d+)*\)?", re.IGNORECASE),  # (step 3), steps 2 and 3
    re.compile(r"^\s*\d+[.)]\s", re.MULTILINE),                                           # "1. " list numbering
    re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE),                                 # 1st, 2nd
]


@dataclass(frozen=True)
class Number:
    text: str        # as written, e.g. "1,232.8" or "74.2%"
    value: float     # absolute value
    decimals: int    # digits after the decimal point, as written
    percent: bool


def extract_numbers(text: str, data_only: bool = False) -> list[Number]:
    """Numbers in `text`, in order. `data_only` first removes step tags etc."""
    if data_only:
        for pattern in _NOT_DATA:
            text = pattern.sub(" ", text)
    numbers: list[Number] = []
    for match in _NUMBER.finditer(text):
        raw, percent = match.group(1), bool(match.group(2))
        plain = raw.replace(",", "")
        try:
            value = abs(float(plain))
        except ValueError:
            continue
        mantissa = re.split(r"[eE]", plain)[0]
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        numbers.append(Number(raw + ("%" if percent else ""), value, decimals, percent))
    return numbers


def _matches(number: Number, source_values: list[float]) -> bool:
    # half a unit in the last digit the report wrote
    tolerance = 0.5 * 10 ** (-number.decimals) + 1e-9
    candidates = [(number.value, tolerance)]
    if number.percent:
        candidates.append((number.value / 100, tolerance / 100))
    return any(
        abs(source - value) <= tol for value, tol in candidates for source in source_values
    )


def ungrounded_numbers(report: str, sources: list[str]) -> list[str]:
    """Numbers in `report` that appear in none of `sources`. Unique, in order."""
    source_values = [n.value for source in sources for n in extract_numbers(source)]
    missing: list[str] = []
    for number in extract_numbers(report, data_only=True):
        if not _matches(number, source_values) and number.text not in missing:
            missing.append(number.text)
    return missing


def warning(numbers: list[str]) -> str:
    listed = ", ".join(numbers)
    return (
        "> **Warning: ungrounded numbers.** The following figures in this report could not "
        f"be traced to any step's output and may be wrong: {listed}"
    )
