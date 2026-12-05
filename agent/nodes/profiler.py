"""Deterministic CSV profiler (SPEC §5.1). No LLM involved."""
from __future__ import annotations

import json
import re
import warnings

import pandas as pd
from pandas.api import types as ptypes

from agent.state import AgentState

LOW_CARDINALITY_MAX = 20
SAMPLE_ROWS = 5
DATETIME_MIN_PARSE_RATE = 0.9

# A value must look like a date before we try to parse it. Without this guard
# pandas/dateutil happily read things like ticket number "113803" as a time.
_DATE_LIKE = re.compile(
    r"^\s*("
    r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"          # 2024-01-05, 5/1/2024
    r"|\d{1,2}[\s-][A-Za-z]{3,9}[\s-]\d{2,4}"   # 5 Jan 2024, 05-Jan-24
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}"     # January 5, 2024
    r")"
)


def _kind(series: pd.Series) -> str:
    """Stable dtype label, independent of the pandas version's string dtype."""
    if ptypes.is_bool_dtype(series):
        return "boolean"
    if ptypes.is_integer_dtype(series):
        return "integer"
    if ptypes.is_float_dtype(series):
        return "float"
    if ptypes.is_datetime64_any_dtype(series):
        return "datetime"
    return "string"


def _py(value):
    """numpy scalar -> plain Python value; NaN/NaT -> None."""
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value.item() if hasattr(value, "item") else value


def _date_range(series: pd.Series) -> dict | None:
    """Min/max date if the column is datetime-like, else None."""
    values = series.dropna()
    if values.empty:
        return None
    if not ptypes.is_datetime64_any_dtype(values):
        values = values.astype(str)
        if values.str.match(_DATE_LIKE).mean() < DATETIME_MIN_PARSE_RATE:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = pd.to_datetime(values, errors="coerce")
        if values.notna().mean() < DATETIME_MIN_PARSE_RATE:
            return None
    return {"min": values.min().isoformat(), "max": values.max().isoformat()}


def _profile_column(series: pd.Series) -> dict:
    kind = _kind(series)
    non_null = series.dropna()
    col: dict = {
        "name": str(series.name),
        "dtype": kind,
        "null_count": int(series.isna().sum()),
        "unique_count": int(non_null.nunique()),
    }
    if kind in ("integer", "float") and not non_null.empty:
        col["min"] = _py(non_null.min())
        col["max"] = _py(non_null.max())
        col["mean"] = round(float(non_null.mean()), 6)
    if 0 < col["unique_count"] <= LOW_CARDINALITY_MAX:
        uniques = [_py(v) for v in non_null.unique()]
        try:
            col["values"] = sorted(uniques)
        except TypeError:  # mixed types
            col["values"] = sorted(uniques, key=str)
    if kind in ("string", "datetime"):
        date_range = _date_range(series)
        if date_range:
            col["datetime"] = date_range
    return col


def profile_dataframe(df: pd.DataFrame, minimal: bool = False) -> dict:
    """Profile a dataframe.

    minimal=True is the `no_profiler` ablation (SPEC §8.3): column names only.
    """
    if minimal:
        return {"columns": [{"name": str(c)} for c in df.columns]}
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": [_profile_column(df[c]) for c in df.columns],
        # to_json handles NaN -> null and numpy scalars for us
        "sample_rows": json.loads(
            df.head(SAMPLE_ROWS).to_json(orient="records", date_format="iso")
        ),
    }


def profile_csv(path: str, minimal: bool = False) -> dict:
    return profile_dataframe(pd.read_csv(path), minimal=minimal)


def profiler_node(state: AgentState) -> dict:
    """Graph node: reads `dataset_path`, writes `profile`.

    Config flag `profiler` (default True); False gives the minimal profile.
    """
    config = state.get("config") or {}
    minimal = not config.get("profiler", True)
    return {"profile": profile_csv(state["dataset_path"], minimal=minimal)}
