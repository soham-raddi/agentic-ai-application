import json
from pathlib import Path

import pandas as pd

from agent.nodes.profiler import profile_csv, profile_dataframe, profiler_node

FIXTURE = str(Path(__file__).parent / "fixtures" / "small.csv")

EXPECTED = {
    "n_rows": 6,
    "n_cols": 7,
    "columns": [
        {
            "name": "id", "dtype": "integer", "null_count": 0, "unique_count": 6,
            "min": 1, "max": 6, "mean": 3.5, "values": [1, 2, 3, 4, 5, 6],
        },
        {
            "name": "region", "dtype": "string", "null_count": 0, "unique_count": 4,
            "values": ["East", "North", "South", "West"],
        },
        {
            "name": "revenue", "dtype": "float", "null_count": 1, "unique_count": 5,
            "min": 50.25, "max": 300.0, "mean": 160.0,
            "values": [50.25, 100.5, 149.25, 200.0, 300.0],
        },
        {
            "name": "units", "dtype": "float", "null_count": 1, "unique_count": 5,
            "min": 1.0, "max": 7.0, "mean": 3.6,
            "values": [1.0, 2.0, 3.0, 5.0, 7.0],
        },
        {
            "name": "order_date", "dtype": "string", "null_count": 0, "unique_count": 6,
            "values": [
                "2024-01-05", "2024-02-10", "2024-03-15",
                "2024-04-20", "2024-05-25", "2024-06-30",
            ],
            "datetime": {"min": "2024-01-05T00:00:00", "max": "2024-06-30T00:00:00"},
        },
        {
            "name": "note", "dtype": "string", "null_count": 2, "unique_count": 2,
            "values": ["late", "ok"],
        },
        {
            "name": "ticket", "dtype": "string", "null_count": 0, "unique_count": 6,
            "values": [
                "113803", "330877", "373450",
                "A/5 21171", "PC 17599", "STON/O2 3101282",
            ],
        },
    ],
    "sample_rows": [
        {"id": 1, "region": "North", "revenue": 100.5, "units": 3.0,
         "order_date": "2024-01-05", "note": "ok", "ticket": "113803"},
        {"id": 2, "region": "South", "revenue": 200.0, "units": None,
         "order_date": "2024-02-10", "note": None, "ticket": "A/5 21171"},
        {"id": 3, "region": "North", "revenue": 50.25, "units": 7.0,
         "order_date": "2024-03-15", "note": "late", "ticket": "PC 17599"},
        {"id": 4, "region": "East", "revenue": None, "units": 2.0,
         "order_date": "2024-04-20", "note": "ok", "ticket": "373450"},
        {"id": 5, "region": "South", "revenue": 300.0, "units": 5.0,
         "order_date": "2024-05-25", "note": "ok", "ticket": "STON/O2 3101282"},
    ],
}


def test_profile_matches_expected_exactly():
    assert profile_csv(FIXTURE) == EXPECTED


def test_profile_is_json_serialisable():
    profile = profile_csv(FIXTURE)
    assert json.loads(json.dumps(profile)) == profile


def test_minimal_profile_has_only_column_names():
    assert profile_csv(FIXTURE, minimal=True) == {
        "columns": [
            {"name": n}
            for n in ["id", "region", "revenue", "units", "order_date", "note", "ticket"]
        ]
    }


def test_high_cardinality_column_has_no_values_list():
    df = pd.DataFrame({"x": range(25), "s": [f"v{i}" for i in range(25)]})
    cols = {c["name"]: c for c in profile_dataframe(df)["columns"]}
    assert "values" not in cols["x"]
    assert "values" not in cols["s"]
    assert cols["x"]["unique_count"] == 25


def test_non_iso_dates_and_all_null_column():
    df = pd.DataFrame({
        "d": ["11/8/2016", "6/12/2016", "10/11/2015"],
        "empty": [None, None, None],
        "flag": [True, False, True],
    })
    cols = {c["name"]: c for c in profile_dataframe(df)["columns"]}
    assert cols["d"]["datetime"] == {
        "min": "2015-10-11T00:00:00", "max": "2016-11-08T00:00:00",
    }
    assert cols["empty"]["null_count"] == 3
    assert cols["empty"]["unique_count"] == 0
    assert "values" not in cols["empty"] and "min" not in cols["empty"]
    assert cols["flag"]["dtype"] == "boolean"
    assert "mean" not in cols["flag"]


def test_profiler_node_respects_config():
    full = profiler_node({"dataset_path": FIXTURE, "config": {}})
    assert full["profile"] == EXPECTED
    minimal = profiler_node({"dataset_path": FIXTURE, "config": {"profiler": False}})
    assert "n_rows" not in minimal["profile"]
