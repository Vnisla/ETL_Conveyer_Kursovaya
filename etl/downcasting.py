"""Глобальный выбор типов и преобразование каждого выходного блока."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .sqlite_store import quote_identifier


def profile_output_types(connection, table, columns, numeric_columns,
                         chunk_size=50_000, float_tolerance=1e-5):
    """Профилирует все числовые поля за один проход по таблице."""
    types = {}
    category_columns = []
    date_candidates = [
        c for c in columns
        if any(token in c.lower() for token in ("date", "datetime", "timestamp", "_time"))
    ]
    numeric_candidates = [c for c in columns if c in numeric_columns]

    profiles = {
        column: {
            "minimum": float("inf"),
            "maximum": float("-inf"),
            "all_integer": True,
            "max_float32_error": 0.0,
        }
        for column in numeric_candidates
    }

    if numeric_candidates:
        select = ", ".join(quote_identifier(c) for c in numeric_candidates)
        cursor = connection.execute(f"SELECT {select} FROM {quote_identifier(table)}")
        while True:
            rows = cursor.fetchmany(chunk_size)
            if not rows:
                break
            frame = pd.DataFrame.from_records(rows, columns=numeric_candidates)
            for column in numeric_candidates:
                values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
                values = values[np.isfinite(values)]
                if not len(values):
                    continue
                profile = profiles[column]
                profile["minimum"] = min(profile["minimum"], float(values.min()))
                profile["maximum"] = max(profile["maximum"], float(values.max()))
                if np.any(values != np.trunc(values)):
                    profile["all_integer"] = False
                converted = values.astype(np.float32).astype(np.float64)
                profile["max_float32_error"] = max(
                    profile["max_float32_error"],
                    float(np.max(np.abs(values - converted))),
                )

    for column in columns:
        if column in numeric_columns:
            profile = profiles[column]
            minimum = profile["minimum"]
            maximum = profile["maximum"]
            if minimum == float("inf"):
                types[column] = "float64"
            elif (profile["all_integer"]
                  and minimum >= np.iinfo(np.int64).min
                  and maximum <= np.iinfo(np.int64).max):
                if minimum >= np.iinfo(np.int8).min and maximum <= np.iinfo(np.int8).max:
                    types[column] = "Int8"
                elif minimum >= np.iinfo(np.int16).min and maximum <= np.iinfo(np.int16).max:
                    types[column] = "Int16"
                elif minimum >= np.iinfo(np.int32).min and maximum <= np.iinfo(np.int32).max:
                    types[column] = "Int32"
                else:
                    types[column] = "Int64"
            elif profile["max_float32_error"] <= float_tolerance:
                types[column] = "float32"
            else:
                types[column] = "float64"
        else:
            types[column] = "string"
            # Нам важно только различить <100 категорий и >=100.
            # LIMIT 100 позволяет быстро остановиться на высококардинальных текстовых полях.
            distinct_cursor = connection.execute(
                f"SELECT DISTINCT {quote_identifier(column)} "
                f"FROM {quote_identifier(table)} "
                f"WHERE {quote_identifier(column)} IS NOT NULL LIMIT 100"
            )
            distinct_up_to_100 = sum(1 for _ in distinct_cursor)
            if 0 < distinct_up_to_100 < 100:
                category_columns.append(column)

    # Все столбцы-кандидаты дат читаются одним проходом.
    date_stats = {
        column: {"nonempty": 0, "parsed": 0, "minimum": None, "maximum": None, "has_time": False}
        for column in date_candidates
    }
    if date_candidates:
        select = ", ".join(quote_identifier(c) for c in date_candidates)
        cursor = connection.execute(f"SELECT {select} FROM {quote_identifier(table)}")
        while True:
            rows = cursor.fetchmany(chunk_size)
            if not rows:
                break
            frame = pd.DataFrame.from_records(rows, columns=date_candidates)
            for column in date_candidates:
                series = frame[column].astype("string")
                converted = pd.to_datetime(series, errors="coerce", format="mixed")
                valid_dates = converted.dropna()
                stats = date_stats[column]
                stats["nonempty"] += int(series.notna().sum())
                stats["parsed"] += int(len(valid_dates))
                if len(valid_dates):
                    current_min = valid_dates.min()
                    current_max = valid_dates.max()
                    stats["minimum"] = (
                        current_min if stats["minimum"] is None
                        else min(stats["minimum"], current_min)
                    )
                    stats["maximum"] = (
                        current_max if stats["maximum"] is None
                        else max(stats["maximum"], current_max)
                    )
                    if (valid_dates != valid_dates.dt.normalize()).any():
                        stats["has_time"] = True

    date_columns = []
    for column, stats in date_stats.items():
        if stats["nonempty"] and stats["parsed"] / stats["nonempty"] >= 0.95:
            date_columns.append(column)
            minimum_date = stats["minimum"]
            maximum_date = stats["maximum"]
            if (not stats["has_time"] and minimum_date is not None
                    and minimum_date.year >= 1900 and maximum_date.year <= 2100):
                types[column] = "datetime64[s]"
            else:
                types[column] = "datetime64[ns]"
            if column in category_columns:
                category_columns.remove(column)

    return types, category_columns, date_columns


def downcast_chunk(frame, type_map, category_columns, date_columns):
    result = frame.copy()
    memory_before = result.memory_usage(deep=True).sum() / (1024 ** 2)
    for column, dtype in type_map.items():
        if column not in result.columns:
            continue
        if dtype.lower().startswith("int"):
            numeric = pd.to_numeric(result[column], errors="coerce")
            result[column] = numeric.astype(dtype)
        elif dtype.startswith("float"):
            result[column] = pd.to_numeric(result[column], errors="coerce").astype(dtype)
        elif dtype.startswith("datetime64["):
            converted = pd.to_datetime(result[column], errors="coerce", format="mixed")
            resolution = dtype[len("datetime64["):-1]
            result[column] = converted.astype(f"datetime64[{resolution}]")
        elif column in category_columns:
            result[column] = result[column].astype("category")
        else:
            result[column] = result[column].astype("string")
    memory_after = result.memory_usage(deep=True).sum() / (1024 ** 2)
    return result, memory_before, memory_after
